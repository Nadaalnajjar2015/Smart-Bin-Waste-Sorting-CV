"""Model loading and prediction for the demo website.

Pre-processing is identical to the project notebook (Step 6): decode -> BGR->RGB -> resize 256x192 (INTER_AREA)
-> ToTensor -> ImageNet normalisation. Models are the ones saved by notebook Step 13e (project/work/models).
"""
import json
import os
import threading

import cv2
import joblib
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, "..", "work"))
MODEL_DIR = os.environ.get("WASTE_MODEL_DIR", os.path.join(WORK, "models"))

BIN = {"cardboard": "PAPER bin", "paper": "PAPER bin", "plastic": "PLASTIC & METAL bin", "metal": "PLASTIC & METAL bin",
       "glass": "GLASS bin", "trash": "GENERAL waste"}

MODEL_FILES = {                       # key -> (display name in the notebook, weights file)
    "mobilenet": ("MobileNetV3-L (fine-tuned)", "mobilenetv3_large.pt"),
    "resnet": ("ResNet-18 (fine-tuned)", "resnet18.pt"),
    "simplecnn": ("SimpleCNN (scratch)", "simplecnn.pt"),
    "svm": ("HSV+HOG+SVM", "hsv_hog_svm.joblib"),
}

# Module-1 point operations / filters, the same as the notebook's robustness test (Step 12)
PERTURBATIONS = {
    "none": lambda im: im,
    "blur9": lambda im: cv2.GaussianBlur(im, (9, 9), 0),
    "blur21": lambda im: cv2.GaussianBlur(im, (21, 21), 0),
    "dark": lambda im: (im * 0.5).astype(np.uint8),
    "bright": lambda im: cv2.add(im, np.full_like(im, 60)),
    "gray": lambda im: cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB),
}

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 40_000_000


class InputError(ValueError):
    """Raised for bad user input (shown to the user as a 400 error)."""


class SimpleCNN(nn.Module):
    """Same architecture as notebook Step 9."""

    def __init__(self, n_classes):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, n_classes))

    def forward(self, x):
        x = self.pool(self.features(x))
        return self.classifier(torch.flatten(x, 1))


# ---- classical features: copied from notebook Step 7 so the SVM sees exactly the same numbers ----
def hog_features(gray, cell=8, bins=9):
    gx = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ang = ang % 180
    h, w = gray.shape[0] // cell, gray.shape[1] // cell
    b = np.minimum((ang / (180 / bins)).astype(int), bins - 1)
    hist = np.zeros((h, w, bins), np.float32)
    for k in range(bins):
        m = np.where(b == k, mag, 0)[:h * cell, :w * cell]
        hist[..., k] = m.reshape(h, cell, w, cell).sum(axis=(1, 3))
    hist /= np.linalg.norm(hist, axis=2, keepdims=True) + 1e-6
    return hist.ravel()


def classical_features(img_rgb):
    small = cv2.resize(img_rgb, (128, 96), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256]).ravel()
    hist /= hist.sum()
    return np.concatenate([hist, hog_features(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY))])


class Predictor:
    """Loads the saved models once and answers prediction requests (thread-safe)."""

    def __init__(self, model_dir=MODEL_DIR):
        self.model_dir = model_dir
        meta_path = os.path.join(model_dir, "model_meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"{meta_path} not found: run the project notebook first (Step 13e saves the models)")
        self.meta = json.load(open(meta_path, encoding="utf-8"))
        self.classes = self.meta["classes"]
        self.h, self.w = self.meta["height"], self.meta["width"]
        self.threshold = float(self.meta["conf_threshold"])
        self.tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(self.meta["mean"], self.meta["std"])])
        self.lock = threading.Lock()
        self.models, self.missing = {}, []
        for key, (_, fname) in MODEL_FILES.items():
            path = os.path.join(model_dir, fname)
            if not os.path.exists(path):
                self.missing.append(fname)
                continue
            self.models[key] = self._load(key, path)
        final_name = self.meta["final_model"]
        self.final_tta = final_name.endswith("+ TTA")
        self.final_key = next(k for k, (n, _) in MODEL_FILES.items() if final_name.replace(" + TTA", "") == n)

    def _load(self, key, path):
        n = len(self.classes)
        if key == "svm":
            return joblib.load(path)
        if key == "mobilenet":
            m = models.mobilenet_v3_large(weights=None)
            m.classifier[3] = nn.Linear(m.classifier[3].in_features, n)
        elif key == "resnet":
            m = models.resnet18(weights=None)
            m.fc = nn.Linear(m.fc.in_features, n)
        else:
            m = SimpleCNN(n)
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        assert ckpt["classes"] == self.classes, f"class order in {path} differs from model_meta.json"
        m.load_state_dict(ckpt["state_dict"])
        return m.eval()

    # ---------- input ----------
    def decode(self, data):
        if not data:
            raise InputError("The file is empty.")
        if len(data) > MAX_BYTES:
            raise InputError("The file is larger than 10 MB.")
        bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)   # grayscale / alpha -> 3-channel BGR
        if bgr is None:
            raise InputError("This file is not an image that OpenCV can read (use JPG, PNG, BMP or WEBP).")
        if bgr.shape[0] * bgr.shape[1] > MAX_PIXELS:
            raise InputError("The image is too large (more than 40 megapixels).")
        if min(bgr.shape[:2]) < 16:
            raise InputError("The image is too small (less than 16 pixels on a side).")
        return bgr

    def preprocess(self, bgr, perturbation="none"):
        if perturbation not in PERTURBATIONS:
            raise InputError(f"Unknown test condition {perturbation!r}.")
        rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (self.w, self.h), interpolation=cv2.INTER_AREA)
        return PERTURBATIONS[perturbation](rgb)

    # ---------- prediction ----------
    def predict(self, bgr, model_key=None, perturbation="none", want_cam=True):
        model_key = model_key or self.final_key
        if model_key not in MODEL_FILES:
            raise InputError(f"Unknown model {model_key!r}.")
        if model_key not in self.models:
            raise InputError(f"The {MODEL_FILES[model_key][0]} weights are not available.")
        img = self.preprocess(bgr, perturbation)
        with self.lock:
            if model_key == "svm":
                return self._predict_svm(img)
            return self._predict_cnn(img, model_key, want_cam)

    def _predict_svm(self, img):
        bundle = self.models["svm"]
        f = bundle["scaler"].transform(classical_features(img)[None])
        label = self.classes[int(bundle["svm"].predict(f)[0])]
        return {"model": MODEL_FILES["svm"][0], "label": label, "probabilities": None, "confidence": None,
                "bin": BIN[label], "decision": BIN[label], "unsure": False, "image": img, "cam": None,
                "note": "The SVM gives a class but no probability, so the 70% confidence rule cannot be applied."}

    def _predict_cnn(self, img, key, want_cam):
        model = self.models[key]
        x = self.tf(img).unsqueeze(0)
        tta = key == self.final_key and self.final_tta
        with torch.no_grad():
            p = torch.softmax(model(x), 1)
            if tta:
                p = (p + torch.softmax(model(torch.flip(x, dims=[3])), 1)) / 2
        p = p[0].numpy()
        top = int(p.argmax())
        label, conf = self.classes[top], float(p[top])
        unsure = conf < self.threshold
        cam = self.grad_cam(model, key, x, top) if want_cam else None
        return {"model": MODEL_FILES[key][0] + (" + TTA" if tta else ""), "label": label,
                "probabilities": {c: float(v) for c, v in zip(self.classes, p)}, "confidence": conf,
                "bin": BIN[label], "decision": "UNSURE: ask a human" if unsure else BIN[label], "unsure": unsure,
                "image": img, "cam": cam, "note": None}

    def grad_cam(self, model, key, x, target):
        """Grad-CAM (Selvaraju et al., 2017) on the last convolutional block, as in notebook Step 13b."""
        layer = {"resnet": lambda m: m.layer4, "mobilenet": lambda m: m.features[-1],
                 "simplecnn": lambda m: m.features[-1]}[key](model)
        store = {}

        def keep(_m, _i, o):
            store["a"] = o
            o.register_hook(lambda g: store.update(g=g))
        handle = layer.register_forward_hook(keep)
        try:
            with torch.enable_grad():
                xg = x.clone().requires_grad_(True)
                out = model(xg)
                model.zero_grad()
                out[0, target].backward()
        finally:
            handle.remove()
        w = store["g"].mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * store["a"]).sum(1))[0].detach().numpy()
        return cv2.resize(cam / (cam.max() + 1e-8), (self.w, self.h))

    @staticmethod
    def overlay(img_rgb, cam):
        heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        return cv2.addWeighted(img_rgb, 0.55, heat, 0.45, 0)
