"""Builds project/CV_Project_Waste_Sorting.ipynb (the Colab notebook for Phases 2 and 3)."""
import sys
import nbformat as nbf

OUT = sys.argv[1] if len(sys.argv) > 1 else "CV_Project_Waste_Sorting.ipynb"
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


md("""
# Build a Vision Pipeline: Waste Sorting with CNNs
**Course:** Computer Vision (0135326) — Al-Zaytoonah University of Jordan
**Instructor:** Dr. Akram Fatayer
**Student(s):** Nada Mohammad Kamal Alnajjar (202312960)
**Track:** A — Image classification (6 classes)

## Problem
Sorting recyclable waste by hand is slow and error-prone, and contaminated recycling streams are often rejected.
This notebook builds a complete pipeline that classifies a photo of a single waste item into one of six classes —
**cardboard, glass, metal, paper, plastic, trash** — so it could guide a smart bin or a sorting line.

## 80/20 Principle
The 20% that decides this project:
1. A clean, **stratified** train / validation / test split, with the test set touched only once.
2. **Classical pre-processing** (Modules 1–2): BGR→RGB, resizing, normalisation, histogram analysis, augmentation.
3. Three models compared fairly: a **classical baseline** (HSV histogram + HOG + SVM), a **CNN from scratch**, and a **fine-tuned ResNet-18**.
4. An honest evaluation: accuracy, per-class precision / recall / F1, confusion matrix, and an error analysis.

## Beyond the labs (what this project adds)
* **MobileNetV3-Large** — an edge model for a real smart bin, compared on accuracy **vs speed vs size**.
* **Test-time augmentation** — a free accuracy boost, accepted only if it helps on validation.
* **Grad-CAM** — heat maps that show *where* the CNN looks, for correct and wrong predictions.
* **t-SNE** — a 2-D map comparing hand-made (HSV + HOG) and learned (ResNet) features.
* **Robustness tests** with Module 1 filters (blur, darkness, grayscale), and a **smart-bin decision** that says *which bin* to open
  and refuses to decide when it is unsure.

## Pipeline
`raw photo → BGR→RGB → resize 256×192 (INTER_AREA) → augmentation (train only) → normalise → CNN → softmax → class`
""")

md("""
### Step 1: Setup
Fixed seeds make the split and the training repeatable. The notebook runs on a Colab GPU (*Runtime → Change runtime type → T4 GPU*) and also on a CPU, more slowly.
""")
code("""
import os, sys, time, copy, random, zipfile, urllib.request
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 2) - 1)))   # leave one core free; also skips a Windows-only joblib core probe (wmic) that prints a traceback
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, precision_recall_fscore_support)

SEED = 42
def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
set_seed()

IN_COLAB = 'google.colab' in sys.modules
NUM_WORKERS = 2 if IN_COLAB else 0          # Windows/Jupyter cannot fork workers for notebook classes
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device} | PyTorch {torch.__version__} | OpenCV {cv2.__version__}")
""")

md("""
### Step 2: Data — source, licence and loading
**Dataset:** TrashNet (Thung & Yang, Stanford CS229, 2016) — 2,527 photos of single objects on a white board, 512×384, taken with iPhones.
**Licence:** MIT (github.com/garythung/trashnet) — free to use with citation.
It is far above the 200-image minimum, and it is **imbalanced** (only 137 *trash* images), which we must handle and discuss.
""")
code("""
DATA_URL = "https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip"
DATA_DIR = "dataset-resized"
if not os.path.isdir(DATA_DIR):
    urllib.request.urlretrieve(DATA_URL, "trashnet.zip")
    with zipfile.ZipFile("trashnet.zip") as z:
        z.extractall(".")

CLASSES = sorted(d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d)))
paths, labels = [], []
for idx, c in enumerate(CLASSES):
    for f in sorted(os.listdir(os.path.join(DATA_DIR, c))):
        if f.lower().endswith(".jpg"):
            paths.append(os.path.join(DATA_DIR, c, f)); labels.append(idx)
paths, labels = np.array(paths), np.array(labels)
counts = pd.Series(labels).value_counts().sort_index()
counts.index = CLASSES
print(f"{len(paths)} images, {len(CLASSES)} classes"); print(counts.to_string())

counts.plot.bar(color="steelblue", title="Images per class"); plt.ylabel("images"); plt.show()
""")

md("""
### Step 3: Look at the data (Module 1 — an image is a grid of numbers)
OpenCV loads images in **BGR** order; Matplotlib and the pre-trained models expect **RGB**, so every image is converted once, at load time.
""")
code("""
img_bgr = cv2.imread(paths[0])
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
print("shape:", img_bgr.shape, "| dtype:", img_bgr.dtype, "| min/max:", img_bgr.min(), img_bgr.max())
print("top-left pixel BGR:", img_bgr[0, 0], "-> RGB:", img_rgb[0, 0])

fig, axes = plt.subplots(2, 6, figsize=(16, 5))
rng = np.random.default_rng(SEED)
for col, c in enumerate(CLASSES):
    for row, p in enumerate(rng.choice(paths[labels == col], 2, replace=False)):
        axes[row, col].imshow(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB))
        axes[row, col].set_title(c); axes[row, col].axis("off")
plt.suptitle("Two random samples per class"); plt.tight_layout(); plt.show()
""")

md("""
### Step 4: Split — stratified 70 / 15 / 15
* **Stratified** so every split keeps the class ratios (otherwise the 137 *trash* images could be almost absent from test).
* **Validation** (15%) is used for model selection and early stopping; **test** (15%) is used **once**, at the end.
* The split is saved to `split.csv`, so every model sees exactly the same images.
""")
code("""
idx_all = np.arange(len(paths))
idx_train, idx_tmp = train_test_split(idx_all, test_size=0.30, stratify=labels, random_state=SEED)
idx_val, idx_test = train_test_split(idx_tmp, test_size=0.50, stratify=labels[idx_tmp], random_state=SEED)

split = pd.DataFrame({"path": paths, "label": [CLASSES[l] for l in labels], "split": ""})
split.loc[idx_train, "split"], split.loc[idx_val, "split"], split.loc[idx_test, "split"] = "train", "val", "test"
split.to_csv("split.csv", index=False)
print(pd.crosstab(split["label"], split["split"])[["train", "val", "test"]])
assert not (set(idx_train) & set(idx_test)) and not (set(idx_val) & set(idx_test))
""")

md("""
### Step 5: Classical analysis — colour histograms and edges (Modules 1–2)
Before any deep learning, we ask what simple features can already tell the classes apart.
* **HSV** separates colour (H, S) from brightness (V), so it is less sensitive to lighting than RGB.
* **Canny edge density** measures texture: crumpled paper and plastic have many edges, flat cardboard fewer.
""")
code("""
def hsv_stats(p):
    hsv = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2HSV)
    return hsv[..., 0].mean(), hsv[..., 1].mean(), hsv[..., 2].mean()

def edge_density(p, low=50, high=150):
    gray = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.0), low, high)
    return (edges > 0).mean()

sample = split[split.split == "train"].groupby("label").head(60)       # 60 training images per class
stats = sample.copy()
stats[["hue", "saturation", "value"]] = np.array([hsv_stats(p) for p in sample.path])
stats["edge_density"] = [edge_density(p) for p in sample.path]
print(stats.groupby("label")[["hue", "saturation", "value", "edge_density"]].mean().round(3))

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for c in CLASSES:
    p = sample[sample.label == c].path.iloc[0]
    hsv = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2HSV)
    axes[0].plot(cv2.calcHist([hsv], [0], None, [180], [0, 180]).ravel(), label=c)
    axes[1].plot(cv2.calcHist([hsv], [1], None, [256], [0, 256]).ravel(), label=c)
axes[0].set_title("Hue histogram (one image per class)"); axes[1].set_title("Saturation histogram"); axes[0].legend()
stats.boxplot(column="edge_density", by="label", ax=axes[2]); axes[2].set_title("Canny edge density"); plt.suptitle("")
plt.tight_layout(); plt.show()

gray = cv2.cvtColor(cv2.imread(sample.path.iloc[0]), cv2.COLOR_BGR2GRAY)
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, (lo, hi) in zip(axes, [(10, 50), (50, 150), (150, 250)]):
    ax.imshow(cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.0), lo, hi), cmap="gray"); ax.set_title(f"Canny {lo}/{hi}"); ax.axis("off")
plt.show()
""")
md("""
**Observation:** the white background dominates the histograms of every class, and no single statistic separates all six classes —
classes overlap heavily (glass vs plastic are both shiny and transparent; paper vs cardboard differ mostly in texture).
This motivates learned features, and the classical baseline below measures exactly how far hand-made features can go.
""")

md("""
### Step 6: Pre-processing pipeline
| Step | Technique (module) | Why |
|---|---|---|
| BGR → RGB | colour spaces (M1) | pre-trained weights were learned on RGB |
| Resize 512×384 → 256×192, `INTER_AREA` | sampling (M1) | 4× fewer pixels, same 4:3 aspect, no distortion; `INTER_AREA` avoids aliasing when shrinking |
| Normalise with ImageNet mean/std | point operation (M1) | zero-centred inputs train faster and match the backbone's training data |
| Flip, ±15° rotation, small colour jitter (train only) | geometric & point transforms (M1) | items appear in any orientation and lighting; fights over-fitting on 1.7k images |

Images are decoded and resized **once** and kept in memory as `uint8`, so every epoch is fast.
""")
code("""
H, W = 192, 256
def load_rgb(p):
    return cv2.resize(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB), (W, H), interpolation=cv2.INTER_AREA)

t0 = time.time()
images = np.stack([load_rgb(p) for p in paths])                       # (N, 192, 256, 3) uint8
print(f"Loaded {images.shape} in {time.time() - t0:.1f}s, {images.nbytes / 1e6:.0f} MB")

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
train_tf = transforms.Compose([
    transforms.ToTensor(),                                             # HWC uint8 [0,255] -> CHW float [0,1]
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.Normalize(MEAN, STD),
])
eval_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

class WasteDataset(Dataset):
    def __init__(self, idx, transform):
        self.idx, self.transform = idx, transform
    def __len__(self):
        return len(self.idx)
    def __getitem__(self, i):
        j = self.idx[i]
        return self.transform(images[j]), int(labels[j])

BATCH = 32
train_loader = DataLoader(WasteDataset(idx_train, train_tf), batch_size=BATCH, shuffle=True, num_workers=NUM_WORKERS)
val_loader = DataLoader(WasteDataset(idx_val, eval_tf), batch_size=64, shuffle=False, num_workers=NUM_WORKERS)
test_loader = DataLoader(WasteDataset(idx_test, eval_tf), batch_size=64, shuffle=False, num_workers=NUM_WORKERS)

def denorm(t):
    return (t.permute(1, 2, 0).numpy() * STD + MEAN).clip(0, 1)
x, y = next(iter(train_loader))
fig, axes = plt.subplots(1, 6, figsize=(16, 3))
for ax, im, l in zip(axes, x, y):
    ax.imshow(denorm(im)); ax.set_title(CLASSES[l]); ax.axis("off")
plt.suptitle(f"Augmented training batch — tensor {tuple(x.shape)}"); plt.show()
""")

md("""
### Step 7: Model 0 — classical baseline (HSV histogram + HOG + SVM)
Hand-made features from Modules 1–2: an 8×8×8 **HSV colour histogram** (colour) and a **HOG** descriptor (histograms of gradient
directions — the same idea as the SIFT descriptor cells), written here with `cv2.Sobel` so every line is visible. An RBF-SVM classifies them; `C` is chosen on the validation set.
""")
code("""
def hog_features(gray, cell=8, bins=9):
    # Sobel gradients (Module 2) -> magnitude and unsigned direction 0..180 degrees
    gx = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ang = ang % 180
    h, w = gray.shape[0] // cell, gray.shape[1] // cell
    b = np.minimum((ang / (180 / bins)).astype(int), bins - 1)
    # one magnitude-weighted orientation histogram per 8x8 cell (like a SIFT descriptor cell)
    hist = np.zeros((h, w, bins), np.float32)
    for k in range(bins):
        m = np.where(b == k, mag, 0)[:h * cell, :w * cell]
        hist[..., k] = m.reshape(h, cell, w, cell).sum(axis=(1, 3))
    hist /= np.linalg.norm(hist, axis=2, keepdims=True) + 1e-6       # normalise each cell (lighting invariance)
    return hist.ravel()

def classical_features(img_rgb):
    small = cv2.resize(img_rgb, (128, 96), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256]).ravel()
    hist /= hist.sum()
    return np.concatenate([hist, hog_features(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY))])

F = np.stack([classical_features(im) for im in images])
scaler = StandardScaler().fit(F[idx_train])
Ftr, Fva, Fte = scaler.transform(F[idx_train]), scaler.transform(F[idx_val]), scaler.transform(F[idx_test])
best_c, best_acc = None, 0
for C in [1, 3, 10, 30]:
    acc = SVC(C=C, kernel="rbf", class_weight="balanced").fit(Ftr, labels[idx_train]).score(Fva, labels[idx_val])
    print(f"C={C:<3} val acc={acc:.3f}")
    if acc > best_acc: best_c, best_acc = C, acc
svm = SVC(C=best_c, kernel="rbf", class_weight="balanced").fit(Ftr, labels[idx_train])
print(f"Selected C={best_c}; feature length = {F.shape[1]}")
""")

md("""
### Step 8: Shared training loop
One loop for both CNNs, written out step by step as in Labs 2A/2B:
`zero_grad → forward → loss → backward → step`. After each epoch we measure validation loss and accuracy and keep the weights
of the **best validation epoch** (early-stopping checkpoint), so the test set is never used for any decision.

**Loss:** cross-entropy with **class weights** ∝ 1/frequency, so the rare *trash* class is not ignored.
""")
code("""
class_counts = np.bincount(labels[idx_train], minlength=len(CLASSES))
class_weights = torch.tensor(class_counts.sum() / (len(CLASSES) * class_counts), dtype=torch.float32).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)
print("class weights:", dict(zip(CLASSES, class_weights.cpu().numpy().round(2))))

def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            if training:
                optimizer.zero_grad()                 # 1. clear old gradients
            outputs = model(inputs)                   # 2. forward pass
            loss = criterion(outputs, targets)        # 3. loss
            if training:
                loss.backward()                       # 4. backpropagation
                optimizer.step()                      # 5. update weights
            total_loss += loss.item() * len(targets)
            correct += (outputs.argmax(1) == targets).sum().item()
            n += len(targets)
    return total_loss / n, correct / n

def fit(model, optimizer, scheduler, epochs, name):
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_acc, best_state = 0.0, None
    for epoch in range(epochs):
        t0 = time.time()
        tl, ta = run_epoch(model, train_loader, optimizer)
        vl, va = run_epoch(model, val_loader)
        scheduler.step()
        for k, v in zip(history, [tl, vl, ta, va]): history[k].append(v)
        if va > best_acc:
            best_acc, best_state = va, copy.deepcopy(model.state_dict())
        print(f"[{name}] epoch {epoch + 1:2d}/{epochs} | lr {optimizer.param_groups[-1]['lr']:.1e} | "
              f"train loss {tl:.3f} acc {ta:.3f} | val loss {vl:.3f} acc {va:.3f} | {time.time() - t0:.0f}s")
    model.load_state_dict(best_state)
    print(f"[{name}] best val acc = {best_acc:.3f}")
    return history

def plot_history(h, name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(h["train_loss"], label="train"); axes[0].plot(h["val_loss"], label="val"); axes[0].set_title(f"{name} — loss")
    axes[1].plot(h["train_acc"], label="train"); axes[1].plot(h["val_acc"], label="val"); axes[1].set_title(f"{name} — accuracy")
    for ax in axes: ax.set_xlabel("epoch"); ax.legend(); ax.grid(alpha=0.3)
    plt.show()

def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
""")

md("""
### Step 9: Model 1 — CNN from scratch (baseline)
Four blocks of `Conv 3×3 → BatchNorm → ReLU → MaxPool 2×2` (32→64→128→256 channels), then global average pooling, dropout and one linear layer.
* 3×3 kernels with padding 1 keep the size; each pool halves it: 192×256 → 12×16.
* BatchNorm stabilises training; global average pooling + dropout keep the parameter count small to limit over-fitting on 1.7k images.
""")
code("""
class SimpleCNN(nn.Module):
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

set_seed()
cnn = SimpleCNN(len(CLASSES)).to(device)
print(f"SimpleCNN trainable parameters: {count_params(cnn):,}")
EPOCHS_CNN, LR_CNN = 25, 1e-3
opt_cnn = optim.AdamW(cnn.parameters(), lr=LR_CNN, weight_decay=1e-4)
sched_cnn = optim.lr_scheduler.CosineAnnealingLR(opt_cnn, T_max=EPOCHS_CNN)
hist_cnn = fit(cnn, opt_cnn, sched_cnn, EPOCHS_CNN, "SimpleCNN")
plot_history(hist_cnn, "SimpleCNN")
""")

md("""
### Step 10: Model 2 — fine-tuned ResNet-18 (transfer learning)
ResNet-18 (He et al., 2016) pre-trained on ImageNet already knows edges, textures and shapes. We replace its last layer with a
6-class layer and fine-tune the whole network with **two learning rates**: small (1e-4) for the pre-trained body so its features are
not destroyed, larger (1e-3) for the new head. This is why transfer learning needs far fewer images than training from scratch.
""")
code("""
set_seed()
resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
resnet.fc = nn.Linear(resnet.fc.in_features, len(CLASSES))
resnet = resnet.to(device)
print(f"ResNet-18 trainable parameters: {count_params(resnet):,}")
EPOCHS_TL = 12
body = [p for n, p in resnet.named_parameters() if not n.startswith("fc.")]
opt_tl = optim.AdamW([{"params": body, "lr": 1e-4}, {"params": resnet.fc.parameters(), "lr": 1e-3}], weight_decay=1e-4)
sched_tl = optim.lr_scheduler.CosineAnnealingLR(opt_tl, T_max=EPOCHS_TL)
hist_tl = fit(resnet, opt_tl, sched_tl, EPOCHS_TL, "ResNet-18")
plot_history(hist_tl, "ResNet-18")
torch.save({"state_dict": resnet.state_dict(), "classes": CLASSES}, "waste_resnet18.pt")
""")

md("""
### Step 10b: Model 3 — MobileNetV3-Large, a model for a real smart bin (edge deployment)
A smart bin runs on a small, cheap computer (e.g. a Raspberry Pi), not a GPU. **MobileNetV3** (Howard et al., 2019) was designed for
phones: depthwise-separable convolutions, squeeze-and-excitation attention and the hard-swish activation give ImageNet-level features
at a fraction of the computation. We fine-tune it exactly like ResNet-18 and later compare **accuracy vs speed vs size** (Step 13d).
""")
code("""
set_seed()
mobilenet = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
mobilenet.classifier[3] = nn.Linear(mobilenet.classifier[3].in_features, len(CLASSES))
mobilenet = mobilenet.to(device)
print(f"MobileNetV3-Large trainable parameters: {count_params(mobilenet):,}")
EPOCHS_MB = 12
head = list(mobilenet.classifier.parameters())
head_ids = {id(p) for p in head}
body = [p for p in mobilenet.parameters() if id(p) not in head_ids]
opt_mb = optim.AdamW([{"params": body, "lr": 2e-4}, {"params": head, "lr": 1e-3}], weight_decay=1e-4)
sched_mb = optim.lr_scheduler.CosineAnnealingLR(opt_mb, T_max=EPOCHS_MB)
hist_mb = fit(mobilenet, opt_mb, sched_mb, EPOCHS_MB, "MobileNetV3")
plot_history(hist_mb, "MobileNetV3-Large")
""")

md("""
### Step 11: Choosing the final model on validation, then evaluating once on the test set
**Test-time augmentation (TTA):** at prediction time we also show the model the horizontally flipped image and average the two softmax
outputs — a free "second opinion". Whether TTA and which model become the *final* model is decided on the **validation** set only;
the test set is then used once for all models, so the comparison stays honest.
""")
code("""
@torch.no_grad()
def predict_loader(model, loader, tta=False):
    model.eval()
    probs = []
    for x, _ in loader:
        x = x.to(device)
        p = torch.softmax(model(x), 1)
        if tta:                                                    # average with the mirrored image
            p = (p + torch.softmax(model(torch.flip(x, dims=[3])), 1)) / 2
        probs.append(p.cpu())
    return torch.cat(probs).numpy()

y_val, y_test = labels[idx_val], labels[idx_test]
cnn_models = {"SimpleCNN (scratch)": cnn, "ResNet-18 (fine-tuned)": resnet, "MobileNetV3-L (fine-tuned)": mobilenet}
val_acc = {"HSV+HOG+SVM": accuracy_score(y_val, svm.predict(Fva))}
for name, m in cnn_models.items():
    val_acc[name] = accuracy_score(y_val, predict_loader(m, val_loader).argmax(1))
    val_acc[name + " + TTA"] = accuracy_score(y_val, predict_loader(m, val_loader, tta=True).argmax(1))
print("Validation accuracy:"); print(pd.Series(val_acc).round(3).to_string())
FINAL = max([k for k in val_acc if k.startswith(("ResNet", "MobileNet"))], key=val_acc.get)
print(f"\\nFinal model chosen on validation: {FINAL}")
FINAL_MODEL = cnn_models[FINAL.replace(" + TTA", "")]

results, probs = {"HSV+HOG+SVM": svm.predict(Fte)}, {}
for name, m in cnn_models.items():
    probs[name] = predict_loader(m, test_loader)
    probs[name + " + TTA"] = predict_loader(m, test_loader, tta=True)
for name in probs:
    if name in val_acc and (name in cnn_models or name == FINAL):
        results[name] = probs[name].argmax(1)

rows = []
for name, pred in results.items():
    p, r, f1, _ = precision_recall_fscore_support(y_test, pred, average="macro", zero_division=0)
    base = name.replace(" + TTA", "")
    rows.append({"model": name, "accuracy": accuracy_score(y_test, pred), "macro precision": p, "macro recall": r, "macro F1": f1,
                 "parameters": f"{count_params(cnn_models[base]):,}" if base in cnn_models else "—"})
summary = pd.DataFrame(rows).set_index("model").round(3)
print(summary.to_string())
summary.to_csv("test_summary.csv")
""")
code("""
probs_tl = probs[FINAL]
pred_tl = probs_tl.argmax(1)
print(f"{FINAL} — per-class report on the test set\\n")
print(classification_report(y_test, pred_tl, target_names=CLASSES, digits=3))

shown = {"HSV+HOG+SVM": results["HSV+HOG+SVM"], "SimpleCNN (scratch)": results["SimpleCNN (scratch)"], FINAL: pred_tl}
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
for ax, (name, pred) in zip(axes, shown.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_test, pred), display_labels=CLASSES).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{name}\\nacc = {accuracy_score(y_test, pred):.3f}"); ax.tick_params(axis="x", rotation=45)
plt.tight_layout(); plt.show()
""")

md("""
### Step 12: Error analysis
Where and why does the best model fail? We look at (1) the most confused class pairs, (2) the misclassified images themselves,
(3) whether its confidence is meaningful, and (4) how robust it is to blur and darkness (Module 1 filters).
""")
code("""
cm = confusion_matrix(y_test, pred_tl)
pairs = [(cm[i, j], CLASSES[i], CLASSES[j]) for i in range(len(CLASSES)) for j in range(len(CLASSES)) if i != j and cm[i, j] > 0]
print("Most confused pairs (true -> predicted):")
for n, t, p in sorted(pairs, reverse=True)[:5]:
    print(f"  {t:>9} -> {p:<9} {n} images")

wrong = np.where(pred_tl != y_test)[0]
print(f"\\n{len(wrong)} of {len(y_test)} test images misclassified")
fig, axes = plt.subplots(2, 6, figsize=(18, 6))
for ax, k in zip(axes.flat, wrong[:12]):
    ax.imshow(images[idx_test[k]])
    ax.set_title(f"true: {CLASSES[y_test[k]]}\\npred: {CLASSES[pred_tl[k]]} ({probs_tl[k].max():.0%})", color="red", fontsize=10)
    ax.axis("off")
for ax in axes.flat[len(wrong[:12]):]: ax.axis("off")
plt.tight_layout(); plt.show()

conf = probs_tl.max(1)
correct = pred_tl == y_test
plt.hist([conf[correct], conf[~correct]], bins=10, range=(0, 1), label=["correct", "wrong"], color=["seagreen", "crimson"])
plt.xlabel("confidence (max softmax)"); plt.ylabel("test images"); plt.legend(); plt.title("Confidence of correct vs wrong predictions"); plt.show()
print(f"mean confidence: correct {conf[correct].mean():.2f} | wrong {conf[~correct].mean():.2f}")
for th in [0.5, 0.7, 0.9]:
    keep = conf >= th
    print(f"if we only trust predictions >= {th:.0%}: coverage {keep.mean():.0%}, accuracy {correct[keep].mean():.3f}")
""")
code("""
def perturbed_accuracy(fn):
    x = torch.stack([eval_tf(fn(images[j])) for j in idx_test])
    with torch.no_grad():
        p = torch.cat([FINAL_MODEL(x[i:i + 64].to(device)).argmax(1).cpu() for i in range(0, len(x), 64)]).numpy()
    return accuracy_score(y_test, p)

tests = {
    "original": lambda im: im,
    "Gaussian blur 9x9": lambda im: cv2.GaussianBlur(im, (9, 9), 0),
    "Gaussian blur 21x21": lambda im: cv2.GaussianBlur(im, (21, 21), 0),
    "darker (x0.5)": lambda im: (im * 0.5).astype(np.uint8),
    "brighter (+60)": lambda im: cv2.add(im, np.full_like(im, 60)),
    "grayscale": lambda im: cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB),
}
robust = pd.Series({k: perturbed_accuracy(f) for k, f in tests.items()}, name="test accuracy").round(3)
print(robust.to_string())
""")

md("""
### Step 13: What did the CNN learn? First-layer kernels
In Module 1 we designed kernels by hand (box, Gaussian, Sobel). The first convolution of ResNet-18 learned 64 kernels of 7×7×3 from data —
many look like oriented edge detectors (Sobel-like) and colour-blob detectors.
""")
code("""
k = resnet.conv1.weight.detach().cpu()
k = (k - k.min()) / (k.max() - k.min())
fig, axes = plt.subplots(4, 16, figsize=(16, 4.5))
for ax, w in zip(axes.flat, k):
    ax.imshow(w.permute(1, 2, 0).numpy()); ax.axis("off")
plt.suptitle("ResNet-18 conv1 kernels (learned, 7×7 RGB)"); plt.show()
""")

md("""
### Step 13b: Where does the CNN look? Grad-CAM explainability
A correct answer for the wrong reason is still a failure. **Grad-CAM** (Selvaraju et al., 2017) weights the last convolutional feature
maps of ResNet-18 by the gradient of the predicted class, giving a heat map of the pixels that drove the decision. We overlay it with
`cv2.applyColorMap` (a Module 1 point operation on a colour map). Good models look at the **object**, not the white background.
""")
code("""
def grad_cam(model, img_rgb, target=None):
    feats, grads = {}, {}
    layer = model.layer4
    def keep(m, i, o):                                                # save the feature maps and, later, their gradient
        feats["a"] = o
        o.register_hook(lambda g: grads.update(g=g))
    h1 = layer.register_forward_hook(keep)
    model.eval()
    x = eval_tf(img_rgb).unsqueeze(0).to(device)
    out = model(x)
    target = int(out.argmax(1)) if target is None else target
    model.zero_grad(); out[0, target].backward()
    h1.remove()
    w = grads["g"].mean(dim=(2, 3), keepdim=True)                     # importance of each feature map
    cam = torch.relu((w * feats["a"]).sum(1))[0].detach().cpu().numpy()
    cam = cv2.resize(cam / (cam.max() + 1e-8), (img_rgb.shape[1], img_rgb.shape[0]))
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(img_rgb, 0.55, heat, 0.45, 0), target

pred_rn = probs["ResNet-18 (fine-tuned)"].argmax(1)
right = np.where(pred_rn == y_test)[0][:4]
wrong_rn = np.where(pred_rn != y_test)[0][:4]
fig, axes = plt.subplots(2, 4, figsize=(18, 7))
for ax, k in zip(axes.flat, np.concatenate([right, wrong_rn])):
    overlay, t = grad_cam(resnet, images[idx_test[k]])
    ax.imshow(overlay); ax.axis("off")
    ax.set_title(f"true {CLASSES[y_test[k]]} / pred {CLASSES[t]}", color="green" if t == y_test[k] else "red")
plt.suptitle("Grad-CAM — top row: correct predictions, bottom row: errors"); plt.tight_layout(); plt.show()
""")

md("""
### Step 13c: Hand-made vs learned features — a t-SNE map
t-SNE squeezes high-dimensional feature vectors into 2-D while keeping neighbours close. If a feature space is good, images of the
same class form tight, separate clusters. We compare the **classical HSV+HOG features** with the **512-d features ResNet-18 learned**
(the output of its global average pooling), on the test images.
""")
code("""
from sklearn.manifold import TSNE

@torch.no_grad()
def resnet_embeddings(loader):
    body = nn.Sequential(*list(resnet.children())[:-1]).eval()     # everything except the final fc layer
    return torch.cat([body(x.to(device)).flatten(1).cpu() for x, _ in loader]).numpy()

emb = {"Classical HSV + HOG features": Fte, "ResNet-18 learned features": resnet_embeddings(test_loader)}
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for ax, (name, X) in zip(axes, emb.items()):
    Z = TSNE(n_components=2, perplexity=30, random_state=SEED, init="pca").fit_transform(X)
    for c in range(len(CLASSES)):
        ax.scatter(Z[y_test == c, 0], Z[y_test == c, 1], s=12, label=CLASSES[c])
    ax.set_title(name); ax.set_xticks([]); ax.set_yticks([])
axes[1].legend(markerscale=2); plt.tight_layout(); plt.show()
""")

md("""
### Step 13d: Can it run inside a smart bin? Accuracy vs speed vs size
For deployment the best model is not always the most accurate one. We measure the CPU time to classify **one** photo
(batch size 1, like a bin camera) and the size of the saved weights.
""")
code("""
def cpu_latency_ms(model, runs=30):
    m = copy.deepcopy(model).cpu().eval()
    x = torch.randn(1, 3, H, W)
    with torch.no_grad():
        for _ in range(5): m(x)                                     # warm-up
        t0 = time.perf_counter()
        for _ in range(runs): m(x)
    return (time.perf_counter() - t0) / runs * 1000

deploy = []
for name, m in cnn_models.items():
    torch.save(m.state_dict(), "tmp.pt")
    deploy.append({"model": name, "test accuracy": round(accuracy_score(y_test, probs[name].argmax(1)), 3),
                   "CPU ms / image": round(cpu_latency_ms(m), 1), "size (MB)": round(os.path.getsize("tmp.pt") / 1e6, 1),
                   "parameters": f"{count_params(m):,}"})
os.remove("tmp.pt")
deploy = pd.DataFrame(deploy).set_index("model")
print(deploy.to_string()); deploy.to_csv("deployment.csv")
""")

md("""
### Step 13e: Save every trained model
All four models are saved so the demo (Step 14) and a smart-bin program can load them later **without retraining**.
`model_meta.json` stores everything the pre-processing needs (classes, image size, normalisation, threshold, bins).
""")
code("""
import json, joblib
os.makedirs("models", exist_ok=True)
torch.save({"state_dict": cnn.state_dict(), "classes": CLASSES}, "models/simplecnn.pt")
torch.save({"state_dict": resnet.state_dict(), "classes": CLASSES}, "models/resnet18.pt")
torch.save({"state_dict": mobilenet.state_dict(), "classes": CLASSES}, "models/mobilenetv3_large.pt")
joblib.dump({"scaler": scaler, "svm": svm, "classes": CLASSES}, "models/hsv_hog_svm.joblib")
meta = {"classes": CLASSES, "height": H, "width": W, "mean": MEAN, "std": STD, "final_model": FINAL,
        "conf_threshold": 0.70, "seed": SEED, "val_acc": {k: round(float(v), 4) for k, v in val_acc.items()},
        "test_summary": summary.reset_index().to_dict(orient="records"), "robustness": robust.to_dict(),
        "deployment": deploy.reset_index().to_dict(orient="records")}
json.dump(meta, open("models/model_meta.json", "w"), indent=2)
for f in sorted(os.listdir("models")):
    print(f"models/{f}: {os.path.getsize(os.path.join('models', f)) / 1e6:.1f} MB")
""")

md("""
### Step 14: Demo on new input
Take a photo of a single waste item (ideally on a plain background) and run the cell. In Colab an upload button appears;
elsewhere, put file paths or image URLs in `DEMO_INPUTS`. The same pre-processing as training is applied.
""")
code("""
def read_any(src):
    if src.startswith("http"):
        data = np.frombuffer(urllib.request.urlopen(src).read(), np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    else:
        bgr = cv2.imread(src, cv2.IMREAD_COLOR)                     # also turns grayscale / PNG-with-alpha into 3-channel BGR
    if bgr is None:
        raise ValueError(f"Could not read an image from {src!r} (missing file or not an image)")
    return cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (W, H), interpolation=cv2.INTER_AREA)

# smart-bin decision: which bin to open, and when to refuse (confidence threshold from Step 12)
BIN = {"cardboard": "PAPER bin", "paper": "PAPER bin", "plastic": "PLASTIC & METAL bin", "metal": "PLASTIC & METAL bin",
       "glass": "GLASS bin", "trash": "GENERAL waste"}
CONF_THRESHOLD = 0.70

@torch.no_grad()
def predict_image(src, model=FINAL_MODEL):
    img = read_any(src)
    model.eval()
    p = torch.softmax(model(eval_tf(img).unsqueeze(0).to(device)), 1)[0].cpu().numpy()
    top = p.argsort()[::-1][:3]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), gridspec_kw={"width_ratios": [1.3, 1]})
    label, conf = CLASSES[top[0]], p[top[0]]
    action = BIN[label] if conf >= CONF_THRESHOLD else "UNSURE -> ask a human"
    axes[0].imshow(img); axes[0].axis("off"); axes[0].set_title(f"{label} ({conf:.0%}) -> {action}")
    axes[1].barh([CLASSES[i] for i in top[::-1]], p[top[::-1]], color="steelblue"); axes[1].set_xlim(0, 1); axes[1].set_title("top-3")
    plt.tight_layout(); plt.show()
    return label, round(float(conf), 3), action

DEMO_INPUTS = []                                   # e.g. ["my_bottle.jpg", "https://.../can.jpg"]
if IN_COLAB and not DEMO_INPUTS:
    from google.colab import files
    DEMO_INPUTS = list(files.upload().keys())
if not DEMO_INPUTS:                                # fallback: three test images the model never trained on
    DEMO_INPUTS = list(paths[idx_test[:3]])
for src in DEMO_INPUTS:
    print(src, "->", predict_image(src))
""")

md("""
### Step 15: Limitations and improvements
**Limitations**
* TrashNet photos show **one clean object on a white board**; real bins contain clutter, several items, dirt and different backgrounds, so accuracy will drop in the wild (see the robustness test).
* The *trash* class is small (137 images) and very diverse; *metal* (shiny, reflects its surroundings) has the lowest recall of the final model.
* Glass ↔ plastic and paper ↔ cardboard look alike; colour and shape alone are not enough.
* One fixed split: the result has some variance; k-fold cross-validation would give an error bar.

**Concrete improvements**
1. Collect 100+ local photos (Jordanian bottles, cans, cartons) on real backgrounds and fine-tune again.
2. More data for *trash* or oversampling / focal loss for the rare class.
3. Stronger augmentation (random crops, background replacement) and a larger backbone (EfficientNet, ConvNeXt).
4. Quantise MobileNetV3 to int8 (or export to ONNX / TFLite) and test it on a Raspberry Pi camera inside a real bin.
5. Ensemble ResNet-18 + MobileNetV3, chosen again on validation only.
6. Move to **Track B** (YOLOv8) to detect *several* items in one image.

### References
1. G. Thung and M. Yang, *Classification of Trash for Recyclability Status*, Stanford CS229 project, 2016 — dataset, MIT licence: github.com/garythung/trashnet
2. K. He, X. Zhang, S. Ren, J. Sun, *Deep Residual Learning for Image Recognition*, CVPR 2016 — ResNet-18; weights from torchvision.
3. N. Dalal and B. Triggs, *Histograms of Oriented Gradients for Human Detection*, CVPR 2005 — HOG.
4. A. Howard et al., *Searching for MobileNetV3*, ICCV 2019 — weights from torchvision.
5. R. R. Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks*, ICCV 2017.
6. L. van der Maaten and G. Hinton, *Visualizing Data using t-SNE*, JMLR 2008.
7. Course materials, Computer Vision 0135326, Dr. Akram Fatayer — Labs 1A, 1B, 2A, 2B (github.com/akramfatayer/zuj-cv).
8. PyTorch, torchvision, OpenCV and scikit-learn documentation.
""")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}, "accelerator": "GPU", "colab": {"provenance": []}}
nbf.write(nb, OUT)
print("wrote", OUT, len(cells), "cells")
