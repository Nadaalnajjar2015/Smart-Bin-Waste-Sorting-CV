"""Validate every saved model by re-measuring it on the real test set, independently of the notebook."""
import os
import time

import cv2
import numpy as np
import pytest
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from conftest import WORK
from inference import MODEL_FILES, PERTURBATIONS, InputError

ROBUST_KEYS = {"none": "original", "blur9": "Gaussian blur 9x9", "blur21": "Gaussian blur 21x21",
               "dark": "darker (x0.5)", "bright": "brighter (+60)", "gray": "grayscale"}


@pytest.fixture(scope="session")
def test_set(split, predictor):
    rows = split[split["split"] == "test"]
    images = [cv2.imread(os.path.join(WORK, p), cv2.IMREAD_COLOR) for p in rows["path"]]
    y = np.array([predictor.classes.index(c) for c in rows["label"]])
    return images, y


@pytest.fixture(scope="session")
def measured(predictor, test_set):
    """Predictions of every model on all 380 test photos, through the website's own pipeline."""
    images, y = test_set
    out = {}
    for key in predictor.models:
        preds, confs = [], []
        for bgr in images:
            r = predictor.predict(bgr, key, want_cam=False)
            preds.append(predictor.classes.index(r["label"]))
            confs.append(r["confidence"])
        out[key] = (np.array(preds), confs)
    return out


def test_all_models_loaded(predictor):
    assert not predictor.missing, f"missing weight files: {predictor.missing}"
    assert set(predictor.models) == set(MODEL_FILES)


def test_final_model_matches_notebook_choice(predictor):
    meta = predictor.meta
    best = max((k for k in meta["val_acc"] if k.startswith(("ResNet", "MobileNet"))), key=meta["val_acc"].get)
    assert meta["final_model"] == best
    assert MODEL_FILES[predictor.final_key][0] == best.replace(" + TTA", "")


@pytest.mark.parametrize("key", list(MODEL_FILES))
def test_accuracy_reproduces_notebook(predictor, measured, test_set, key):
    """The website pipeline must give the same test accuracy and macro F1 that the notebook reported."""
    _, y = test_set
    pred, _ = measured[key]
    name = MODEL_FILES[key][0]
    if key == predictor.final_key and predictor.final_tta:
        name += " + TTA"
    reported = next(r for r in predictor.meta["test_summary"] if r["model"] == name)
    acc = accuracy_score(y, pred)
    f1 = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)[2]
    print(f"{name}: measured acc {acc:.4f} (notebook {reported['accuracy']}), macro F1 {f1:.4f} (notebook {reported['macro F1']})")
    assert abs(acc - reported["accuracy"]) <= 0.003
    assert abs(f1 - reported["macro F1"]) <= 0.003


@pytest.mark.parametrize("key", ["mobilenet", "resnet", "simplecnn"])
def test_cnn_beats_chance_on_every_class(measured, test_set, key):
    _, y = test_set
    pred, _ = measured[key]
    for c in range(6):
        recall = (pred[y == c] == c).mean()
        assert recall > 1 / 6, f"class {c} recall {recall:.2f} is not better than chance"


def test_confidence_separates_right_and_wrong(measured, test_set, predictor):
    _, y = test_set
    pred, conf = measured[predictor.final_key]
    conf = np.array(conf)
    right = pred == y
    print(f"mean confidence right {conf[right].mean():.3f} | wrong {conf[~right].mean():.3f} | "
          f">=70%: coverage {(conf >= 0.7).mean():.3f}, accuracy {right[conf >= 0.7].mean():.3f}")
    assert conf[right].mean() > conf[~right].mean()
    assert right[conf >= predictor.threshold].mean() >= right.mean()


def test_robustness_reproduces_notebook(predictor, test_set):
    """Same Module-1 perturbations as notebook Step 12, measured on the final model."""
    images, y = test_set
    for cond, key in ROBUST_KEYS.items():
        pred = [predictor.classes.index(predictor.predict(b, None, cond, want_cam=False)["label"]) for b in images]
        acc = accuracy_score(y, pred)
        print(f"{cond}: {acc:.3f} (notebook {predictor.meta['robustness'][key]})")
        assert abs(acc - predictor.meta["robustness"][key]) <= 0.003


def test_outputs_are_real_not_constant(predictor, test_set):
    images, _ = test_set
    # full precision: two very confident photos can both round to (1.0, 0, 0, ...) at 6 decimals
    probs = [tuple(predictor.predict(b, want_cam=False)["probabilities"].values()) for b in images[:20]]
    assert len(set(probs)) == 20, "different photos gave identical probabilities"
    labels = {predictor.predict(b, want_cam=False)["label"] for b in images[::19]}
    assert len(labels) >= 4


def test_probabilities_valid_and_deterministic(predictor, test_set):
    bgr = test_set[0][0]
    a = predictor.predict(bgr, want_cam=False)
    b = predictor.predict(bgr, want_cam=False)
    p = np.array(list(a["probabilities"].values()))
    assert np.all(p >= 0) and abs(p.sum() - 1) < 1e-5
    assert a["probabilities"] == b["probabilities"]
    assert a["confidence"] == max(a["probabilities"].values())


def test_unsure_rule(predictor, test_set):
    for bgr in test_set[0][:40]:
        r = predictor.predict(bgr, want_cam=False)
        assert r["unsure"] == (r["confidence"] < predictor.threshold)
        assert r["decision"] == ("UNSURE: ask a human" if r["unsure"] else r["bin"])


@pytest.mark.parametrize("key", ["mobilenet", "resnet", "simplecnn"])
def test_grad_cam(predictor, test_set, key):
    r = predictor.predict(test_set[0][0], key)
    cam = r["cam"]
    assert cam.shape == (predictor.h, predictor.w)
    assert np.isfinite(cam).all() and cam.min() >= 0 and cam.max() <= 1 + 1e-6
    assert predictor.overlay(r["image"], cam).shape == (predictor.h, predictor.w, 3)


def test_grad_cam_does_not_change_prediction(predictor, test_set):
    bgr = test_set[0][5]
    assert predictor.predict(bgr, want_cam=True)["probabilities"] == predictor.predict(bgr, want_cam=False)["probabilities"]


@pytest.mark.parametrize("cond", list(PERTURBATIONS))
def test_every_condition_runs(predictor, test_set, cond):
    r = predictor.predict(test_set[0][1], None, cond, want_cam=False)
    assert r["image"].shape == (predictor.h, predictor.w, 3)


# ---------- input edge cases ----------
def encode(img, ext):
    ok, buf = cv2.imencode(ext, img)
    return buf.tobytes()


def test_grayscale_and_alpha_png_accepted(predictor, test_set):
    bgr = test_set[0][2]
    gray = encode(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), ".png")
    rgba = encode(cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA), ".png")
    for data in (gray, rgba, encode(bgr, ".jpg"), encode(bgr, ".bmp"), encode(bgr, ".webp")):
        assert predictor.decode(data).shape[2] == 3
    assert predictor.predict(predictor.decode(rgba), want_cam=False)["label"] == predictor.predict(bgr, want_cam=False)["label"]


def test_odd_sizes(predictor):
    for shape in [(16, 16, 3), (1000, 300, 3), (300, 1000, 3), (3000, 4000, 3)]:
        img = np.random.default_rng(0).integers(0, 255, shape, dtype=np.uint8)
        assert predictor.predict(img, want_cam=False)["label"] in predictor.classes


@pytest.mark.parametrize("data,msg", [(b"", "empty"), (b"not an image at all", "not an image"),
                                      (b"\x89PNG\r\n\x1a\n" + b"\x00" * 50, "not an image")])
def test_bad_bytes_rejected(predictor, data, msg):
    with pytest.raises(InputError, match=msg):
        predictor.decode(data)


def test_too_small_rejected(predictor):
    with pytest.raises(InputError, match="too small"):
        predictor.decode(encode(np.zeros((8, 8, 3), np.uint8), ".png"))


def test_too_big_file_rejected(predictor):
    with pytest.raises(InputError, match="10 MB"):
        predictor.decode(b"0" * (10 * 1024 * 1024 + 1))


def test_unknown_model_and_condition(predictor, test_set):
    with pytest.raises(InputError):
        predictor.predict(test_set[0][0], "vgg16")
    with pytest.raises(InputError):
        predictor.predict(test_set[0][0], None, "sepia")


def test_latency(predictor, test_set):
    bgr = test_set[0][0]
    for key in ["mobilenet", "resnet", "simplecnn", "svm"]:
        predictor.predict(bgr, key, want_cam=False)
        t0 = time.perf_counter()
        for _ in range(10):
            predictor.predict(bgr, key, want_cam=False)
        ms = (time.perf_counter() - t0) * 100
        print(f"{key}: {ms:.1f} ms per photo (decode + pre-processing + model)")
        assert ms < 1000
