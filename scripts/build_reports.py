"""Phase 2 progress report (1 page) and Phase 3 final report (4-6 pages) from the executed notebook."""
import base64
import io
import json
import os
import re
import sys

from reportlab.lib.units import cm
from reportlab.platypus import Image, KeepTogether, Spacer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pdf_common import CAP, H, ROOT, SMALL, P, doc, header, table  # noqa: E402

NB = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "project", "work", "executed.ipynb")
WORK = os.path.dirname(NB)
cells = json.load(open(NB, encoding="utf-8"))["cells"]


def cell(key):
    for c in cells:
        if c["cell_type"] == "code" and key in "".join(c["source"]):
            return c
    raise KeyError(key)


def pngs(key):
    return [base64.b64decode(o["data"]["image/png"]) for o in cell(key)["outputs"] if "data" in o and "image/png" in o["data"]]


def text(key):
    out = []
    for o in cell(key)["outputs"]:
        if o.get("output_type") == "stream" and o.get("name") == "stdout":
            out.append("".join(o["text"]))
    return "".join(out)


def fig(data, width_cm, caption):
    from PIL import Image as PI
    w, h = PI.open(io.BytesIO(data)).size
    img = Image(io.BytesIO(data), width=width_cm * cm, height=width_cm * cm * h / w)
    return KeepTogether([img, P(caption, CAP), Spacer(1, 4)])


# ---------- numbers ----------
import csv  # noqa: E402
summary = list(csv.DictReader(open(os.path.join(WORK, "test_summary.csv"), encoding="utf-8")))
S = {r["model"]: r for r in summary}
rn, sc, cl = S["ResNet-18 (fine-tuned)"], S["SimpleCNN (scratch)"], S["HSV+HOG+SVM"]
creport = text("per-class report")
per_class = {m[0]: (float(m[1]), float(m[2]), float(m[3]), int(m[4]))
             for m in re.findall(r"^\s*(cardboard|glass|metal|paper|plastic|trash)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)", creport, re.M)}
confused = re.findall(r"^\s+(\w+) -> (\w+)\s+(\d+) images", text("Most confused pairs"), re.M)
n_wrong = re.search(r"(\d+) of (\d+) test images misclassified", text("Most confused pairs")).groups()
conf_line = re.search(r"mean confidence: correct ([\d.]+) \| wrong ([\d.]+)", text("Most confused pairs")).groups()
coverage = re.findall(r">= (\d+)%: coverage (\d+)%, accuracy ([\d.]+)", text("Most confused pairs"))
robust = dict(re.findall(r"^(.+?)\s{2,}([\d.]+)$", text("perturbed_accuracy"), re.M))
svm_val = max(float(v) for v in re.findall(r"val acc=([\d.]+)", text("classical_features")))
svm_c = re.search(r"Selected C=(\d+); feature length = (\d+)", text("classical_features")).groups()
log_cnn, log_tl = text("hist_cnn = fit"), text("hist_tl = fit")
best_cnn = re.search(r"best val acc = ([\d.]+)", log_cnn).group(1)
best_tl = re.search(r"best val acc = ([\d.]+)", log_tl).group(1)
best_mb = re.search(r"best val acc = ([\d.]+)", text("hist_mb = fit")).group(1)
p_cnn = re.search(r"parameters: ([\d,]+)", log_cnn).group(1)
p_tl = re.search(r"parameters: ([\d,]+)", log_tl).group(1)
ep_time_tl = re.findall(r"\| (\d+)s", log_tl)
worst = min(per_class.items(), key=lambda kv: kv[1][1])
best = max(per_class.items(), key=lambda kv: kv[1][2])
pct = lambda v: f"{float(v) * 100:.1f}%"  # noqa: E731

# ---------- Phase 2: progress report ----------
os.makedirs(os.path.join(ROOT, "project", "phase2"), exist_ok=True)
out2 = os.path.join(ROOT, "project", "phase2", "Phase2_Progress_Report.pdf")
cnn_curve = pngs("hist_cnn = fit")[0]
story = header("Progress Report — Waste Sorting with CNNs", "Phase 2: Design and Implementation")
story += [
    P("1. Dataset and split", H),
    P("TrashNet (MIT licence), 2,527 labelled images in 6 classes, downloaded automatically by the notebook. Stratified split with seed 42: "
      "<b>train 1,768 · validation 379 · test 380</b>, saved to <i>split.csv</i>; overlap between splits is checked with an assert. "
      "The test set has not been used for any decision."),
    P("2. Pre-processing implemented (Modules 1–2)", H),
    P("Images are read with OpenCV and converted <b>BGR→RGB</b>, <b>resized</b> 512×384→256×192 with INTER_AREA (aspect kept), "
      "<b>normalised</b> with the ImageNet mean/std, and <b>augmented</b> on the training set only (flips, ±15° rotation, colour jitter). "
      "Analysis cells show pixel shape/dtype, per-class <b>HSV histograms</b> and <b>Canny edge density</b>, which revealed that the white "
      "background dominates all histograms and that no single hand-made statistic separates the classes."),
    P("3. Baseline models", H),
    table([["Model", "Details", "Validation accuracy"],
           ["Classical", f"HSV 8×8×8 histogram + Sobel-HOG ({svm_c[1]} features) + RBF-SVM, C={svm_c[0]} chosen on validation", pct(svm_val)],
           ["SimpleCNN", f"4 × (Conv3×3–BN–ReLU–MaxPool), GAP, dropout 0.3 · {p_cnn} parameters · AdamW lr 1e-3, cosine, "
                         "class-weighted cross-entropy, 25 epochs, batch 32", pct(best_cnn)]],
          [2.4 * cm, 11.0 * cm, 4.0 * cm]),
    Spacer(1, 4),
    fig(cnn_curve, 13.5, "Figure 1 — SimpleCNN baseline: training and validation loss / accuracy per epoch."),
    P("4. Next steps (to week 15)", H),
    P(f"Improve on the baseline with transfer learning — ResNet-18 (prototype: {pct(best_tl)} validation accuracy) and MobileNetV3-Large "
      f"(prototype: {pct(best_mb)}), an edge model for a real smart bin — plus test-time augmentation, chosen on validation only. Then evaluate "
      "all models once on the test set (accuracy, per-class precision/recall, confusion matrix), explain predictions with Grad-CAM, compare "
      "hand-made and learned features with t-SNE, test robustness to blur and lighting, measure CPU speed and model size, and record the "
      "demo on a few of our own phone photos."),
]
doc(out2, top=1.0).build(story)

# ---------- Phase 3: final report (story in phase3_story.py) ----------
from phase3_story import build as phase3_story  # noqa: E402
os.makedirs(os.path.join(ROOT, "project", "phase3"), exist_ok=True)
out3 = os.path.join(ROOT, "project", "phase3", "Phase3_Final_Report.pdf")
doc(out3).build(phase3_story(globals()))
print("wrote", out2, "and", out3)
