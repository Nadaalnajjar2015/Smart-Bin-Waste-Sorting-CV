"""Copy the real result figures out of the executed project notebook into static/figures/ (no figure is redrawn)."""
import base64
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
NOTEBOOK = os.environ.get("WASTE_NOTEBOOK", os.path.normpath(os.path.join(HERE, "..", "work", "executed.ipynb")))
OUT = os.path.join(HERE, "static", "figures")

# figure file -> (text that identifies the notebook cell, which PNG of that cell)
FIGURES = {
    "class_counts.png": ('counts.plot.bar(', 0),
    "samples.png": ('Two random samples per class', 0),
    "histograms_edges.png": ('Hue histogram (one image per class)', 0),
    "canny_thresholds.png": ('Hue histogram (one image per class)', 1),
    "augmented_batch.png": ('Augmented training batch', 0),
    "loss_simplecnn.png": ('plot_history(hist_cnn', 0),
    "loss_resnet18.png": ('plot_history(hist_tl', 0),
    "loss_mobilenet.png": ('plot_history(hist_mb', 0),
    "confusion_matrices.png": ('display_labels=CLASSES', 0),
    "misclassified.png": ('Most confused pairs', 0),
    "confidence.png": ('Most confused pairs', 1),
    "conv1_kernels.png": ('resnet.conv1.weight', 0),
    "gradcam_grid.png": ('def grad_cam(', 0),
    "tsne.png": ('from sklearn.manifold import TSNE', 0),
}


def extract(notebook=NOTEBOOK, out=OUT):
    """Write the figures; returns the list of figure names written. Skips work if they are newer than the notebook."""
    if not os.path.exists(notebook):
        return []
    os.makedirs(out, exist_ok=True)
    stamp = os.path.getmtime(notebook)
    if all(os.path.exists(os.path.join(out, f)) and os.path.getmtime(os.path.join(out, f)) >= stamp for f in FIGURES):
        return sorted(FIGURES)
    nb = json.load(open(notebook, encoding="utf-8"))
    written = []
    for fname, (key, nth) in FIGURES.items():
        cells = [c for c in nb["cells"] if c["cell_type"] == "code" and key in "".join(c["source"])]
        if not cells:
            continue
        pngs = [o["data"]["image/png"] for o in cells[0].get("outputs", []) if "image/png" in o.get("data", {})]
        if nth < len(pngs):
            data = pngs[nth] if isinstance(pngs[nth], str) else "".join(pngs[nth])
            with open(os.path.join(out, fname), "wb") as f:
                f.write(base64.b64decode(data))
            written.append(fname)
    return sorted(written)


if __name__ == "__main__":
    print(extract())
