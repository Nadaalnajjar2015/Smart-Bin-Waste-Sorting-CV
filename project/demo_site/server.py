"""Local demo server for the waste-sorting project.

Run:  python project/demo_site/server.py   then open http://127.0.0.1:8000
Every prediction shown on the site is computed here, live, by the saved project models.
"""
import base64
import os
import sys
import time

import cv2
import pandas as pd
from flask import Flask, abort, jsonify, request, send_file, send_from_directory
from werkzeug.exceptions import HTTPException

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figures  # noqa: E402
from inference import MAX_BYTES, MODEL_FILES, PERTURBATIONS, WORK, InputError, Predictor  # noqa: E402

app = Flask(__name__, static_folder=os.path.join(HERE, "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES + 64 * 1024

PRED = None
SAMPLES = None


def init(model_dir=None):
    """Load models, the test split and the figures (called once at start-up and by the tests)."""
    global PRED, SAMPLES
    PRED = Predictor(model_dir) if model_dir else Predictor()
    split = pd.read_csv(os.path.join(WORK, "split.csv"))
    test = split[split["split"] == "test"].reset_index(drop=True)
    test["abs"] = [os.path.join(WORK, p) for p in test["path"]]
    SAMPLES = test[[os.path.exists(p) for p in test["abs"]]].reset_index(drop=True)
    figures.extract()
    return app


def png_b64(img_rgb):
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def sample_row(sid):
    try:
        sid = int(sid)
    except (TypeError, ValueError):
        raise InputError("sample_id must be a whole number.")
    if not 0 <= sid < len(SAMPLES):
        raise InputError(f"sample_id must be between 0 and {len(SAMPLES) - 1}.")
    return sid, SAMPLES.iloc[sid]


def read_input():
    """Returns (bgr image, true label or None, description)."""
    if "file" in request.files and request.files["file"].filename:
        f = request.files["file"]
        return PRED.decode(f.read()), None, f"uploaded file {f.filename}"
    if request.form.get("sample_id") not in (None, ""):
        sid, row = sample_row(request.form["sample_id"])
        bgr = cv2.imread(row["abs"], cv2.IMREAD_COLOR)
        return bgr, row["label"], f"test image #{sid} ({os.path.basename(row['path'])})"
    raise InputError("Choose a sample image or upload a photo first.")


def result_json(res, true_label):
    out = {k: res[k] for k in ("model", "label", "probabilities", "confidence", "bin", "decision", "unsure", "note")}
    out["input_png"] = png_b64(res["image"])
    out["cam_png"] = png_b64(PRED.overlay(res["image"], res["cam"])) if res["cam"] is not None else None
    out["true_label"] = true_label
    out["correct"] = None if true_label is None else res["label"] == true_label
    return out


@app.errorhandler(InputError)
def bad_input(e):
    return jsonify(error=str(e)), 400


@app.errorhandler(413)
def too_large(_e):
    return jsonify(error="The file is larger than 10 MB."), 413


@app.errorhandler(Exception)
def server_error(e):
    if isinstance(e, HTTPException):
        return jsonify(error=e.description), e.code
    app.logger.exception("unexpected error")
    return jsonify(error="Internal error while running the model. See the server window for details."), 500


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/health")
def health():
    return jsonify(status="ok", models_loaded=sorted(PRED.models), models_missing=PRED.missing)


@app.get("/api/info")
def info():
    m = PRED.meta
    return jsonify(classes=PRED.classes, final_model=m["final_model"], final_key=PRED.final_key,
                   threshold=PRED.threshold, models={k: v[0] for k, v in MODEL_FILES.items() if k in PRED.models},
                   val_acc=m["val_acc"], test_summary=m["test_summary"], robustness=m["robustness"],
                   deployment=m["deployment"], conditions=list(PERTURBATIONS), n_samples=len(SAMPLES),
                   samples_per_class=SAMPLES["label"].value_counts().reindex(PRED.classes).fillna(0).astype(int).to_dict(),
                   figures=sorted(os.listdir(figures.OUT)) if os.path.isdir(figures.OUT) else [])


@app.get("/api/samples")
def samples():
    cls = request.args.get("cls", "")
    if cls and cls not in PRED.classes:
        raise InputError(f"Unknown class {cls!r}.")
    try:
        limit = min(max(int(request.args.get("limit", 24)), 1), 400)
        offset = max(int(request.args.get("offset", 0)), 0)
    except ValueError:
        raise InputError("limit and offset must be whole numbers.")
    rows = SAMPLES if not cls else SAMPLES[SAMPLES["label"] == cls]
    page = rows.iloc[offset:offset + limit]
    return jsonify(total=len(rows), items=[{"id": int(i), "label": r["label"], "url": f"/api/sample-image/{int(i)}"}
                                           for i, r in page.iterrows()])


@app.get("/api/sample-image/<sid>")
def sample_image(sid):
    try:
        _, row = sample_row(sid)
    except InputError:
        abort(404)
    return send_file(row["abs"], mimetype="image/jpeg", max_age=3600)


@app.post("/api/predict")
def predict():
    bgr, true_label, source = read_input()
    model = request.form.get("model") or PRED.final_key
    condition = request.form.get("condition", "none")
    t0 = time.perf_counter()
    if model == "all":
        results = [result_json(PRED.predict(bgr, k, condition, want_cam=False), true_label)
                   for k in MODEL_FILES if k in PRED.models]
        return jsonify(source=source, condition=condition, results=results, ms=round((time.perf_counter() - t0) * 1000, 1))
    res = PRED.predict(bgr, model, condition)
    out = result_json(res, true_label)
    out.update(source=source, condition=condition, ms=round((time.perf_counter() - t0) * 1000, 1))
    return jsonify(out)


def port_is_free(port):
    """True when nothing answers on the port and we can bind it (another app may already use 8000)."""
    import socket
    with socket.socket() as s:
        s.settimeout(0.3)
        if s.connect_ex(("127.0.0.1", port)) == 0:
            return False
    try:
        with socket.socket() as s:
            s.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False


def pick_port():
    if os.environ.get("PORT"):
        return int(os.environ["PORT"])          # explicit choice: use it as given
    for port in range(8000, 8020):
        if port_is_free(port):
            return port
    raise SystemExit("No free port between 8000 and 8019. Set PORT to a free port, e.g.  set PORT=8123")


if __name__ == "__main__":
    init()
    port = pick_port()
    url = f"http://127.0.0.1:{port}"
    print(f"Models loaded: {sorted(PRED.models)} | test images: {len(SAMPLES)}")
    print(f"Open {url} in your browser (Ctrl+C to stop)")
    if "--open" in sys.argv:
        import threading
        import webbrowser
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
