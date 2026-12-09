"""HTTP API of the demo website (Flask test client, no browser needed)."""
import io

import cv2
import numpy as np


def png(img):
    return io.BytesIO(cv2.imencode(".png", img)[1].tobytes())


def test_index_and_static(client):
    r = client.get("/")
    assert r.status_code == 200 and b"Smart Waste Sorting" in r.data
    for f in ("styles.css", "app.js"):
        assert client.get(f"/static/{f}").status_code == 200


def test_health(client):
    j = client.get("/api/health").get_json()
    assert j["status"] == "ok" and len(j["models_loaded"]) == 4 and not j["models_missing"]


def test_info(client):
    j = client.get("/api/info").get_json()
    assert j["n_samples"] == 380 and len(j["classes"]) == 6
    assert sum(j["samples_per_class"].values()) == 380
    assert j["final_key"] in j["models"]
    assert len(j["test_summary"]) >= 4 and len(j["figures"]) >= 12


def test_samples_paging_and_filter(client):
    a = client.get("/api/samples?limit=10").get_json()
    b = client.get("/api/samples?limit=10&offset=10").get_json()
    assert a["total"] == 380 and len(a["items"]) == 10
    assert not {i["id"] for i in a["items"]} & {i["id"] for i in b["items"]}
    g = client.get("/api/samples?cls=glass&limit=400").get_json()
    assert g["items"] and all(i["label"] == "glass" for i in g["items"]) and g["total"] == len(g["items"])
    assert client.get("/api/samples?cls=wood").status_code == 400
    assert client.get("/api/samples?limit=abc").status_code == 400


def test_sample_image(client):
    r = client.get("/api/sample-image/0")
    assert r.status_code == 200 and r.mimetype == "image/jpeg" and len(r.data) > 1000
    assert client.get("/api/sample-image/99999").status_code == 404
    assert client.get("/api/sample-image/abc").status_code == 404


def test_predict_sample(client):
    j = client.post("/api/predict", data={"sample_id": "3"}).get_json()
    assert j["label"] in j["probabilities"] and j["true_label"] and j["correct"] in (True, False)
    assert j["input_png"].startswith("data:image/png;base64,") and j["cam_png"].startswith("data:image/png;base64,")
    assert abs(sum(j["probabilities"].values()) - 1) < 1e-5


def test_predict_upload(client):
    import server
    img = cv2.imread(server.SAMPLES.iloc[0]["abs"])
    j =client.post("/api/predict", data={"file": (png(img), "photo.png"), "condition": "dark"},
                    content_type="multipart/form-data").get_json()
    assert j["true_label"] is None and j["correct"] is None and j["condition"] == "dark"


def test_predict_all_models(client):
    j = client.post("/api/predict", data={"sample_id": "7", "model": "all"}).get_json()
    assert len(j["results"]) == 4
    svm = next(r for r in j["results"] if r["model"] == "HSV+HOG+SVM")
    assert svm["confidence"] is None and svm["probabilities"] is None


def test_predict_errors(client):
    cases = [
        ({}, 400, "Choose a sample"),
        ({"sample_id": "-1"}, 400, "between"),
        ({"sample_id": "x"}, 400, "whole number"),
        ({"sample_id": "1", "model": "vgg"}, 400, "Unknown model"),
        ({"sample_id": "1", "condition": "sepia"}, 400, "Unknown test condition"),
        ({"file": (io.BytesIO(b"hello"), "a.jpg")}, 400, "not an image"),
        ({"file": (io.BytesIO(b""), "a.jpg")}, 400, "empty"),
    ]
    for data, code, msg in cases:
        r = client.post("/api/predict", data=data, content_type="multipart/form-data")
        assert r.status_code == code, (data, r.status_code)
        assert msg in r.get_json()["error"], (data, r.get_json())


def test_upload_too_large(client):
    big = io.BytesIO(b"0" * (11 * 1024 * 1024))
    r = client.post("/api/predict", data={"file": (big, "big.jpg")}, content_type="multipart/form-data")
    assert r.status_code == 413 and "10 MB" in r.get_json()["error"]


def test_get_on_predict_not_allowed(client):
    r = client.get("/api/predict")
    assert r.status_code == 405 and "error" in r.get_json()


def test_path_traversal_blocked(client):
    assert client.get("/static/../server.py").status_code == 404
    assert client.get("/static/..%2Fserver.py").status_code == 404


def test_works_offline_no_external_resources(client):
    """The demo must work without internet: no external scripts, styles or fonts."""
    import re
    for page in ("/", "/static/styles.css", "/static/app.js"):
        text = client.get(page).data.decode()
        assert not re.search(r'(src|href)="https?://', text), page
        assert "@import" not in text and "url(http" not in text, page


def test_server_skips_a_busy_port(monkeypatch):
    """Another program may already use port 8000; the server must pick the next free one."""
    import socket
    import server
    monkeypatch.delenv("PORT", raising=False)
    blocker = socket.socket()
    blocker.bind(("127.0.0.1", 0))
    blocker.listen()
    busy = blocker.getsockname()[1]
    try:
        assert not server.port_is_free(busy)
        assert server.port_is_free(server.pick_port())
        monkeypatch.setenv("PORT", "8123")
        assert server.pick_port() == 8123
    finally:
        blocker.close()
