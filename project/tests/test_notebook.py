"""The executed project notebook ran end to end and produced every deliverable."""
import json
import os

from conftest import ROOT, WORK

NB = os.path.join(WORK, "executed.ipynb")


def load():
    return json.load(open(NB, encoding="utf-8"))


def test_no_cell_errors():
    errs = [o.get("ename") for c in load()["cells"] if c["cell_type"] == "code" for o in c.get("outputs", [])
            if o.get("output_type") == "error"]
    assert not errs, errs


def test_every_code_cell_ran():
    unrun = [i for i, c in enumerate(load()["cells"]) if c["cell_type"] == "code" and c.get("execution_count") is None]
    assert not unrun, f"cells never executed: {unrun}"


def test_no_stderr_warnings():
    warn = ["".join(o["text"]) for c in load()["cells"] if c["cell_type"] == "code" for o in c.get("outputs", [])
            if o.get("output_type") == "stream" and o.get("name") == "stderr"]
    assert not warn, warn[:2]


def test_required_project_elements_present():
    src = "\n".join("".join(c["source"]) for c in load()["cells"])
    for need in ["train_test_split", "stratify", "COLOR_BGR2RGB", "INTER_AREA", "Normalize", "calcHist", "Canny",
                 "zero_grad", "backward", "plot_history", "classification_report", "confusion_matrix", "predict_image",
                 "Limitations", "References"]:
        assert need in src, need


def test_saved_models_and_outputs():
    for f in ["models/mobilenetv3_large.pt", "models/resnet18.pt", "models/simplecnn.pt", "models/hsv_hog_svm.joblib",
              "models/model_meta.json", "split.csv", "test_summary.csv", "deployment.csv"]:
        assert os.path.getsize(os.path.join(WORK, f)) > 0, f


def test_reports_exist():
    for f in ["phase1/Phase1_Proposal.pdf", "phase2/Phase2_Progress_Report.pdf", "phase2/CV_Project_Waste_Sorting.ipynb",
              "phase3/Phase3_Final_Report.pdf"]:
        assert os.path.getsize(os.path.join(ROOT, f)) > 1000, f
