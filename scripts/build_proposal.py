"""Phase 1 — one-page project proposal PDF."""
import os
import sys
from reportlab.lib.units import cm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pdf_common import ROOT, P, H, SMALL, doc, header, table  # noqa: E402

out = os.path.join(ROOT, "project", "phase1", "Phase1_Proposal.pdf")
os.makedirs(os.path.dirname(out), exist_ok=True)

story = header("Project Proposal — Waste Sorting with CNNs", "Phase 1: Problem Definition and Planning")
story += [
    P("1. Problem", H),
    P("Recycling in Jordan relies largely on manual sorting, which is slow and error-prone; one wrong item can contaminate a whole "
      "recycling batch. We will build a vision pipeline that takes a photo of a single waste item and classifies its material, "
      "so that it could guide a smart bin or a sorting line. Input: one RGB photo. Output: one of six classes with a confidence."),
    P("2. Track and classes", H),
    P("<b>Track A — image classification</b>, 6 classes (requirement: at least 3): <b>cardboard, glass, metal, paper, plastic, trash</b> "
      "(non-recyclable)."),
    P("3. Data source and licence", H),
    P("<b>TrashNet</b> (G. Thung and M. Yang, Stanford CS229, 2016), github.com/garythung/trashnet, <b>MIT licence</b> (use permitted "
      "with citation). 2,527 labelled photos, 512×384, one object on a white board: cardboard 403, glass 501, metal 410, paper 594, "
      "plastic 482, trash 137 — well above the 200-image minimum. The data is <b>imbalanced</b> (trash = 5%), which shapes the split, "
      "the loss and the metrics below. A few of our own phone photos will be used only for the final demo on new input."),
    P("4. Planned split", H),
    P("<b>Stratified 70 / 15 / 15</b> (train 1,768 · validation 379 · test 380), fixed seed 42, saved to <i>split.csv</i>. "
      "Stratification keeps the 5% trash share in every split. Validation is used for model selection and early stopping; "
      "the test set is used <b>once</b>, at the end, so the reported numbers are on unseen data."),
    P("5. Planned pipeline", H),
    table([
        ["Stage", "Plan", "Course link"],
        ["Analysis", "Pixel shape/dtype, HSV histograms, Canny edge density per class", "Modules 1–2, Labs 1A/1B"],
        ["Pre-processing", "BGR→RGB, resize to 256×192 (INTER_AREA, keeps 4:3), ImageNet normalisation, "
                           "flips / ±15° rotation / colour jitter (train only)", "Module 1"],
        ["Model 0", "Classical baseline: HSV colour histogram + HOG + RBF-SVM", "Modules 1–2"],
        ["Model 1", "CNN from scratch: 4 × (Conv3×3–BN–ReLU–MaxPool), GAP, dropout", "Module 4, Lab 2B"],
        ["Model 2", "Fine-tuned ResNet-18 (ImageNet weights, two learning rates)", "Module 4–5 transfer learning"],
        ["Training", "Explicit PyTorch loop, AdamW, cosine LR, class-weighted cross-entropy, best-val checkpoint", "Labs 2A/2B"],
    ], [2.6 * cm, 10.2 * cm, 4.6 * cm]),
    P("6. Evaluation metrics", H),
    P("On the test set only: <b>accuracy</b>, <b>per-class precision and recall</b> (and F1), and the <b>confusion matrix</b>. "
      "Because of the imbalance, <b>macro-F1</b> is the main comparison metric. Error analysis: most-confused pairs, misclassified "
      "images, confidence of right vs wrong predictions, and robustness to blur and lighting changes."),
    P("7. Risks and mitigation", H),
    P("Rare trash class → class weights and per-class recall; look-alike classes (glass/plastic, paper/cardboard) → texture-aware CNN and "
      "error analysis; white-background bias → robustness tests and a few own photos in the demo; no local GPU → Google Colab T4."),
    P("8. Timeline", H),
    P("Week 4: proposal (this document). Week 12: dataset + split, pre-processing, baseline CNN with loss curves, progress report. "
      "Week 15: fine-tuned model, test evaluation, error analysis, 4–6 page report and 3–5 minute demo.", ),
    P("Tools: Python, OpenCV, PyTorch/torchvision, scikit-learn on Google Colab. Pre-trained weights and documentation will be cited.", SMALL),
]
doc(out, top=1.1).build(story)
print("wrote", out)
