"""Phase 3 final report (4-6 pages): story built from the numbers parsed in build_reports.py."""
import csv
import os
import re

from reportlab.lib.units import cm
from reportlab.platypus import Spacer

from pdf_common import H, SMALL, P, header, table


def build(g):
    """g: namespace dict of build_reports.py (cell/pngs/text/fig helpers and parsed numbers)."""
    pngs, text, fig, pct = g["pngs"], g["text"], g["fig"], g["pct"]
    S, summary, per_class, confused = g["S"], g["summary"], g["per_class"], g["confused"]
    n_wrong, conf_line, coverage, robust = g["n_wrong"], g["conf_line"], g["coverage"], g["robust"]
    svm_c, p_cnn, p_tl = g["svm_c"], g["p_cnn"], g["p_tl"]
    best_cnn, best_tl, best_mb, worst, best = g["best_cnn"], g["best_tl"], g["best_mb"], g["worst"], g["best"]

    sel = text("Final model chosen")
    final = re.search(r"Final model chosen on validation: (.+)", sel).group(1).strip()
    val = dict((k.strip(), float(v)) for k, v in re.findall(r"^(\S.*?)\s{2,}([\d.]+)$", sel.split("Final model")[0], re.M))
    fm = S[final.replace(" + TTA", "")]
    rn, mb, sc, cl = (S["ResNet-18 (fine-tuned)"], S["MobileNetV3-L (fine-tuned)"],
                      S["SimpleCNN (scratch)"], S["HSV+HOG+SVM"])
    p_mb = mb["parameters"]
    dep = list(csv.DictReader(open(os.path.join(g["WORK"], "deployment.csv"), encoding="utf-8")))
    D = {r["model"]: r for r in dep}
    tta_rows = [(m, val[m], val[m + " + TTA"]) for m in ("ResNet-18 (fine-tuned)", "MobileNetV3-L (fine-tuned)")]
    short = final.split(" (")[0]

    pc_rows = [["Class", "Precision", "Recall", "F1", "Test images"]] + \
              [[c, f"{v[0]:.3f}", f"{v[1]:.3f}", f"{v[2]:.3f}", str(v[3])] for c, v in per_class.items()]
    conf_txt = ", ".join(f"{t} → {p} ({n})" for t, p, n in confused[:4])
    cov70 = next(((c, a) for t, c, a in coverage if t == "70"), None)

    story = header("Waste Sorting with CNNs: A Vision Pipeline from Pixels to a Smart Bin", "Phase 3: Final Report (Track A)")
    story += [
        P("Abstract", H),
        P(f"We classify photos of single waste items into six material classes (cardboard, glass, metal, paper, plastic, trash) on the "
          f"TrashNet dataset (2,527 images). Classical pre-processing and analysis from Modules 1–2 feed four models compared on one "
          f"stratified split: a hand-crafted HSV-histogram + HOG + SVM baseline, a CNN trained from scratch, and two fine-tuned backbones "
          f"(ResNet-18 and the mobile-oriented MobileNetV3-Large). The final model was chosen on <b>validation only</b>: {short} "
          f"({pct(val[final])} validation). On the unseen test set (380 images) it reaches <b>{pct(fm['accuracy'])} accuracy</b> and "
          f"<b>{float(fm['macro F1']):.3f} macro-F1</b>, against {pct(sc['accuracy'])} for the scratch CNN and {pct(cl['accuracy'])} for the "
          f"classical baseline, while running in {D[final.replace(' + TTA', '')]['CPU ms / image']} ms per image on a laptop CPU. "
          "Beyond the labs we add test-time augmentation, Grad-CAM explanations, a t-SNE comparison of hand-made and learned features, "
          "robustness tests, a speed/size study and a smart-bin decision rule that asks a human when the model is unsure."),
        P("1. Problem and motivation", H),
        P("Manual sorting of recyclables is slow, and one wrong item can contaminate a whole batch. A camera that names the material of an "
          "item can open the right compartment of a smart bin. Input: one RGB photo of one item. Output: one of six classes, a confidence "
          "and a bin decision. We chose <b>Track A (classification)</b> because each photo contains a single object, so bounding boxes add "
          "no information. Because a bin has a small computer, not a GPU, model <b>speed and size</b> matter as much as accuracy."),
        P("2. Data", H),
        P("<b>Source and licence.</b> TrashNet (Thung &amp; Yang, Stanford CS229, 2016), MIT licence. 512×384 photos of one item on a "
          "white board: cardboard 403, glass 501, metal 410, paper 594, plastic 482, trash 137. "
          "<b>Split.</b> Stratified 70/15/15 with seed 42 (train 1,768, validation 379, test 380), saved to <i>split.csv</i>. "
          "Stratification keeps the 5% <i>trash</i> share in every split; validation drives every choice (SVM C, best epoch, TTA, final "
          "model); the test set is used once, at the end."),
        fig(pngs("Two random samples per class")[0], 16.5, "Figure 1 — Two random samples per class."),
        P("3. Classical pre-processing and analysis (Modules 1–2)", H),
        P("Every image is read with OpenCV, converted <b>BGR→RGB</b> (OpenCV's BGR order would swap red and blue for the pre-trained "
          "networks), <b>resized</b> to 256×192 with INTER_AREA (4× fewer pixels, same 4:3 aspect, no aliasing), and <b>normalised</b> with "
          "the ImageNet mean and standard deviation. Training images are <b>augmented</b> with horizontal/vertical flips, ±15° rotation and "
          "colour jitter, because items appear in any orientation and lighting. Histogram analysis in <b>HSV</b> and <b>Canny</b> edge "
          "density (σ=1 blur, thresholds 50/150 after comparing 10/50 and 150/250) showed that the white background dominates every "
          "histogram and that classes overlap on any single statistic — the motivation for learned features."),
        fig(pngs("Hue histogram")[0], 16.5, "Figure 2 — Hue and saturation histograms (one image per class) and Canny edge density per class."),
        P("4. Models", H),
        table([["Model", "Architecture and choices", "Trainable params"],
               ["HSV+HOG+SVM", f"8×8×8 HSV histogram (colour) + HOG from Sobel gradients, 9 bins per 8×8 cell (texture/shape); "
                               f"standardised; RBF-SVM, class-balanced, C={svm_c[0]} picked on validation", "—"],
               ["SimpleCNN", "4 × (Conv 3×3, pad 1 → BatchNorm → ReLU → MaxPool 2×2), 32→64→128→256 channels, global average pooling, "
                             "dropout 0.3, linear 256→6. Small and regularised for 1.7k images.", p_cnn],
               ["ResNet-18", "ImageNet weights (torchvision); final layer replaced by linear 512→6; whole network fine-tuned with two "
                             "learning rates (1e-4 body, 1e-3 head) so pre-trained features are adapted, not destroyed.", p_tl],
               ["MobileNetV3-L", "ImageNet weights; depthwise-separable convolutions, squeeze-and-excitation and hard-swish, designed for "
                                 "phones. Classifier head replaced (→6), fine-tuned with the same two-learning-rate recipe.", p_mb]],
              [2.6 * cm, 11.6 * cm, 3.2 * cm]),
        P("5. Training and model selection", H),
        P("All CNNs use the same explicit PyTorch loop (zero_grad → forward → loss → backward → step), <b>AdamW</b> (weight decay 1e-4), a "
          "<b>cosine learning-rate schedule</b>, batch size 32 and <b>class-weighted cross-entropy</b> (weights ∝ 1/frequency, so the rare "
          "<i>trash</i> class counts). SimpleCNN: lr 1e-3, 25 epochs; ResNet-18 and MobileNetV3: 12 epochs. After every epoch the "
          "validation loss/accuracy are measured and the best-validation weights are kept. Best validation accuracy: SimpleCNN "
          f"{pct(best_cnn)}, ResNet-18 {pct(best_tl)}, MobileNetV3 {pct(best_mb)}."),
        fig(pngs("hist_cnn = fit")[0], 13, "Figure 3 — SimpleCNN loss and accuracy curves."),
        fig(pngs("hist_tl = fit")[0], 13, "Figure 4 — ResNet-18 curves: transfer learning converges in a few epochs."),
        fig(pngs("hist_mb = fit")[0], 13, "Figure 5 — MobileNetV3-Large curves."),
        P("<b>Test-time augmentation (TTA).</b> At prediction time we also classify the horizontally flipped photo and average the two "
          "softmax outputs. " + "; ".join(f"{m.split(' (')[0]}: {pct(a)} → {pct(b)} with TTA" for m, a, b in tta_rows) +
          " on validation. TTA did <b>not</b> help (the model already saw flips during training), so it was not used — a negative result "
          f"we report honestly. The final model is the backbone with the best validation accuracy: <b>{final}</b>."),
        P("6. Evaluation on the unseen test set", H),
        table([["Model", "Accuracy", "Macro precision", "Macro recall", "Macro F1"]] +
              [[r["model"], r["accuracy"], r["macro precision"], r["macro recall"], r["macro F1"]] for r in summary],
              [5.4 * cm, 2.8 * cm, 3.2 * cm, 3.0 * cm, 3.0 * cm]),
        Spacer(1, 4),
        P(f"Transfer learning adds about 18–22 points over both the hand-crafted pipeline and the scratch CNN. On the test set ResNet-18 "
          f"scores higher ({pct(rn['accuracy'])}) than the selected {short} ({pct(fm['accuracy'])}), but on validation the order was "
          f"reversed ({pct(val['ResNet-18 (fine-tuned)'])} vs {pct(val[final])}). We keep the validation-based choice: picking the model "
          "after looking at test scores would make the test number optimistic. The 3-point gap on 380 images (≈12 images) is within the "
          "variance of a single split, which is why k-fold cross-validation is listed as an improvement."),
        P(f"Per-class results of the final model ({short}):", SMALL),
        table(pc_rows, [3.4 * cm, 2.8 * cm, 2.8 * cm, 2.8 * cm, 2.8 * cm]),
        Spacer(1, 4),
        fig(pngs("display_labels=CLASSES")[0], 17, f"Figure 6 — Test confusion matrices: SVM, SimpleCNN and {short} (rows: true, columns: predicted)."),
        P("7. Error analysis and explainability", H),
        P(f"{short} misclassifies <b>{n_wrong[0]} of {n_wrong[1]}</b> test images. The most frequent confusions are {conf_txt}. "
          f"The weakest class by recall is <b>{worst[0]}</b> ({worst[1][1]:.3f}); the strongest by F1 is <b>{best[0]}</b> ({best[1][2]:.3f}). "
          "Looking at the wrong images (Figure 7): flat paper and thin cardboard differ only in texture; shiny metal reflects its "
          "surroundings and can look like glass; transparent glass and plastic share shape and specular highlights. Even the rare "
          f"<i>trash</i> class reaches {per_class['trash'][1]:.3f} recall thanks to the class-weighted loss. Confidence is meaningful: mean "
          f"confidence is {conf_line[0]} on correct predictions vs {conf_line[1]} on wrong ones; "
          + "; ".join(f"trusting only predictions ≥ {t}% keeps {c}% of images at {float(a) * 100:.1f}% accuracy" for t, c, a in coverage[1:]) + "."),
        fig(pngs("Most confused pairs")[0], 16.5, "Figure 7 — Misclassified test images with true label, prediction and confidence."),
        P("<b>Grad-CAM.</b> To check that correct answers come for the right reason we compute Grad-CAM (Selvaraju et al., 2017) on "
          "ResNet-18's last convolutional block and overlay it with <i>cv2.applyColorMap</i>. On correct predictions the heat mostly covers "
          "the object, not the white background. On errors the model also looks at the object, but at cues shared with the wrong class "
          "(shiny reflections, transparency, printed labels) — the errors come from ambiguous appearance, not from looking in the wrong place."),
        fig(pngs("Grad-CAM — top")[0], 16.5, "Figure 8 — Grad-CAM heat maps: top row correct predictions, bottom row errors."),
        P("<b>Hand-made vs learned features (t-SNE).</b> Projecting the test images' features to 2-D shows why the classical baseline "
          "plateaus: HSV+HOG vectors of different classes overlap in one cloud, while the 512-d ResNet-18 features form six compact, "
          "mostly separate clusters — learned features encode material, hand-made ones mostly encode colour and edges."),
        fig(pngs("TSNE(")[0], 16, "Figure 9 — t-SNE of classical HSV+HOG features (left) and ResNet-18 learned features (right), test set."),
        P("<b>Robustness (Module 1 filters applied to the test set).</b> " +
          ", ".join(f"{k}: {pct(v)}" for k, v in robust.items()) +
          ". Darkening and brightening cost little, but strong blur removes the texture that separates paper from cardboard, and removing "
          "colour hurts glass/plastic/metal — the model relies on both colour and fine texture, so a bin camera needs focus and lighting."),
        fig(pngs("conv1.weight")[0], 12, "Figure 10 — ResNet-18's 64 learned 7×7 first-layer kernels: oriented edge (Sobel-like) and colour-blob detectors."),
        P("8. Deployment: accuracy vs speed vs size", H),
        table([["Model", "Test accuracy", "CPU ms / image", "Size (MB)", "Parameters"]] +
              [[r["model"], r["test accuracy"], r["CPU ms / image"], r["size (MB)"], r["parameters"]] for r in dep],
              [5.4 * cm, 2.8 * cm, 3.0 * cm, 2.6 * cm, 3.0 * cm]),
        Spacer(1, 4),
        P(f"MobileNetV3 is {float(D['ResNet-18 (fine-tuned)']['CPU ms / image']) / float(D['MobileNetV3-L (fine-tuned)']['CPU ms / image']):.1f}× "
          f"faster and {float(D['ResNet-18 (fine-tuned)']['size (MB)']) / float(D['MobileNetV3-L (fine-tuned)']['size (MB)']):.1f}× smaller "
          "than ResNet-18 — the right trade-off for a small computer inside a bin. "
          "<b>Smart-bin rule.</b> The demo maps classes to bins (cardboard/paper → PAPER, plastic/metal → PLASTIC &amp; METAL, glass → GLASS, "
          "trash → GENERAL) and refuses to act below 70% confidence (\"ask a human\")"
          + (f": on the test set this keeps {cov70[0]}% of items automatic at {float(cov70[1]) * 100:.1f}% accuracy." if cov70 else ".")),
        P("9. Limitations and concrete improvements", H),
        P("<b>Limitations.</b> TrashNet shows one clean item on a white board, so performance on cluttered, dirty, multi-item scenes will be "
          "lower; <i>trash</i> has only 137 images; results come from one split, so they carry some variance (see Section 6). "
          "<b>Improvements.</b> (1) Add 100+ local photos of Jordanian packaging on real backgrounds and fine-tune again; (2) k-fold "
          "cross-validation for error bars and a fairer model choice; (3) random crops and background replacement in augmentation; "
          "(4) ensemble ResNet-18 + MobileNetV3, selected on validation; (5) int8 quantisation / ONNX export and a test on a Raspberry Pi "
          "camera; (6) Track B (YOLOv8) to handle several items per image."),
        P("10. Demo", H),
        P("The notebook's final cell runs the final model on new photos (upload in Colab, file path or URL) with exactly the same "
          "pre-processing, shows the top-3 classes and prints the bin decision. The 3–5 minute demo video runs it on a few of "
          "our own phone photos of everyday waste items."),
        P("11. Conclusion", H),
        P(f"A complete pipeline — classical pre-processing, four models, validation-only model selection and an honest evaluation on unseen "
          f"data — shows that transfer learning beats both hand-crafted features and a scratch CNN on a small dataset "
          f"({pct(fm['accuracy'])} vs {pct(sc['accuracy'])} and {pct(cl['accuracy'])}). Grad-CAM, t-SNE, robustness and speed tests explain "
          "why it works, where it fails, and that it is fast enough to run inside a real smart bin."),
        P("References", H),
        P("[1] G. Thung, M. Yang. Classification of Trash for Recyclability Status. Stanford CS229, 2016. github.com/garythung/trashnet (MIT). "
          "[2] K. He, X. Zhang, S. Ren, J. Sun. Deep Residual Learning for Image Recognition. CVPR 2016. "
          "[3] A. Howard et al. Searching for MobileNetV3. ICCV 2019. "
          "[4] R. R. Selvaraju et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. ICCV 2017. "
          "[5] L. van der Maaten, G. Hinton. Visualizing Data using t-SNE. JMLR 2008. "
          "[6] N. Dalal, B. Triggs. Histograms of Oriented Gradients for Human Detection. CVPR 2005. "
          "[7] J. Canny. A Computational Approach to Edge Detection. IEEE TPAMI, 1986. "
          "[8] A. Fatayer. Computer Vision 0135326 course materials, labs 1A–3B. github.com/akramfatayer/zuj-cv. "
          "[9] PyTorch, torchvision, OpenCV and scikit-learn documentation.", SMALL),
    ]
    return story
