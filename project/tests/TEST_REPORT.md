# Internal Testing Report — Smart Waste Sorting (CV 0135326, Track A)

Internal document, not for submission. Date: 2 Dec 2026. Machine: Windows 11 laptop, CPU only
(torch 2.13.0+cpu, scikit-learn 1.6.1, OpenCV 5.0.0, Flask 3.1.3, Python 3.13).

## 1. What was tested

| Area | How | Tests |
|---|---|---|
| Project notebook | Full re-execution end to end (`jupyter nbconvert --execute`), about 110 min on CPU when the laptop stays awake (3 full runs done) | `tests/test_notebook.py` (6) |
| Dataset and split | Real files from TrashNet `dataset-resized` | `tests/test_data.py` (5) |
| All 4 models | Saved weights reloaded outside the notebook and run on the 380 real test photos | `tests/test_models.py` (20, some parametrised) |
| Demo website API | Flask test client against the real models | `tests/test_api.py` (14) |
| Demo website UI | Headless Microsoft Edge (Selenium) against the running server, desktop 1366 px and phone 390 px | `tests/ui_check.py` (26 checks) |

Run them:

```
cd project
python -m pytest tests -q -s                       # data, models, API, notebook
python demo_site/server.py                         # in a second window; prints its address
python tests/ui_check.py http://127.0.0.1:8001     # use the printed address
```

## 2. Model validation (real execution, nothing simulated)

The notebook saves every model (`project/work/models/`). The tests load those files with a separate
inference module (`demo_site/inference.py`), predict all 380 test photos again and compare with the
numbers the notebook printed.

| Model | Test accuracy (notebook) | Macro F1 | Reproduced by tests |
|---|---|---|---|
| HSV+HOG+SVM | 0.734 | 0.720 | yes (±0.003) |
| SimpleCNN (scratch) | 0.729 | 0.717 | yes |
| ResNet-18 (fine-tuned) | 0.945 | 0.949 | yes |
| MobileNetV3-L (fine-tuned, FINAL, chosen on validation 0.934) | 0.913 | 0.910 | yes |

- Three separate full runs (run 1 and two re-runs on 2 Dec) gave **identical** accuracy, precision, recall and F1
  for all four models (seeded, deterministic on CPU).
- Robustness of the final model reproduced: original 0.913, blur 9×9 0.845, blur 21×21 0.671, darker 0.887,
  brighter 0.903, grayscale 0.816.
- Confidence: correct answers average 0.98, wrong answers 0.78; at the 0.70 "unsure" threshold the bin
  decides on 96% of test photos with accuracy 0.934.
- Other model checks: predictions are not constant, probabilities sum to 1 and are deterministic, per-class
  recall is above chance for every class, Grad-CAM has the right shape/range and does not change the prediction,
  every test condition runs, grayscale / alpha-channel / JPG / BMP / WebP / odd-sized inputs work, bad inputs
  are rejected with clear messages, one prediction takes well under 1 s.
- CPU time per image is **not** reproducible exactly (it depends on what else the laptop is doing):
  MobileNet 17.9 / 27.9 / 21.7 ms in runs 1 / 2 / 3; ResNet-18 30.9 / 43.3 / 32.7 ms. MobileNet is faster in every run.

## 3. Issues found and fixed

| # | Issue | Fix | Retest |
|---|---|---|---|
| 1 | Notebook did not save the trained models, so nothing outside the notebook could use them | Added Step 13e: saves all 4 models + `model_meta.json` | Saved files present; tests reload them and reproduce the metrics |
| 2 | `read_any` returned `None` silently for an unreadable file | Reads with `IMREAD_COLOR` and raises a clear `ValueError` | Pass |
| 3 | Reference numbers in the notebook were out of order | Renumbered 1–8 | Pass |
| 4 | Website: lightbox CSS `display:grid` overrode `hidden`, so an invisible overlay blocked every click | Global `[hidden]{display:none!important}` | UI pass |
| 5 | Website: results table caused 27 px sideways scrolling on phones | `min-width:0` on grid children | UI pass (0 px) |
| 6 | Website text said MobileNet is "about 2× faster"; measured ratio is 1.5–1.7× | Text corrected | — |
| 7 | Notebook printed a Windows-only joblib warning (`wmic` missing) as a long stderr block in the t-SNE cell; the existing `LOKY_MAX_CPU_COUNT` line did not silence it | First try (warning filter) did not work because joblib also prints the traceback directly. Final fix: `LOKY_MAX_CPU_COUNT` = cores − 1, which skips the `wmic` probe; checked in isolation (0 stderr), then notebook re-executed | Pass (no stderr in any cell) |
| 8 | Test bug: two very confident photos both rounded to (1.0, 0, …) at 6 decimals and looked "identical" | Compare full-precision probabilities | Pass |
| 9 | UI test flakiness (lazy thumbnails, sticky header, smooth scroll) | Test waits/scrolls correctly | Pass |
| 10 | Demo server could not start: another program on this PC already listens on port 8000 (`An attempt was made to access a socket in a way forbidden by its access permissions`) | Server now picks the first free port 8000–8019 (or `PORT` if set) and prints it; `run_demo.bat` opens the right address itself | New test `test_server_skips_a_busy_port`; UI 26/26 on port 8001 |

Phase 2/3 report PDFs were regenerated from the new executed notebook (old copies kept in
`project/_backup_run1/reports/`). Page counts still meet the brief: Phase 1 = 1, Phase 2 = 1, Phase 3 = 5.

## 4. Final results

Final run on 2 Dec 2026, after all fixes, on the third full notebook execution:

| Suite | Result |
|---|---|
| `pytest tests` (data, models, API, notebook) | **58 passed, 0 failed** |
| `ui_check.py` (headless Edge, desktop + phone) | **26 passed, 0 failed** |
| Notebook execution | finished, 0 error outputs, 0 stderr outputs, all 43 cells run |
| Report PDFs | regenerated from the final notebook; 1 / 1 / 5 pages |

Failures seen during testing and not hidden: 2 pytest failures (issues 7 and 8) and the port clash (issue 10),
plus the website bugs 4 and 5. All were fixed and retested as listed in section 3.

Run the website:

```
double-click  project/demo_site/run_demo.bat
   or
cd project/demo_site
python server.py --open
```

It prints and opens the address (http://127.0.0.1:8000, or 8001+ if 8000 is busy). Keep the window open;
Ctrl+C stops it. Needs Python with flask, torch, torchvision, opencv-python, scikit-learn, joblib, pandas.

## 5. Limitations (honest)

- **Not run on Google Colab here.** The brief asks that the notebook runs end to end on Colab; it was verified
  only on this Windows CPU machine. It downloads the dataset itself and has a Colab download cell, but a real
  Colab run should be done once before submission.
- **Dataset domain.** TrashNet photos are single objects on a plain white board. Cluttered scenes, several
  items, or dark rooms are outside what the models learned; the website says so.
- **Dataset label noise.** 3 pairs of byte-identical images carry different labels in TrashNet
  (e.g. `glass115.jpg` = `metal91.jpg`). None of them is in the test set, so test numbers are not affected.
- **Small test set** (380 photos: 20 trash up to 89 paper), so ±2–3% differences between models are within noise.
- **Timing** numbers depend on the computer and its load (see section 2).
- The website runs locally only (127.0.0.1); it was not deployed or published, by design.
