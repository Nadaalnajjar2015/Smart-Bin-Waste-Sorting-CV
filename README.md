# Smart Bin: Waste Sorting with Computer Vision

Course project for Computer Vision (0135326), Al-Zaytoonah University of Jordan.
Track A (image classification): "Build a Vision Pipeline: From Classification to Detection".

Student: Nada Mohammad Kamal Alnajjar

## Presentation video
5-minute presentation with captions:
[watch on GitHub](https://github.com/Nadaalnajjar2015/Smart-Bin-Waste-Sorting-CV/blob/main/project/video/Smart_Bin_Presentation.mp4)
· [download MP4](https://github.com/Nadaalnajjar2015/Smart-Bin-Waste-Sorting-CV/raw/main/project/video/Smart_Bin_Presentation.mp4)

## Task
Sort photos of waste into 6 classes from TrashNet: cardboard, glass, metal, paper, plastic and trash.
Four models are compared on the same train/val/test split:

| Model | Type | Test accuracy |
|---|---|---|
| HSV + HOG features + SVM | Classical baseline | 0.734 |
| Simple CNN | Trained from scratch | 0.729 |
| ResNet-18 | Fine-tuned (ImageNet) | 0.945 |
| MobileNetV3-Large | Fine-tuned (ImageNet) | 0.913 |

## Layout
- `project/phase1/`: Phase 1 proposal (PDF)
- `project/phase2/`: Colab notebook `CV_Project_Waste_Sorting.ipynb` and the progress report
- `project/phase3/`: final report (PDF)
- `project/work/`: executed notebook, split file, result tables and saved models
- `project/demo_site/`: local Flask demo that runs the saved models (`python server.py --open`)
- `project/video/Smart_Bin_Presentation.mp4`: 5-minute presentation video with captions
- `project/tests/`: pytest suite and UI checks (`TEST_REPORT.md`)
- `scripts/`: generator scripts for the notebook and the reports

## Run
1. Open `project/phase2/CV_Project_Waste_Sorting.ipynb` in Google Colab and run all cells.
   The notebook downloads the dataset itself.
2. Demo site: `pip install flask torch torchvision scikit-learn opencv-python`, then
   `cd project/demo_site && python server.py --open`.

## Data and credits
- Dataset: TrashNet by G. Thung and M. Yang (MIT licence), https://github.com/garythung/trashnet.
  It is not stored in this repository.
- Pre-trained weights: torchvision ResNet-18 and MobileNetV3-Large (ImageNet).
