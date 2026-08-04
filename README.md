# Steel Surface Defect Classification

Deep-learning-based classification of six common steel surface defects using custom convolutional neural networks and transfer learning with ResNet18.

<p align="center">
  <img src="assets/model_comparison.png" alt="Final model comparison" width="820">
</p>

## Overview

Surface inspection is a critical stage of industrial quality control. Manual inspection can be slow, inconsistent, and affected by operator fatigue, lighting conditions, and production speed.

This project investigates automatic classification of steel surface defects using three deep-learning models:

- **SimpleCNN** — a baseline convolutional neural network
- **DeeperCNN** — a deeper custom CNN with an improved feature-extraction architecture
- **ResNet18** — a transfer-learning model trained through staged fine-tuning

The models classify steel surface images into six categories:

- `crazing`
- `inclusion`
- `patches`
- `pitted_surface`
- `rolled-in_scale`
- `scratches`

The repository also includes model evaluation, confusion matrices, training curves, Grad-CAM explanations, sample predictions, and a Tkinter desktop interface for local inference.

## Key Features

- Comparison of a baseline CNN, a deeper custom CNN, and ResNet18
- Transfer learning with staged ResNet18 fine-tuning
- Image preprocessing and mild data augmentation
- Evaluation using loss, accuracy, classification reports, and confusion matrices
- Per-class performance analysis
- Grad-CAM visual explanations
- Desktop GUI for loading images and testing trained models
- Persian technical report retained from the original university project

## Results

The final reported test results are shown below.

| Model | Role | Test Loss | Test Accuracy | Best Validation Accuracy | Parameters |
|---|---|---:|---:|---:|---:|
| **ResNet18** | Transfer-learning model | **0.0483** | **99.17%** | **100.00%** | 11,179,590 |
| **DeeperCNN** | Deeper custom CNN | 0.1038 | 96.39% | 97.69% | 11,026,246 |
| **SimpleCNN** | Baseline CNN | 0.2120 | 93.06% | 90.28% | 26,311,462 |

ResNet18 produced the strongest test performance, showing the value of transfer learning for this relatively small industrial image dataset.

> **Important:** The values above correspond to the final experiment summary. All result figures should be generated from the same final experiment logs before a formal release.

## Visual Results

### ResNet18 Confusion Matrix

The final ResNet18 model correctly classified 357 of 360 test images.

<p align="center">
  <img src="assets/resnet18_confusion_matrix.png" alt="ResNet18 confusion matrix" width="700">
</p>

### Per-Class Accuracy

<p align="center">
  <img src="assets/resnet18_per_class_accuracy.png" alt="ResNet18 per-class accuracy" width="760">
</p>

### ResNet18 Grad-CAM Explanations

Grad-CAM was used to inspect the regions that most strongly influenced the ResNet18 predictions. The examples below cover scratches, pitted surface, patches, and inclusion defects.

<p align="center">
  <img src="assets/resnet18_gradcam_examples.png" alt="ResNet18 Grad-CAM explanations for four steel defect classes" width="900">
</p>

The highlighted regions generally overlap with the visible defect patterns. These visualizations are qualitative explanations and should not be interpreted as precise defect-localization masks.

Additional experiment figures are available in the [`assets`](assets) directory.

## Dataset

This project uses the **NEU Surface Defect Database**, which contains six classes of common hot-rolled steel-strip defects.

Dataset source:

- https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database

The complete dataset is not included in this repository. Download it from the original source and place it in the expected local directory before starting training.

Recommended structure:

```text
dataset/
├── train/
│   ├── crazing/
│   ├── inclusion/
│   ├── patches/
│   ├── pitted_surface/
│   ├── rolled-in_scale/
│   └── scratches/
├── validation/
│   ├── crazing/
│   ├── inclusion/
│   ├── patches/
│   ├── pitted_surface/
│   ├── rolled-in_scale/
│   └── scratches/
└── test/
    ├── crazing/
    ├── inclusion/
    ├── patches/
    ├── pitted_surface/
    ├── rolled-in_scale/
    └── scratches/
```

The test confusion matrices used in the final evaluation contain 60 images per class, for a total of 360 test images.

## Model Development

### SimpleCNN

SimpleCNN was designed as the baseline model. It provides a direct reference for evaluating whether deeper feature extraction and transfer learning produce meaningful improvements.

### DeeperCNN

DeeperCNN extends the initial custom CNN design with a deeper feature extractor and architectural refinements. It achieved a substantial improvement over the baseline model.

### ResNet18

The complete ResNet18 transfer-learning pipeline was developed as a separate experimental branch of the project. Training was performed in two stages:

1. Train the newly replaced classification head while most pretrained layers remain frozen.
2. Unfreeze selected layers and fine-tune the network using a smaller learning rate.

<p align="center">
  <img src="assets/resnet18_stage1_curves.png" alt="ResNet18 stage-one training curves" width="820">
</p>

<p align="center">
  <img src="assets/resnet18_stage2_curves.png" alt="ResNet18 stage-two training curves" width="820">
</p>

## Project Structure

```text
steel-surface-defect-detection/
├── assets/
│   ├── model_comparison.png
│   ├── resnet18_confusion_matrix.png
│   ├── resnet18_per_class_accuracy.png
│   ├── gradcam_overview.png
│   └── additional experiment figures
├── benchmark/
│   └── example images grouped by defect class
├── docs/
│   └── steel_surface_defect_detection_report_fa.pdf
├── models/
│   └── generated model checkpoints
├── samples/
│   └── sample images for local inference
├── app.py
├── project.ipynb
├── requirements.txt
└── README.md
```

## Installation

The project was developed with Python 3.11.

Clone the repository:

```bash
git clone https://github.com/qazalnaderi/steel-surface-defect-detection.git
cd steel-surface-defect-detection
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate it on Linux or macOS:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```
## Pretrained Model

Download the trained ResNet18 checkpoint from the latest GitHub Release
and place it at:

models/resnet18_stage2_best.pth

## Training the Models

Open the project notebook:

```bash
jupyter notebook project.ipynb
```

Run the training pipeline to:

1. Load and preprocess the dataset.
2. Train SimpleCNN.
3. Train DeeperCNN.
4. Train and fine-tune ResNet18.
5. Evaluate the models.
6. Generate plots and Grad-CAM outputs.
7. Save the trained checkpoints in the `models/` directory.

The model checkpoints are generated locally during training and are not committed to the repository because the original training checkpoints are large.

## Running the Desktop Application

After the required checkpoints have been generated, run:

```bash
python app.py
```

The application allows the user to:

- choose one of the trained models;
- load a steel surface image;
- run local inference;
- view the predicted defect class;
- inspect the model confidence.

The application expects these checkpoint files:

```text
models/simple_cnn_checkpoint.pth
models/best_deeper_cnn_checkpoint.pth
models/resnet18_stage2_best.pth
```

Sample images are available in the `samples/` and `benchmark/` directories.

## Reproducibility Notes

For reliable reproduction of the reported results:

- preserve the same train, validation, and test split;
- perform data augmentation only on the training set;
- keep all transformed versions of a source image within the same split;
- record the random seed and package versions;
- select the best checkpoint using validation performance only;
- use the test set only for final evaluation.

Because this is a small image dataset, accidental overlap or near-duplicate images across splits can inflate performance. The data split should therefore be verified before using the results in a publication or production setting.

## Limitations

- The project performs image-level classification rather than defect localization or segmentation.
- The reported results are based on a controlled benchmark dataset.
- Performance has not been validated on images collected from a different industrial production line.
- Real-world deployment would require testing under changes in lighting, camera position, surface texture, image quality, and defect severity.
- Model confidence should not be treated as a calibrated probability without additional calibration experiments.

## Contributions

### Ghazal Naderi

- Designed and implemented the complete **ResNet18 transfer-learning pipeline**
- Developed the initial implementations of **SimpleCNN** and **DeeperCNN**
- Implemented staged ResNet18 fine-tuning, evaluation, and result analysis
- Established the main experimental comparison between the three architectures

### Amirhossein Pasha

- Refined and improved the initial **SimpleCNN** and **DeeperCNN** implementations
- Added **Grad-CAM** explainability to the custom CNN workflow
- Contributed to the final development of the custom-model experiments

## Academic and Development Context

This project was originally developed as a university final project. Persian comments and the Persian technical report were retained because the original academic submission was required to be documented in Persian.

A substantial portion of the project was developed collaboratively offline during an extended period of internet disruption in Iran. The completed codebase was later imported into GitHub in consolidated form, so the early commit history does not fully represent the incremental development process.

Subsequent improvements, documentation changes, refactoring, and reproducibility work are tracked through the current Git history.

## Report

The original Persian technical report is available at:

```text
docs/steel_surface_defect_detection_report_fa.pdf
```

## Responsible Use

This repository is intended for research, education, and portfolio demonstration. It should not be used as the sole quality-control mechanism in an industrial production environment without external validation, monitoring, and human oversight.

## License

The source code is released under the [MIT License](LICENSE). The dataset and
pretrained components remain subject to their original providers' terms.