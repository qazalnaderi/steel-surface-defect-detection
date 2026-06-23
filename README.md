# steel-surface-defect-detection
# Steel Surface Defect Classification with CNNs and Transfer Learning

This project focuses on automatic classification of steel surface defects using convolutional neural networks and transfer learning.
The system classifies steel surface images into six defect categories and provides a simple desktop GUI for quick model testing.

## Overview

Surface defect detection is an important task in industrial quality control. Manual inspection can be slow, inconsistent, and sensitive to lighting conditions, operator fatigue, and production speed. This project uses deep learning models to classify steel surface defects from image data.

The project includes:

* A baseline CNN model: `SimpleCNN`
* A deeper custom CNN model: `DeeperCNN`
* A transfer learning model based on `ResNet18`
* Image preprocessing and augmentation
* Model evaluation using accuracy, loss, classification reports, and confusion matrices
* Grad-CAM visualization for model interpretability
* A Tkinter-based graphical user interface for testing saved models

## Defect Classes

The models classify images into the following six defect categories:

* `crazing`
* `inclusion`
* `patches`
* `pitted_surface`
* `rolled-in_scale`
* `scratches`

## Results

| Model     | Role              | Best Validation Accuracy | Test Accuracy | Test Loss | Parameters |
| --------- | ----------------- | ------------------------ | ------------- | --------- | ---------- |
| ResNet18  | Transfer Learning | 100.00%                  | 99.17%        | 0.0483    | 11,179,590 |
| DeeperCNN | Custom Deeper CNN | 97.69%                   | 96.39%        | 0.1038    | 11,026,246 |
| SimpleCNN | Baseline CNN      | 90.28%                   | 93.06%        | 0.2120    | 26,311,462 |

ResNet18 achieved the best final performance. This result shows the benefit of using transfer learning, especially when the dataset size is limited.

## Project Structure

```text
project
|
|-- assets
|   |-- gui.png
|   |-- prediction_example.png
|   |-- confusion_matrix_resnet18.png
|   |-- gradcam_examples.png
|
|-- benchmark
|   |-- Crazing
|   |-- Inclusion
|   |-- Patches
|   |-- Pitted Surface
|   |-- Rolled In Scale
|   |-- scratches
|
|-- docs
|   |-- steel_surface_defect_detection_report_fa.pdf
|
|-- models
|   |-- simple_cnn_checkpoint.pth
|   |-- best_deeper_cnn_checkpoint.pth
|   |-- resnet18_stage2_best.pth
|
|-- outputs
|
|-- samples
|
|-- app.py
|-- project.ipynb
|-- requirements.txt
|-- README.md
```

## Dataset

This project uses the NEU Surface Defect Database.

Dataset link:

```text
https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database
```

The dataset contains six typical surface defect classes of hot-rolled steel strips.
The full dataset is not included in this repository. Please download it from the dataset source and place it in the expected project directory before running the training notebook.

Recommended local dataset structure:

```text
dataset
|
|-- train
|   |-- crazing
|   |-- inclusion
|   |-- patches
|   |-- pitted_surface
|   |-- rolled-in_scale
|   |-- scratches
|
|-- test
|   |-- crazing
|   |-- inclusion
|   |-- patches
|   |-- pitted_surface
|   |-- rolled-in_scale
|   |-- scratches
```

## Pretrained Weights

For the transfer learning part, this project uses ResNet18 pretrained weights from TorchVision.

ResNet18 pretrained weights:

```text
https://download.pytorch.org/models/resnet18-f37072fd.pth
```

If the file is not available locally, TorchVision can also download the weights automatically when using the appropriate `ResNet18_Weights` configuration.

## Model Checkpoints

The GUI expects the trained model checkpoints to be placed inside the `models` directory:

```text
models/simple_cnn_checkpoint.pth
models/best_deeper_cnn_checkpoint.pth
models/resnet18_stage2_best.pth
```

Because trained model files can be large, they are not recommended to be stored directly in the GitHub repository.
A better approach is to upload them to GitHub Releases, Google Drive, or Hugging Face Hub, then provide the download links here.

Example:

```text
Download trained checkpoints:
https://github.com/YOUR_USERNAME/YOUR_REPOSITORY/releases
```

After downloading the checkpoints, place them in the `models` directory.

## Installation

Python version used in this project:

```text
Python 3.11
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment on Windows PowerShell:

```bash
.\.venv\Scripts\activate
```

If PowerShell blocks script execution, run:

```bash
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again:

```bash
.\.venv\Scripts\activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## Running the GUI

To run the final application:

```bash
python app.py
```

The GUI allows the user to:

1. Select one of the trained models:

   * SimpleCNN
   * DeeperCNN
   * ResNet18

2. Load a steel surface image.

3. Run inference.

4. View the predicted defect class and model confidence.

For quick testing, use images from the `benchmark` folder.

## Running the Notebook

The notebook `project.ipynb` contains the full training and evaluation pipeline, including:

* Dataset loading
* Image preprocessing
* Data augmentation
* CNN model definitions
* Model training
* Model evaluation
* Confusion matrix visualization
* Grad-CAM visualization
* Checkpoint saving

The notebook is not required for normal GUI usage.
Use it only if you want to inspect the training process or retrain the models.

## GUI Preview

Add a screenshot of the application here:

```md
![GUI Preview](assets/gui.png)
```

## Example Prediction

Add an example prediction image here:

```md
![Prediction Example](assets/prediction_example.png)
```

## Grad-CAM Visualization

Grad-CAM was used to inspect which image regions influenced the model predictions.

```md
![Grad-CAM Examples](assets/gradcam_examples.png)
```

## Technologies Used

* Python
* PyTorch
* TorchVision
* Pillow
* NumPy
* Matplotlib
* Scikit-learn
* Pandas
* Seaborn
* Tkinter

## Notes

* The full dataset is not included in this repository.
* Large model checkpoints should be downloaded separately.
* The GUI requires trained checkpoints to be available in the `models` folder.
* For best results, test the models on steel surface images with visual characteristics similar to the training dataset.

## Report

The full Persian project report is available here:

```text
docs/steel_surface_defect_detection_report_fa.pdf
```

## License

This repository is provided for educational and portfolio purposes.
Before redistributing the dataset or trained weights, check the license and usage terms of the original dataset and model sources.

## Authors

This project was developed as a university final project by:

- Ghazal Naderi
- Amirhossein Pasha

The project was originally developed collaboratively outside Git version control and later published on GitHub for documentation and portfolio purposes.
