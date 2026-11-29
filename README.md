# Retinal Disease Detection Using Deep Learning on OCT Images

An educational deep learning project for classifying retinal Optical Coherence Tomography (OCT) images into four categories: CNV, DME, DRUSEN and NORMAL.

**Important:** This project is an educational prototype, not a clinical diagnostic tool. It must not be used to make medical decisions or guide treatment.

## 1. Project Overview

The project uses deep learning and computer vision to classify OCT retinal images. It includes model training, performance evaluation, image prediction, and Grad-CAM visualization.

**Dataset:** OCT2017 — `zacharielegault/Kermany2017-OCT`

**Classes:**
- CNV
- DME
- DRUSEN
- NORMAL

**Dataset size:**
- Training split: 108,309 images
- Test split: 1,000 images

## 2. Technologies Used

- Python
- PyTorch
- TorchVision
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Streamlit
- Hugging Face Datasets
- Grad-CAM

## 3. Project Structure

```text
retinal_oct_complete_project/
│
├── app.py
├── train.py
├── models.py
├── data_utils.py
├── config.py
├── gradcam.py
├── compare_models.py
├── summarize_results.py
├── numpy_fundamentals.py
├── oct_dataset.py
├── save_sample_oct_images.py
├── verify_project.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   └── resnet18_submission_final_best.pth
│
├── outputs/
│   ├── resnet18_submission_final_metrics.json
│   ├── resnet18_submission_final_confusion_matrix.png
│   ├── resnet18_submission_final_training_curves.png
│   ├── resnet18_submission_final_training_history.csv
│   └── resnet18_submission_final_test_predictions.csv
│
├── data/
├── documentation/
├── presentation/
├── sample_oct_images/
├── scripts/
└── tests/
```

## 4. Main Project Components

| File | Purpose |
|---|---|
| `config.py` | Shared project settings |
| `data_utils.py` | Dataset loading and image transformations |
| `models.py` | Deep learning architectures |
| `train.py` | Model training and evaluation |
| `gradcam.py` | Grad-CAM visualization |
| `app.py` | Streamlit dashboard |
| `compare_models.py` | Architecture comparison |
| `summarize_results.py` | Results summary |
| `numpy_fundamentals.py` | NumPy neural network fundamentals |
| `oct_dataset.py` | Dataset exploration |
| `verify_project.py` | Project verification |

### Supported architectures

1. Custom CNN
2. ResNet18
3. VGG16
4. MobileNetV2
5. DenseNet121

All five architectures passed the architecture and Grad-CAM smoke tests using synthetic input tensors. The final reported experiment was trained using ResNet18.

## 5. Installation

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Internet access is required to download the Hugging Face dataset on first use.

## 6. Running the Project

Verify the project:

```powershell
python verify_project.py
```

Explore the dataset:

```powershell
python oct_dataset.py
```

Run the NumPy fundamentals demonstration:

```powershell
python numpy_fundamentals.py
```

### Train ResNet18

The final recorded experiment used:

```powershell
python train.py --model resnet18 --epochs 5 --max-train-samples 1000 --batch-size 4 --lr 0.00001 --balanced-sampling --run-name resnet18_submission_final
```

This experiment used 850 training samples and 150 validation samples from the selected training subset, with balanced sampling enabled.

### Launch the dashboard

```powershell
streamlit run app.py
```

The dashboard provides:
- Dataset explorer
- OCT image upload and prediction
- Class probability visualization
- Grad-CAM heatmaps
- Evaluation metrics
- Confusion matrices

## 7. Final ResNet18 Experiment Results

**Experiment:** `resnet18_submission_final`

**Model:** ResNet18

**Epochs:** 5

**Training time:** Approximately 8.78 minutes on CPU.

| Metric | Result |
|---|---:|
| Test accuracy | 86.80% |
| Weighted precision | 89.28% |
| Weighted recall | 86.80% |
| Weighted F1-score | 85.73% |
| Test images | 1,000 |
| Best validation accuracy | 91.33% |

### Class-wise performance

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| CNV | 73.86% | 97.20% | 83.94% |
| DME | 95.35% | 98.40% | 96.85% |
| DRUSEN | 100.00% | 52.80% | 69.11% |
| NORMAL | 87.90% | 98.80% | 93.03% |

### Confusion matrix

| Actual / Predicted | CNV | DME | DRUSEN | NORMAL |
|---|---:|---:|---:|---:|
| CNV | 243 | 7 | 0 | 0 |
| DME | 4 | 246 | 0 | 0 |
| DRUSEN | 82 | 2 | 132 | 34 |
| NORMAL | 0 | 3 | 0 | 247 |

**Main limitation:** DRUSEN recall is 52.80%. The model frequently confuses DRUSEN images with CNV images.

## 8. Evaluation Outputs

The final experiment generated:

- `resnet18_submission_final_best.pth` — trained model checkpoint.
- `resnet18_submission_final_metrics.json` — evaluation metrics.
- `resnet18_submission_final_confusion_matrix.png` — confusion matrix.
- `resnet18_submission_final_training_curves.png` — training and validation curves.
- `resnet18_submission_final_training_history.csv` — epoch-wise history.
- `resnet18_submission_final_test_predictions.csv` — test predictions.

The one-epoch smoke-test results are retained separately for comparison and are not the final model results.

## 9. Testing and Verification Status

The following checks were completed in the Windows development environment:

- Python source compilation.
- Five architecture smoke tests.
- Grad-CAM smoke tests for all five architectures.
- OCT2017 dataset loading.
- ResNet18 training for five epochs.
- Evaluation on the 1,000-image test split.
- Model checkpoint saving and loading.
- Streamlit dashboard launch.
- Dataset explorer verification.
- Image prediction verification.
- Grad-CAM visualization verification.
- Evaluation metrics and confusion matrix display.

The final checkpoint and evaluation artifacts are saved in the project folders.

## 10. Limitations and Future Improvements

- DRUSEN recall needs improvement.
- More training data and additional experiments may improve generalization.
- Evaluation should be repeated using a new, untouched external test dataset.
- The same test split was inspected during model experimentation, so 86.80% should be treated as an exploratory result rather than an independent benchmark.
- Softmax confidence is not calibrated medical certainty.
- Grad-CAM is an approximate visualization and does not prove clinically meaningful reasoning.
- This project is not intended for clinical diagnosis.

## 11. Future Scope

- Improve DRUSEN classification.
- Experiment with additional deep learning architectures.
- Evaluate on independent OCT datasets.
- Improve explainability visualizations.
- Add further dashboard analysis and reporting features.

---

**Project:** Retinal Disease Detection Using Deep Learning on OCT Images

**Primary model:** ResNet18

**Final recorded test accuracy:** 86.80%

**Application:** Streamlit

**Purpose:** Educational and academic project only.