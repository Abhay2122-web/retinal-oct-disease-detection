# Requirements traceability

| Requirement from supplied brief | Project file/evidence | Status in source bundle |
|---|---|---|
| OCT2017 data loading and four classes | `data_utils.py`, `config.py`, `oct_dataset.py` | Implemented; live download not run here |
| Class distribution and sample exploration | `app.py`, `oct_dataset.py`, `save_sample_oct_images.py` | Implemented |
| Resize, tensor conversion, normalization, augmentation | `data_utils.py` | Implemented |
| NumPy perceptron/neural network, activations, forward/backprop | `numpy_fundamentals.py` | Implemented as synthetic teaching demo |
| Custom CNN | `models.py` | Implemented |
| ResNet18, VGG16, MobileNetV2, DenseNet121 | `models.py` | Implemented; all architecture forward tests passed in build environment |
| Dropout, BatchNorm, L2/weight decay, early stopping | `models.py`, `train.py` | Implemented |
| Accuracy, precision, recall, F1, confusion matrix | `train.py` | Implemented; actual local metrics reported in README/report |
| Training/validation curves and history | `train.py` | Implemented |
| Model comparison | `compare_models.py`, `summarize_results.py` | Implemented; full five-model runs not performed here |
| Misclassification analysis | `generate_balanced_predictions.py`, `inspect_drusen_errors.py`, `inspect_augmented_drusen_cnv.py`, `analyze_drusen_confidence.py` | Implemented; confidence script requires the checkpoint and dataset |
| Grad-CAM | `gradcam.py`, `app.py` | Implemented; synthetic forward/backward test passed |
| Streamlit upload, prediction, confidence, visualization, disclaimer | `app.py` | Source present; browser test not run because Streamlit not installed here |
| Project report | `documentation/PROJECT_REPORT.md` | Included |
| Presentation | `presentation/Retinal_Disease_Detection.pptx` | Included |
| README and setup instructions | `README.md` | Included |
| Trained reusable checkpoint | `models/*.pth` | **Not included**: checkpoint files were not among uploaded files; copy local `resnet18_balanced_aug_v1_best.pth` and other trained models here |
| Independent test/generalization claim | Test split used, but reused during iteration | Limitation disclosed; fresh external test set recommended |
