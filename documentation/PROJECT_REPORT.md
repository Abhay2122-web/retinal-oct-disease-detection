# Project Report: Retinal Disease Detection Using Deep Learning on OCT Images

## 1. Problem statement
Develop an educational deep-learning workflow that classifies retinal OCT scans into CNV, DME, DRUSEN and NORMAL categories using image preprocessing, CNN architectures, evaluation metrics and Grad-CAM explanations.

## 2. Dataset
The project brief specifies the OCT2017 dataset obtained from Hugging Face. The working project uses dataset ID `zacharielegault/Kermany2017-OCT`, with `train` and `test` splits and four labels. The conversation's dataset inspection reported 108,309 training images and 1,000 test images. A stratified validation subset is sampled from the training split; the test split is not used for gradient updates.

## 3. Preprocessing
Images are converted to three-channel grayscale, resized to 224×224, converted to tensors and normalized using ImageNet mean and standard deviation. Training augmentation includes random horizontal flip, small rotation and mild brightness/contrast jitter. Validation and test transformations do not apply random augmentation.

## 4. Neural-network fundamentals
`numpy_fundamentals.py` demonstrates sigmoid, ReLU and tanh, softmax, forward propagation, cross-entropy loss and manual backpropagation on synthetic two-dimensional data. It is a teaching demonstration and not a model trained on OCT images.

## 5. Model architectures
The code implements a custom CNN and four torchvision transfer-learning architectures: ResNet18, VGG16, MobileNetV2 and DenseNet121. The classifier heads are replaced for four output classes. The custom CNN includes convolution, batch normalization, ReLU, max pooling, adaptive pooling and dropout.

## 6. Training and optimization
`train.py` supports stratified train/validation selection, AdamW optimization with weight decay, ReduceLROnPlateau scheduling, early stopping, class-weighted loss or balanced sampling (not simultaneously), and experiment-specific output names. Training and validation loss/accuracy are recorded per epoch.

## 7. Evaluation and observed result
The best reported experiment in the supplied conversation was ResNet18 with training augmentation and balanced sampling, trained for five epochs on a stratified 1,000-example training subset (850 train / 150 validation), batch size 4 and learning rate 1e-5.

| Metric | Reported result |
|---|---:|
| Test accuracy | 86.80% |
| Weighted precision | 0.8928 |
| Weighted recall | 0.8680 |
| Weighted F1 | 0.8573 |
| DRUSEN precision | 1.0000 |
| DRUSEN recall | 0.5280 |
| DRUSEN F1 | 0.6911 |

DRUSEN recall indicates that 132 of 250 DRUSEN test images were correctly classified in this run. Of the 250 DRUSEN examples, 82 were predicted as CNV, 34 as NORMAL and 2 as DME. These are the user's observed outputs, not independently reproduced in this build environment.

## 8. Explainability
`gradcam.py` produces approximate heatmaps for the supported architectures. Heatmaps should be reviewed against original OCT images and interpreted cautiously; they do not establish clinical validity.

## 9. Application
`app.py` provides a Streamlit interface with dataset exploration, upload-based prediction, class probabilities, Grad-CAM visualization, and an evaluation-results tab. A visible disclaimer states that this is an educational prototype and not a clinical diagnostic tool.

## 10. Limitations and future work
- DRUSEN recall is materially lower than recall for the other classes and needs further investigation.
- The reported experiment used a 1,000-example training subset, not the full training set.
- The same 1,000-image test split was used repeatedly during experimentation; an untouched external test set is needed for an unbiased final estimate.
- Model confidence is not calibrated clinical certainty.
- Grad-CAM is approximate and must not be interpreted as clinical evidence.
- Full end-to-end reproduction requires dataset access, package installation and the trained checkpoint binary.

## 11. Responsible-use statement
This project is for educational and research demonstration only. It is not a validated medical device and must not be used for diagnosis, treatment or patient-care decisions.
