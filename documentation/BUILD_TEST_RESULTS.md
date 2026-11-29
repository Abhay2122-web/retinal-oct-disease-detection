# Build-environment test results

Date: 2026-11-29

## Passed
- `python -m compileall -q .` — all Python files compiled.
- Offline forward-pass smoke test for CustomCNN, ResNet18, VGG16, MobileNetV2 and DenseNet121 — each returned `[1, 4]` logits.
- Grad-CAM smoke test for all five architectures using a synthetic 64×64 tensor — each returned a 64×64 heatmap, a valid class index and four probabilities summing to approximately 1.
- `python numpy_fundamentals.py` — completed; synthetic demonstration reached 100% test accuracy for its toy data (not OCT performance).
- `python verify_project.py` — required source-file presence and syntax checks passed.
- PowerPoint file reopened successfully with python-pptx.

## Not run / environment blockers
- Hugging Face dataset loading and end-to-end training were not run because the `datasets` package is not installed in this build environment and no dataset cache was provided.
- Streamlit browser test was not run because `streamlit` is not installed in this build environment.
- No `.pth` checkpoint binaries were present in the uploaded files, so checkpoint loading and real OCT inference could not be reproduced here. The user should copy their locally trained `resnet18_balanced_aug_v1_best.pth` into `models/`.

These checks establish source syntax and architecture/Grad-CAM smoke behavior only. They do not establish clinical validity or independently reproduce the user's reported test metrics.
