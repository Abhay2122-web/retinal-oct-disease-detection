"""Offline smoke tests for all architectures and Grad-CAM (no dataset required)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from models import build_model
from gradcam import make_gradcam


def main():
    torch.set_num_threads(2)
    names = ["custom_cnn", "resnet18", "vgg16", "mobilenet_v2", "densenet121"]
    for name in names:
        model = build_model(name, num_classes=4, pretrained=False).eval()
        x = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            y = model(x)
        assert tuple(y.shape) == (1, 4), (name, y.shape)
        cam, class_id, probs = make_gradcam(model, x, name)
        assert cam.shape == (64, 64), (name, cam.shape)
        assert 0 <= class_id < 4
        assert probs.shape == (4,)
        assert abs(float(probs.sum()) - 1.0) < 1e-5
        print(f"PASS {name}: logits={tuple(y.shape)}, CAM={cam.shape}, class={class_id}")
        del model
    print("All architecture and Grad-CAM smoke tests passed.")


if __name__ == "__main__":
    main()
