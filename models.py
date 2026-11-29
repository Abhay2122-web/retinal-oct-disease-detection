
"""CNN architectures for retinal OCT disease classification."""

import torch.nn as nn
from torchvision import models


class CustomCNN(nn.Module):
    """Custom convolutional neural network."""

    def __init__(self, num_classes=4):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def build_model(
    name,
    num_classes=4,
    pretrained=True,
    freeze_backbone=False
):
    """Build one of the five supported architectures."""

    name = name.lower()

    if name == "custom_cnn":
        return CustomCNN(num_classes)

    if name == "resnet18":

        weights = (
            models.ResNet18_Weights.DEFAULT
            if pretrained else None
        )

        model = models.resnet18(weights=weights)

        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

        head = model.fc

    elif name == "vgg16":

        weights = (
            models.VGG16_Weights.DEFAULT
            if pretrained else None
        )

        model = models.vgg16(weights=weights)

        in_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(
            in_features,
            num_classes
        )

        head = model.classifier[6]

    elif name == "mobilenet_v2":

        weights = (
            models.MobileNet_V2_Weights.DEFAULT
            if pretrained else None
        )

        model = models.mobilenet_v2(weights=weights)

        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(
            in_features,
            num_classes
        )

        head = model.classifier[1]

    elif name == "densenet121":

        weights = (
            models.DenseNet121_Weights.DEFAULT
            if pretrained else None
        )

        model = models.densenet121(weights=weights)

        in_features = model.classifier.in_features
        model.classifier = nn.Linear(
            in_features,
            num_classes
        )

        head = model.classifier

    else:
        raise ValueError(f"Unknown model: {name}")

    if freeze_backbone:

        for parameter in model.parameters():
            parameter.requires_grad = False

        for parameter in head.parameters():
            parameter.requires_grad = True

    return model
