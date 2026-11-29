
import os
import torch
import pandas as pd

from torch.utils.data import DataLoader
from tqdm import tqdm

from config import IMAGE_SIZE
from data_utils import load_oct_dataset, HuggingFaceOCTDataset
from models import build_model


CHECKPOINT = "models/resnet18_balanced_aug_v1_best.pth"
OUTPUT = "outputs/resnet18_augmented_confidence_analysis.csv"

BATCH_SIZE = 4


def main():

    print("Loading augmented ResNet18 checkpoint...")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=False
    )

    class_names = checkpoint["class_names"]

    model = build_model(
        checkpoint["model_name"],
        num_classes=checkpoint["num_classes"],
        pretrained=False,
        freeze_backbone=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print("Loading OCT test dataset...")

    dataset = load_oct_dataset()

    test_dataset = HuggingFaceOCTDataset(
        dataset["test"],
        image_size=checkpoint.get("image_size", IMAGE_SIZE),
        training=False
    )

    loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    actual_labels = []
    probabilities = []

    print("Calculating prediction probabilities...")

    with torch.no_grad():

        for images, labels in tqdm(loader):

            images = images.to(device)

            logits = model(images)

            probs = torch.softmax(logits, dim=1)

            probabilities.extend(
                probs.cpu().numpy().tolist()
            )

            actual_labels.extend(
                labels.cpu().numpy().tolist()
            )

    results = pd.DataFrame({
        "actual_label": actual_labels,
        "actual_class": [
            class_names[i] for i in actual_labels
        ]
    })

    for i, class_name in enumerate(class_names):
        results[f"prob_{class_name}"] = [
            row[i] for row in probabilities
        ]

    results["predicted_label"] = [
        max(range(len(row)), key=lambda i: row[i])
        for row in probabilities
    ]

    results["predicted_class"] = [
        class_names[i]
        for i in results["predicted_label"]
    ]

    results["confidence"] = [
        max(row) for row in probabilities
    ]

    results["correct"] = (
        results["actual_label"] ==
        results["predicted_label"]
    )

    os.makedirs("outputs", exist_ok=True)

    results.to_csv(OUTPUT, index=False)

    print("\nDRUSEN confidence analysis")
    print("=" * 45)

    drusen = results[
        results["actual_class"] == "DRUSEN"
    ]

    for predicted_class in class_names:

        group = drusen[
            drusen["predicted_class"] == predicted_class
        ]

        if len(group) == 0:
            continue

        print(f"\nPredicted as {predicted_class}: {len(group)}")
        print(
            "Average predicted-class probability:",
            round(
                group[f"prob_{predicted_class}"].mean() * 100,
                2
            ),
            "%"
        )

        print(
            "Average DRUSEN probability:",
            round(
                group["prob_DRUSEN"].mean() * 100,
                2
            ),
            "%"
        )

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
