
import os
import torch
import pandas as pd

from torch.utils.data import DataLoader
from tqdm import tqdm

from config import IMAGE_SIZE
from data_utils import load_oct_dataset, HuggingFaceOCTDataset
from models import build_model


CHECKPOINT_PATH = "models/resnet18_balanced_85pct.pth"
OUTPUT_PATH = "outputs/resnet18_balanced_85pct_test_predictions.csv"

BATCH_SIZE = 4


def main():

    print("=" * 60)
    print("RESNET18 BALANCED MODEL - TEST PREDICTIONS")
    print("=" * 60)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    # Load checkpoint
    print("\nLoading saved checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False
    )

    class_names = checkpoint["class_names"]

    print("Model:", checkpoint["model_name"])
    print("Classes:", class_names)

    # Load test dataset
    print("\nLoading OCT dataset...")

    dataset = load_oct_dataset()
    test_split = dataset["test"]

    test_dataset = HuggingFaceOCTDataset(
        test_split,
        image_size=checkpoint.get("image_size", IMAGE_SIZE),
        training=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Test samples:", len(test_dataset))

    # Build the exact model architecture
    print("\nBuilding ResNet18...")

    model = build_model(
        name=checkpoint["model_name"],
        num_classes=checkpoint["num_classes"],
        pretrained=False,
        freeze_backbone=False
    )

    # Load trained parameters
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    actual_labels = []
    predicted_labels = []

    # Generate predictions
    print("\nGenerating predictions...")

    with torch.no_grad():

        for images, labels in tqdm(
            test_loader,
            desc="Testing"
        ):

            images = images.to(device)

            outputs = model(images)

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            actual_labels.extend(
                labels.cpu().numpy().tolist()
            )

            predicted_labels.extend(
                predictions.cpu().numpy().tolist()
            )

    # Prepare prediction results
    results = pd.DataFrame({

        "actual_label": actual_labels,

        "predicted_label": predicted_labels,

        "actual_class": [
            class_names[i] for i in actual_labels
        ],

        "predicted_class": [
            class_names[i] for i in predicted_labels
        ]

    })

    results["correct"] = (
        results["actual_label"]
        == results["predicted_label"]
    )

    # Save prediction CSV
    os.makedirs("outputs", exist_ok=True)

    results.to_csv(
        OUTPUT_PATH,
        index=False
    )

    # Calculate accuracy
    accuracy = results["correct"].mean() * 100

    print("\n" + "=" * 60)
    print("PREDICTION RESULTS")
    print("=" * 60)

    print("Total test images:", len(results))

    print(f"Accuracy: {accuracy:.2f}%")

    print("\nClass-wise results:")

    for class_name in class_names:

        class_data = results[
            results["actual_class"] == class_name
        ]

        correct = int(
            class_data["correct"].sum()
        )

        total = len(class_data)

        print(
            f"{class_name}: {correct}/{total} "
            f"({correct / total * 100:.2f}%)"
        )

    print("\nPrediction CSV saved:", OUTPUT_PATH)

    print("\nPrediction generation completed!")


if __name__ == "__main__":
    main()
