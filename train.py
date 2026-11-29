
"""
RETINAL DISEASE DETECTION USING DEEP LEARNING ON OCT IMAGES

Supported models:
    1. Custom CNN
    2. ResNet18
    3. VGG16
    4. MobileNetV2
    5. DenseNet121

Features:
    - Pretrained model support
    - Class-weighted loss for all models
    - Balanced sampling
    - Training and validation
    - Early stopping
    - Learning rate scheduling
    - Model checkpoint saving
    - Classification report
    - Confusion matrix
    - Training curves
    - Test prediction CSV
    - Experiment-specific output files

Examples:

    python train.py --model resnet18 --epochs 3

    python train.py --model resnet18 --epochs 3 --balanced-sampling

    python train.py --model resnet18 --epochs 3 --weighted-loss

    python train.py --model resnet18 --epochs 3 --weighted-loss --weight-power 0.5
"""

import argparse
import csv
import json
import random
import time

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, WeightedRandomSampler

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from sklearn.model_selection import train_test_split

from tqdm import tqdm

from config import IMAGE_SIZE, MODEL_DIR, OUTPUT_DIR

from data_utils import (
    HuggingFaceOCTDataset,
    get_class_names,
    load_oct_dataset,
    set_seed,
)

from models import build_model


# =========================================================
# 1. ARGUMENTS
# =========================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="Train and evaluate OCT disease classifier."
    )

    parser.add_argument(
        "--model",
        default="resnet18",
        choices=[
            "custom_cnn",
            "resnet18",
            "vgg16",
            "mobilenet_v2",
            "densenet121",
        ],
    )

    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--no-pretrained",
        action="store_true"
    )

    parser.add_argument(
        "--freeze-backbone",
        action="store_true"
    )

    parser.add_argument(
        "--weighted-loss",
        action="store_true",
        help="Enable class-weighted loss for any supported model."
    )

    parser.add_argument(
        "--weight-power",
        type=float,
        default=1.0
    )

    parser.add_argument(
        "--balanced-sampling",
        action="store_true",
        help="Enable balanced sampling."
    )

    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Unique name for this experiment."
    )

    return parser.parse_args()


# =========================================================
# 2. EXPERIMENT NAME
# =========================================================

def get_run_name(args):

    if args.run_name:

        name = args.run_name.strip()

        if not name:
            raise ValueError("Run name cannot be empty.")

    else:

        name = args.model

        if args.weighted_loss:
            name += "_weighted"

        if args.balanced_sampling:
            name += "_balanced"

    safe_name = "".join(
        character
        if character.isalnum() or character in "_-"
        else "_"
        for character in name
    )

    return safe_name


# =========================================================
# 3. DATA LOADERS
# =========================================================

def create_loaders(dataset, args, device):

    train_split = dataset["train"]
    test_split = dataset["test"]

    labels = np.asarray(
        train_split["label"],
        dtype=np.int64
    )

    all_indices = np.arange(len(labels))

    if 0 < args.max_train_samples < len(all_indices):

        if args.max_train_samples < len(np.unique(labels)):
            raise ValueError(
                "max-train-samples must be at least the number of classes."
            )

        selected, _ = train_test_split(
            all_indices,
            train_size=args.max_train_samples,
            stratify=labels,
            random_state=args.seed,
        )

    else:

        selected = all_indices

    selected_labels = labels[selected]

    train_indices, val_indices = train_test_split(
        selected,
        test_size=0.15,
        stratify=selected_labels,
        random_state=args.seed,
    )

    train_ds = HuggingFaceOCTDataset(
        train_split,
        indices=train_indices,
        image_size=args.image_size,
        training=True,
    )

    val_ds = HuggingFaceOCTDataset(
        train_split,
        indices=val_indices,
        image_size=args.image_size,
        training=False,
    )

    test_ds = HuggingFaceOCTDataset(
        test_split,
        image_size=args.image_size,
        training=False,
    )

    common = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
    }

    if args.balanced_sampling:

        training_labels = labels[train_indices]

        class_counts = np.bincount(
            training_labels,
            minlength=len(get_class_names(train_split)),
        )

        inverse_counts = 1.0 / np.maximum(class_counts, 1)

        sample_weights = inverse_counts[training_labels]

        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(
                sample_weights,
                dtype=torch.double,
            ),
            num_samples=len(sample_weights),
            replacement=True,
        )

        train_loader = DataLoader(
            train_ds,
            sampler=sampler,
            shuffle=False,
            **common,
        )

        print("\nBalanced sampling enabled.")
        print("Original class counts:", class_counts.tolist())

    else:

        train_loader = DataLoader(
            train_ds,
            shuffle=True,
            **common,
        )

    val_loader = DataLoader(
        val_ds,
        shuffle=False,
        **common,
    )

    test_loader = DataLoader(
        test_ds,
        shuffle=False,
        **common,
    )

    print(f"Training samples:   {len(train_ds):,}")
    print(f"Validation samples: {len(val_ds):,}")
    print(f"Testing samples:    {len(test_ds):,}")

    return train_loader, val_loader, test_loader


# =========================================================
# 4. CLASS WEIGHTS
# =========================================================

def calculate_class_weights(
    dataset,
    class_names,
    weight_power=1.0
):

    labels = torch.as_tensor(
        dataset.split["label"],
        dtype=torch.long,
    )[dataset.indices]

    counts = torch.bincount(
        labels,
        minlength=len(class_names),
    ).float()

    if torch.any(counts == 0):
        raise ValueError(
            "At least one class has no training samples."
        )

    weights = (
        counts.sum()
        / (len(class_names) * counts)
    ) ** weight_power

    weights = weights / weights.mean()

    print("\nTraining class counts:", counts.tolist())
    print("Calculated class weights:", weights.tolist())

    return weights


# =========================================================
# 5. TRAIN ONE EPOCH
# =========================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device
):

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(
        loader,
        desc="Training",
        leave=False
    ):

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        batch_count = labels.size(0)

        total_loss += loss.item() * batch_count

        correct += (
            outputs.argmax(1) == labels
        ).sum().item()

        total += batch_count

    return (
        total_loss / max(total, 1),
        correct / max(total, 1),
    )


# =========================================================
# 6. VALIDATION
# =========================================================

def evaluate_validation(
    model,
    loader,
    criterion,
    device
):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            correct += (
                outputs.argmax(1) == labels
            ).sum().item()

            total += labels.size(0)

    return (
        total_loss / max(total, 1),
        correct / max(total, 1),
    )


# =========================================================
# 7. TEST PREDICTIONS
# =========================================================

def predict(model, loader, device):

    model.eval()

    actual = []
    predicted = []

    with torch.no_grad():

        for images, labels in tqdm(
            loader,
            desc="Testing"
        ):

            images = images.to(device)

            outputs = model(images)

            predictions = outputs.argmax(1)

            actual.extend(labels.tolist())

            predicted.extend(
                predictions.cpu().tolist()
            )

    return actual, predicted


# =========================================================
# 8. CONFUSION MATRIX
# =========================================================

def save_confusion_matrix(
    actual,
    predicted,
    class_names,
    output_path,
    model_name
):

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=list(range(len(class_names))),
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    image = ax.imshow(matrix, cmap="Blues")

    fig.colorbar(image, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title=f"Confusion Matrix - {model_name}",
    )

    plt.setp(
        ax.get_xticklabels(),
        rotation=35,
        ha="right",
    )

    threshold = matrix.max() / 2 if matrix.size else 0

    for row in range(matrix.shape[0]):

        for col in range(matrix.shape[1]):

            ax.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if matrix[row, col] > threshold
                    else "black"
                ),
            )

    fig.tight_layout()

    try:

        output_path = Path(output_path).resolve()

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        fig.savefig(
            str(output_path),
            format="png",
            dpi=160,
            bbox_inches="tight",
        )

        print("Confusion matrix saved:", output_path)

    except (OSError, ValueError) as error:

        print("WARNING: Could not save confusion matrix:", error)

    finally:

        plt.close(fig)


# =========================================================
# 9. TRAINING CURVES
# =========================================================

def save_training_curves(
    history,
    output_path,
    run_name
):

    if not history:
        return

    epochs = [
        row["epoch"]
        for row in history
    ]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 4)
    )

    axes[0].plot(
        epochs,
        [row["train_loss"] for row in history],
        label="Training loss",
    )

    axes[0].plot(
        epochs,
        [row["validation_loss"] for row in history],
        label="Validation loss",
    )

    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(
        epochs,
        [row["train_accuracy"] for row in history],
        label="Training accuracy",
    )

    axes[1].plot(
        epochs,
        [row["validation_accuracy"] for row in history],
        label="Validation accuracy",
    )

    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    fig.suptitle(run_name)

    fig.tight_layout()

    try:

        output_path = Path(output_path).resolve()

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        fig.savefig(
            str(output_path),
            dpi=160,
            bbox_inches="tight",
        )

        print("Training curves saved:", output_path)

    except (OSError, ValueError) as error:

        print("WARNING: Could not save training curves:", error)

    finally:

        plt.close(fig)


# =========================================================
# 10. MAIN
# =========================================================

def main():

    args = parse_args()

    if args.epochs < 1:
        raise ValueError("Epochs must be at least 1.")

    if args.batch_size < 1:
        raise ValueError("Batch size must be at least 1.")

    if args.image_size < 32:
        raise ValueError("Image size must be at least 32.")

    if args.patience < 1:
        raise ValueError("Patience must be at least 1.")

    if args.lr <= 0:
        raise ValueError("Learning rate must be positive.")

    if args.weight_power < 0:
        raise ValueError("Weight power cannot be negative.")

    if args.workers < 0:
        raise ValueError("Workers cannot be negative.")

    if args.weighted_loss and args.balanced_sampling:

        raise ValueError(
            "Use weighted loss or balanced sampling separately "
            "for controlled experiments."
        )

    run_name = get_run_name(args)

    set_seed(args.seed)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 60)
    print("RETINAL OCT DISEASE CLASSIFICATION")
    print("Model:", args.model)
    print("Experiment:", run_name)
    print("Device:", device)
    print("Weighted loss:", args.weighted_loss)
    print("Balanced sampling:", args.balanced_sampling)
    print("=" * 60)

    model_dir = Path(MODEL_DIR)
    output_dir = Path(OUTPUT_DIR)

    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = model_dir / f"{run_name}_best.pth"

    metrics_path = output_dir / f"{run_name}_metrics.json"

    history_path = output_dir / f"{run_name}_training_history.csv"

    curve_path = output_dir / f"{run_name}_training_curves.png"

    matrix_path = output_dir / f"{run_name}_confusion_matrix.png"

    predictions_path = output_dir / f"{run_name}_test_predictions.csv"

    print("\nLoading OCT dataset...")

    dataset = load_oct_dataset()

    class_names = get_class_names(dataset["train"])

    num_classes = len(class_names)

    print("Classes:", class_names)

    train_loader, val_loader, test_loader = create_loaders(
        dataset,
        args,
        device,
    )

    print("\nBuilding model...")

    model = build_model(
        name=args.model,
        num_classes=num_classes,
        pretrained=not args.no_pretrained,
        freeze_backbone=args.freeze_backbone,
    ).to(device)

    # -----------------------------------------------------
    # LOSS FUNCTIONS
    # -----------------------------------------------------

    class_weights = None

    if args.weighted_loss:

        class_weights = calculate_class_weights(
            train_loader.dataset,
            class_names,
            args.weight_power,
        ).to(device)

        training_criterion = nn.CrossEntropyLoss(
            weight=class_weights
        )

    else:

        training_criterion = nn.CrossEntropyLoss()

    # Use ordinary validation loss for model selection.
    validation_criterion = nn.CrossEntropyLoss()

    parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    if not parameters:
        raise ValueError("No trainable model parameters found.")

    optimizer = torch.optim.AdamW(
        parameters,
        lr=args.lr,
        weight_decay=1e-4,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=1,
        factor=0.5,
    )

    best_val_loss = float("inf")

    epochs_without_improvement = 0

    history = []

    start_time = time.time()

    # -----------------------------------------------------
    # TRAINING LOOP
    # -----------------------------------------------------

    for epoch in range(1, args.epochs + 1):

        print(f"\nEpoch {epoch}/{args.epochs}")

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            training_criterion,
            optimizer,
            device,
        )

        val_loss, val_accuracy = evaluate_validation(
            model,
            val_loader,
            validation_criterion,
            device,
        )

        scheduler.step(val_loss)

        history.append({
            "epoch": epoch,
            "train_loss": float(train_loss),
            "train_accuracy": float(train_accuracy),
            "validation_loss": float(val_loss),
            "validation_accuracy": float(val_accuracy),
        })

        print(f"Training loss: {train_loss:.4f}")
        print(f"Training accuracy: {train_accuracy * 100:.2f}%")

        print(f"Validation loss: {val_loss:.4f}")
        print(f"Validation accuracy: {val_accuracy * 100:.2f}%")

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            epochs_without_improvement = 0

            checkpoint = {
                "model_name": args.model,
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "num_classes": num_classes,
                "image_size": args.image_size,
                "weighted_loss": args.weighted_loss,
                "balanced_sampling": args.balanced_sampling,
                "weight_power": args.weight_power,
                "class_weights": (
                    class_weights.detach().cpu().tolist()
                    if class_weights is not None
                    else None
                ),
                "run_name": run_name,
                "seed": args.seed,
            }

            torch.save(
                checkpoint,
                checkpoint_path,
            )

            print("Best checkpoint saved:", checkpoint_path)

        else:

            epochs_without_improvement += 1

            print(
                "No validation improvement:",
                f"{epochs_without_improvement}/{args.patience}"
            )

            if epochs_without_improvement >= args.patience:

                print("Early stopping activated.")

                break

    if not checkpoint_path.exists():

        raise RuntimeError(
            "Training did not produce a model checkpoint."
        )

    # -----------------------------------------------------
    # LOAD BEST MODEL
    # -----------------------------------------------------

    print("\nLoading best checkpoint...")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # -----------------------------------------------------
    # TEST EVALUATION
    # -----------------------------------------------------

    print("\nEvaluating on test dataset...")

    actual, predicted = predict(
        model,
        test_loader,
        device,
    )

    accuracy = accuracy_score(
        actual,
        predicted,
    )

    precision, recall, f1, _ = precision_recall_fscore_support(
        actual,
        predicted,
        average="weighted",
        zero_division=0,
    )

    report = classification_report(
        actual,
        predicted,
        labels=list(range(num_classes)),
        target_names=class_names,
        zero_division=0,
        output_dict=True,
    )

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=list(range(num_classes)),
    )

    elapsed = time.time() - start_time

    # -----------------------------------------------------
    # SAVE METRICS
    # -----------------------------------------------------

    results = {
        "model": args.model,
        "run_name": run_name,
        "accuracy": float(accuracy),
        "weighted_precision": float(precision),
        "weighted_recall": float(recall),
        "weighted_f1_score": float(f1),
        "test_samples": len(actual),
        "class_names": class_names,
        "confusion_matrix": matrix.tolist(),
        "training_history": history,
        "training_time_seconds": round(elapsed, 2),
        "weighted_loss": args.weighted_loss,
        "balanced_sampling": args.balanced_sampling,
        "weight_power": (
            args.weight_power
            if args.weighted_loss
            else None
        ),
        "class_weights": (
            class_weights.detach().cpu().tolist()
            if class_weights is not None
            else None
        ),
        "classification_report": report,
    }

    with metrics_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
        )

    print("Metrics saved:", metrics_path)

    # -----------------------------------------------------
    # SAVE TRAINING HISTORY
    # -----------------------------------------------------

    if history:

        with history_path.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(history[0].keys()),
            )

            writer.writeheader()
            writer.writerows(history)

    # -----------------------------------------------------
    # SAVE TEST PREDICTIONS
    # -----------------------------------------------------

    with predictions_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "actual_label",
            "predicted_label",
            "actual_class",
            "predicted_class",
            "correct",
        ])

        for true_label, pred_label in zip(actual, predicted):

            writer.writerow([
                true_label,
                pred_label,
                class_names[true_label],
                class_names[pred_label],
                true_label == pred_label,
            ])

    print("Test predictions saved:", predictions_path)

    # -----------------------------------------------------
    # SAVE VISUALIZATIONS
    # -----------------------------------------------------

    save_training_curves(
        history,
        curve_path,
        run_name,
    )

    save_confusion_matrix(
        actual,
        predicted,
        class_names,
        matrix_path,
        run_name,
    )

    # -----------------------------------------------------
    # FINAL REPORT
    # -----------------------------------------------------

    print("\n" + "=" * 60)
    print("FINAL TEST RESULTS")
    print("=" * 60)

    print(
        classification_report(
            actual,
            predicted,
            labels=list(range(num_classes)),
            target_names=class_names,
            zero_division=0,
        )
    )

    print(f"Test accuracy:      {accuracy * 100:.2f}%")
    print(f"Weighted precision: {precision:.4f}")
    print(f"Weighted recall:    {recall:.4f}")
    print(f"Weighted F1-score:  {f1:.4f}")

    if "DRUSEN" in report:

        print(
            "DRUSEN precision:",
            f"{report['DRUSEN']['precision']:.4f}"
        )

        print(
            "DRUSEN recall:",
            f"{report['DRUSEN']['recall']:.4f}"
        )

        print(
            "DRUSEN F1-score:",
            f"{report['DRUSEN']['f1-score']:.4f}"
        )

    print(f"Elapsed time: {elapsed / 60:.2f} minutes")

    print("\nSaved model:", checkpoint_path)
    print("Saved metrics:", metrics_path)

    print("\nTraining and evaluation completed.")


if __name__ == "__main__":
    main()
