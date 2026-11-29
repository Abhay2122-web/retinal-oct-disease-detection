"""
Export original and preprocessing manifests from the real OCT2017 Hugging Face dataset.

Run from the project root:
    python scripts/export_dataset_csvs.py

Creates:
    data/processed/original_dataset_manifest.csv
    data/processed/preprocessed_dataset_manifest.csv
    data/processed/dataset_summary.csv

This exports metadata only. OCT pixels remain in the image dataset and preprocessing
is performed on-the-fly by data_utils.py; no fabricated image rows or metrics are used.
"""
from pathlib import Path
import csv
import numpy as np
from datasets import load_dataset
from sklearn.model_selection import train_test_split

DATASET_ID = "zacharielegault/Kermany2017-OCT"
IMAGE_SIZE = 224
VALIDATION_FRACTION = 0.15
SEED = 42
OUT = Path("data/processed")


def save_csv(path, headers, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def main():
    print(f"Loading dataset: {DATASET_ID}")
    ds = load_dataset(DATASET_ID)

    if "train" not in ds or "test" not in ds:
        raise ValueError(f"Expected train and test splits; received: {list(ds.keys())}")

    train_ds, test_ds = ds["train"], ds["test"]
    class_names = [str(x).upper() for x in train_ds.features["label"].names]
    labels = np.asarray(train_ds["label"], dtype=np.int64)
    indices = np.arange(len(labels))

    train_indices, val_indices = train_test_split(
        indices,
        test_size=VALIDATION_FRACTION,
        stratify=labels,
        random_state=SEED,
    )

    original_rows = []
    prepared_rows = []
    summary = {}

    def add_records(source_name, source_ds, source_indices, assigned_split):
        counts = {name: 0 for name in class_names}
        for index in source_indices:
            index = int(index)
            label_id = int(source_ds[index]["label"])
            label_name = class_names[label_id]
            counts[label_name] += 1
            record_id = f"{source_name}_{index:07d}"

            original_rows.append([
                record_id, source_name, index, label_id, label_name
            ])
            prepared_rows.append([
                record_id,
                source_name,
                assigned_split,
                index,
                label_id,
                label_name,
                IMAGE_SIZE,
                IMAGE_SIZE,
                3,
                "ToTensor + ImageNet mean/std normalization",
                (
                    "RandomHorizontalFlip(p=0.5) + RandomRotation(degrees=7)"
                    if assigned_split == "train" else "None"
                ),
            ])

        for name, count in counts.items():
            summary[(assigned_split, name)] = count

    add_records("train", train_ds, train_indices, "train")
    add_records("train", train_ds, val_indices, "validation")
    add_records("test", test_ds, range(len(test_ds)), "test")

    save_csv(
        OUT / "original_dataset_manifest.csv",
        ["record_id", "source_split", "source_index", "original_label_id", "original_label_name"],
        original_rows,
    )
    save_csv(
        OUT / "preprocessed_dataset_manifest.csv",
        [
            "record_id", "source_split", "assigned_split", "source_index",
            "label_id", "label_name", "target_width", "target_height",
            "channels", "normalization", "training_augmentation",
        ],
        prepared_rows,
    )
    summary_rows = [
        [split, class_name, count]
        for (split, class_name), count in sorted(summary.items())
    ]
    save_csv(
        OUT / "dataset_summary.csv",
        ["split", "class_name", "image_count"],
        summary_rows,
    )

    print("\nCSV export completed:")
    print(f"- {OUT / 'original_dataset_manifest.csv'}")
    print(f"- {OUT / 'preprocessed_dataset_manifest.csv'}")
    print(f"- {OUT / 'dataset_summary.csv'}")
    print("\nNote: these are metadata manifests. Images are transformed at runtime.")
    print("Training-only augmentation is documented, not applied to validation/test.")


if __name__ == "__main__":
    main()
