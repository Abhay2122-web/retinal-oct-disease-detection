
import os
import pandas as pd
import matplotlib.pyplot as plt

from datasets import load_dataset

CSV_PATH = "outputs/resnet18_balanced_85pct_test_predictions.csv"
OUTPUT_DIR = "outputs/drusen_error_inspection"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading prediction results...")

df = pd.read_csv(CSV_PATH)

# Select DRUSEN predictions
drusen = df[df["actual_class"] == "DRUSEN"]

wrong_cnv = drusen[drusen["predicted_class"] == "CNV"].head(8)
wrong_normal = drusen[drusen["predicted_class"] == "NORMAL"].head(8)
correct = drusen[drusen["correct"] == True].head(4)

selected = pd.concat([
    wrong_cnv,
    wrong_normal,
    correct
])

print("Selected images:", len(selected))

print("\nLoading OCT test dataset...")

dataset = load_dataset("zacharielegault/Kermany2017-OCT")
test_split = dataset["test"]

groups = [
    ("Predicted as CNV", wrong_cnv),
    ("Predicted as NORMAL", wrong_normal),
    ("Correctly predicted DRUSEN", correct)
]

for group_name, group in groups:

    if len(group) == 0:
        continue

    fig, axes = plt.subplots(
        2,
        4,
        figsize=(14, 7)
    )

    axes = axes.flatten()

    for ax in axes:
        ax.axis("off")

    for i, (_, row) in enumerate(group.iterrows()):

        image_index = int(row.name)

        image = test_split[image_index]["image"]

        axes[i].imshow(image, cmap="gray")

        axes[i].set_title(
            f"Actual: {row['actual_class']}\n"
            f"Predicted: {row['predicted_class']}",
            fontsize=9
        )

        axes[i].axis("off")

    fig.suptitle(group_name, fontsize=14)

    plt.tight_layout()

    safe_name = (
        group_name.lower()
        .replace(" ", "_")
    )

    output_path = os.path.join(
        OUTPUT_DIR,
        f"{safe_name}.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", output_path)

print("\nImage inspection completed.")
