
import os
import pandas as pd
import matplotlib.pyplot as plt

from datasets import load_dataset

CSV_PATH = "outputs/resnet18_balanced_aug_v1_test_predictions.csv"
OUTPUT_DIR = "outputs/augmented_drusen_cnv_inspection"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading prediction results...")

df = pd.read_csv(CSV_PATH)

# DRUSEN incorrectly predicted as CNV
wrong = df[
    (df["actual_class"] == "DRUSEN") &
    (df["predicted_class"] == "CNV")
].head(8)

# DRUSEN correctly predicted as DRUSEN
correct = df[
    (df["actual_class"] == "DRUSEN") &
    (df["predicted_class"] == "DRUSEN")
].head(8)

print("Incorrect DRUSEN-to-CNV:", len(wrong))
print("Correct DRUSEN examples:", len(correct))

print("\nLoading OCT test dataset...")

dataset = load_dataset("zacharielegault/Kermany2017-OCT")
test_split = dataset["test"]


def save_images(group, title, filename):

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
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

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()

    output_path = os.path.join(OUTPUT_DIR, filename)

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", output_path)


save_images(
    wrong,
    "DRUSEN incorrectly predicted as CNV",
    "drusen_predicted_as_cnv.png"
)

save_images(
    correct,
    "DRUSEN correctly predicted as DRUSEN",
    "correct_drusen_augmented.png"
)

print("\nInspection completed successfully.")
