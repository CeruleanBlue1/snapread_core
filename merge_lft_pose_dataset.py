################################################################################
################################################################################
# Snapread: Quantification of Lateral Flow Tests 2025 - 2026
# Maintainers:
# nataliec
#
# Description:
# Script for merging several datasets into one. It makes sure that every file
# has a unique name and is paired with a label (.txt) file.
# The order of the files are decided randomly.
#
# Tags:
#
################################################################################
################################################################################

import os
import shutil
import random
from pathlib import Path

################################################################################
# Settings
################################################################################

task_paths = [
    # r"*\annotated_lfts_task0",
    # r"*\annotated_lfts_task1",
    # r"*\annotated_lfts_task2",
]

output_root = r"\full_annotated_lfts"

train_split = 0.8
random.seed(42)

################################################################################


images_all = []
labels_all = []

merged_images = []
merged_labels = []

# Create output folders
images_train = Path(output_root) / "images" / "train"
images_val = Path(output_root) / "images" / "val"
labels_train = Path(output_root) / "labels" / "train"
labels_val = Path(output_root) / "labels" / "val"

for p in [images_train, images_val, labels_train, labels_val]:
    os.makedirs(p, exist_ok=True)


counter = 0

for task_id, task_path in enumerate(task_paths):

    image_dir = Path(task_path) / "images" / "train"
    label_dir = Path(task_path) / "labels" / "train"

    for image_path in image_dir.glob("*"):

        stem = image_path.stem
        label_path = label_dir / f"{stem}.txt"

        if not label_path.exists():
            print(f"Warning: label missing for {image_path}")
            continue

        # New unique name
        new_name = f"lft_{counter:05d}"
        counter += 1

        merged_images.append((image_path, new_name + image_path.suffix))
        merged_labels.append((label_path, new_name + ".txt"))


# Shuffle before split
combined = list(zip(merged_images, merged_labels))
random.shuffle(combined)

split_index = int(len(combined) * train_split)

train_set = combined[:split_index]
val_set = combined[split_index:]


def copy_dataset(dataset, img_out, lbl_out):
    for (img_src, img_name), (lbl_src, lbl_name) in dataset:

        shutil.copy(img_src, img_out / img_name)
        shutil.copy(lbl_src, lbl_out / lbl_name)


copy_dataset(train_set, images_train, labels_train)
copy_dataset(val_set, images_val, labels_val)

print("Dataset merged successfully.")
print(f"Total images: {len(combined)}")
print(f"Train: {len(train_set)}")
print(f"Val: {len(val_set)}")


# Create dataset YAML

yaml_text = f"""
path: {output_root}
train: images/train
val: images/val

kpt_shape: [4,3]

names:
  0: window
"""

yaml_path = Path(output_root) / "lft_pose.yaml"

with open(yaml_path, "w") as f:
    f.write(yaml_text)

print("Dataset YAML written to:", yaml_path)