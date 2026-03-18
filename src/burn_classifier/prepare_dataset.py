import shutil
import random
from pathlib import Path

import kagglehub

from burn_classifier import DATASET_DIR

CLASSES = ["first_degree", "second_degree", "third_degree"]
VAL_SPLIT = 0.2


def download_dataset() -> Path:
    path = kagglehub.dataset_download("shubhambaid/skin-burn-dataset")
    return Path(path)


def prepare_dataset(source_dir: Path, val_split: float = VAL_SPLIT) -> None:
    images_train = DATASET_DIR / "images" / "train"
    images_val = DATASET_DIR / "images" / "val"
    labels_train = DATASET_DIR / "labels" / "train"
    labels_val = DATASET_DIR / "labels" / "val"

    for d in [images_train, images_val, labels_train, labels_val]:
        d.mkdir(parents=True, exist_ok=True)

    image_files = list(source_dir.glob("*.jpg"))
    random.seed(42)
    random.shuffle(image_files)

    split_idx = int(len(image_files) * (1 - val_split))
    train_images = image_files[:split_idx]
    val_images = image_files[split_idx:]

    for img_path in train_images:
        label_path = img_path.with_suffix(".txt")
        if label_path.exists():
            shutil.copy(img_path, images_train / img_path.name)
            shutil.copy(label_path, labels_train / label_path.name)

    for img_path in val_images:
        label_path = img_path.with_suffix(".txt")
        if label_path.exists():
            shutil.copy(img_path, images_val / img_path.name)
            shutil.copy(label_path, labels_val / label_path.name)

    data_yaml = DATASET_DIR / "data.yaml"
    data_yaml.write_text(f"""path: {DATASET_DIR}
train: images/train
val: images/val

names:
  0: {CLASSES[0]}
  1: {CLASSES[1]}
  2: {CLASSES[2]}
""")

    print(f"Dataset prepared: {len(train_images)} train, {len(val_images)} val")


def main() -> None:
    source = download_dataset()
    prepare_dataset(source)


if __name__ == "__main__":
    main()
