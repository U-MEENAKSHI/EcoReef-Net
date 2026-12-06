
import json
import time
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_fpn,
    FasterRCNN_MobileNet_V3_Large_FPN_Weights
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_ROOT = BASE_DIR / "dataset"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
CHECKPOINT_PATH = CHECKPOINT_DIR / "coral_model.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_CLASSES = 4
NUM_EPOCHS = 10
BATCH_SIZE = 2
LEARNING_RATE = 0.005
NUM_WORKERS = 0

CLASS_MAP = {
    "Healthy Coral": 1,
    "Bleached disease": 2,
    "Dead Coral": 3
}

random.seed(42)
torch.manual_seed(42)
np.random.seed(42)


# ============================================================
# DATASET DISCOVERY
# ============================================================

def find_annotation_files():
    annotation_files = list(
        DATASET_ROOT.rglob("_annotations.coco.json")
    )

    splits = {}

    for file in annotation_files:
        parts = [part.lower() for part in file.parts]

        if "train" in parts:
            splits["train"] = file
        elif "valid" in parts or "validation" in parts:
            splits["valid"] = file
        elif "test" in parts:
            splits["test"] = file

    for split in ["train", "valid", "test"]:
        if split not in splits:
            raise FileNotFoundError(
                f"{split} annotations not found inside {DATASET_ROOT}"
            )

    return splits


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def apply_clahe(image):
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)

    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=3.0,
        tileGridSize=(8, 8)
    )

    l_channel = clahe.apply(l_channel)

    enhanced = cv2.merge(
        (l_channel, a_channel, b_channel)
    )

    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)


# ============================================================
# COCO DATASET
# ============================================================

class CoralDataset(Dataset):

    def __init__(self, annotation_file, augment=False):

        self.annotation_file = Path(annotation_file)
        self.image_dir = self.annotation_file.parent
        self.augment = augment

        with open(self.annotation_file, "r", encoding="utf-8") as f:
            self.data = json.load(f)

        self.images = self.data["images"]

        self.image_annotations = {}

        for annotation in self.data["annotations"]:
            image_id = annotation["image_id"]

            self.image_annotations.setdefault(
                image_id, []
            ).append(annotation)

        self.category_map = {}

        for category in self.data["categories"]:
            category_name = category["name"]

            if category_name in CLASS_MAP:
                self.category_map[category["id"]] = (
                    CLASS_MAP[category_name]
                )

        for required_class in CLASS_MAP:
            if required_class not in [
                c["name"] for c in self.data["categories"]
            ]:
                raise ValueError(
                    f"Required class missing: {required_class}"
                )

        print(
            f"{self.annotation_file.parent.name}: "
            f"{len(self.images)} images loaded"
        )

    def __len__(self):
        return len(self.images)

    def get_image_path(self, file_name):

        file_name = Path(file_name)

        candidates = [
            self.image_dir / file_name,
            DATASET_ROOT / file_name,
            self.image_dir / file_name.name
        ]

        for path in candidates:
            if path.exists():
                return path

        raise FileNotFoundError(
            f"Image not found: {file_name}"
        )

    def __getitem__(self, index):

        image_info = self.images[index]

        image_path = self.get_image_path(
            image_info["file_name"]
        )

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")

        image = cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB
        )

        # Match app.py preprocessing
        height, width = image.shape[:2]

        scale = min(1.0, 1280 / max(height, width))

        if scale < 1.0:
            image = cv2.resize(
                image,
                (int(width * scale), int(height * scale)),
                interpolation=cv2.INTER_AREA
            )

        image = apply_clahe(image)

        new_height, new_width = image.shape[:2]

        boxes = []
        labels = []

        annotations = self.image_annotations.get(
            image_info["id"], []
        )

        for annotation in annotations:

            category_id = annotation["category_id"]

            # Ignore reef, Band disease and White Pox Disease
            if category_id not in self.category_map:
                continue

            x, y, box_width, box_height = annotation["bbox"]

            x1 = max(0, x * scale)
            y1 = max(0, y * scale)
            x2 = min(new_width, (x + box_width) * scale)
            y2 = min(new_height, (y + box_height) * scale)

            if x2 <= x1 or y2 <= y1:
                continue

            boxes.append([x1, y1, x2, y2])
            labels.append(self.category_map[category_id])

        # Horizontal flip augmentation for training
        if self.augment and random.random() < 0.5:

            image = cv2.flip(image, 1)

            for box in boxes:
                old_x1 = box[0]
                old_x2 = box[2]

                box[0] = new_width - old_x2
                box[2] = new_width - old_x1

        image = torch.from_numpy(
            image.copy()
        ).permute(2, 0, 1).float() / 255.0

        if boxes:
            boxes = torch.tensor(
                boxes, dtype=torch.float32
            )
            labels = torch.tensor(
                labels, dtype=torch.int64
            )
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([index]),
            "area": (
                (boxes[:, 2] - boxes[:, 0]) *
                (boxes[:, 3] - boxes[:, 1])
            ),
            "iscrowd": torch.zeros(
                (len(labels),), dtype=torch.int64
            )
        }

        return image, target


# ============================================================
# MODEL
# ============================================================

def get_model():

    model = fasterrcnn_mobilenet_v3_large_fpn(
        weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    )

    in_features = (
        model.roi_heads.box_predictor.cls_score.in_features
    )

    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features,
        NUM_CLASSES
    )

    return model.to(DEVICE)


# ============================================================
# DATALOADER
# ============================================================

def collate_fn(batch):
    return tuple(zip(*batch))


def calculate_loss(model, loader):

    model.train()

    total_loss = 0.0

    with torch.no_grad():

        for images, targets in loader:

            images = [
                image.to(DEVICE) for image in images
            ]

            targets = [
                {
                    key: value.to(DEVICE)
                    for key, value in target.items()
                }
                for target in targets
            ]

            loss_dict = model(images, targets)

            total_loss += sum(
                loss.item() for loss in loss_dict.values()
            )

    return total_loss / max(len(loader), 1)


# ============================================================
# TRAINING
# ============================================================

def train_model():

    CHECKPOINT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    split_files = find_annotation_files()

    train_dataset = CoralDataset(
        split_files["train"], augment=True
    )

    valid_dataset = CoralDataset(
        split_files["valid"], augment=False
    )

    test_dataset = CoralDataset(
        split_files["test"], augment=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn
    )

    model = get_model()

    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=LEARNING_RATE,
        momentum=0.9,
        weight_decay=0.0005
    )

    print("\nDevice:", DEVICE)
    print("Training images:", len(train_dataset))
    print("Validation images:", len(valid_dataset))
    print("Test images:", len(test_dataset))

    best_valid_loss = float("inf")

    for epoch in range(NUM_EPOCHS):

        model.train()

        start_time = time.time()
        total_train_loss = 0.0

        for images, targets in train_loader:

            images = [
                image.to(DEVICE) for image in images
            ]

            targets = [
                {
                    key: value.to(DEVICE)
                    for key, value in target.items()
                }
                for target in targets
            ]

            loss_dict = model(images, targets)

            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            total_train_loss += losses.item()

        train_loss = (
            total_train_loss / max(len(train_loader), 1)
        )

        valid_loss = calculate_loss(
            model, valid_loader
        )

        elapsed = time.time() - start_time

        print(
            f"\nEpoch {epoch + 1}/{NUM_EPOCHS}"
            f"\nTrain Loss: {train_loss:.4f}"
            f"\nValidation Loss: {valid_loss:.4f}"
            f"\nTime: {elapsed:.1f}s"
        )

        if valid_loss < best_valid_loss:

            best_valid_loss = valid_loss

            torch.save(
                model.state_dict(),
                CHECKPOINT_PATH
            )

            print("Best model checkpoint saved.")

    # Load best validation checkpoint for test evaluation
    if not CHECKPOINT_PATH.exists():
        raise RuntimeError("Training checkpoint was not created.")

    model.load_state_dict(
        torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    )

    test_loss = calculate_loss(
        model, test_loader
    )

    print("\nTraining completed.")
    print("Best validation loss:", best_valid_loss)
    print("Test loss:", test_loss)
    print("Checkpoint:", CHECKPOINT_PATH)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("EcoReef-Net Training")
    print("====================")

    train_model()
