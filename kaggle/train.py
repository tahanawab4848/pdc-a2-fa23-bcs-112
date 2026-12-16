import csv
import json
import os
import random
import shutil
import time
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

STUDENT_ID = "FA23-BCS-112"
ROOT = Path("/kaggle/working")
_food_candidates = [
    Path("/kaggle/input/food-101"),
    Path("/kaggle/input/food-101/food-101"),
    Path("/kaggle/input/food101/food-101"),
    Path("/kaggle/input/datasets/dansbecker/food-101/food-101"),
    Path("/kaggle/input/datasets/dansbecker/food-101/food-101/food-101"),
]
FOOD = next((p for p in _food_candidates if (p / "meta").exists()), _food_candidates[0])
CLASSES = [line.strip() for line in (FOOD / "meta/classes.txt").open() if line.strip()]
CLASS_INDEX = {name: index for index, name in enumerate(CLASSES)}

train_transform = transforms.Compose([
    transforms.Resize(256), transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(),
    transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
eval_transform = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def image_root():
    return FOOD / "images"


class FoodIds(Dataset):
    def __init__(self, ids, transform):
        self.ids, self.transform = ids, transform

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image_id = self.ids[index]
        image = Image.open(image_root() / f"{image_id}.jpg").convert("RGB")
        return self.transform(image), CLASS_INDEX[image_id.split("/", 1)[0]]


def read_ids(path):
    return [line.strip() for line in Path(path).open() if line.strip()]


def ensure_splits():
    train_path, test_path = ROOT / "train.txt", ROOT / "test.txt"
    if train_path.exists() and test_path.exists():
        return train_path, test_path
    train, test = [], []
    for class_index, class_name in enumerate(sorted(CLASSES)):
        ids = [f"{class_name}/{p.stem}" for p in (image_root() / class_name).glob("*.jpg")]
        random.Random(1552152090 * 1000 + class_index).shuffle(ids)
        train_end, test_end = round(len(ids) * 0.70), round(len(ids) * 0.90)
        train.extend(ids[:train_end])
        test.extend(ids[train_end:test_end])
    train_path.write_text("\n".join(train) + "\n")
    test_path.write_text("\n".join(test) + "\n")
    return train_path, test_path


def batch_ids():
    paths = sorted(Path("/kaggle/input").glob("**/batch_*.csv"))
    if not paths:
        return [], "none"
    path = paths[-1]
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [row["image_id"] for row in rows], path.stem


def restore_checkpoint(root):
    """Copy the newest checkpoint dataset files into the kernel output folder."""
    checkpoint = root / "model.pt"
    metrics = root / "metrics.json"
    if not checkpoint.exists():
        candidates = sorted(Path("/kaggle/input").glob("**/model.pt"))
        if candidates:
            shutil.copy2(candidates[-1], checkpoint)
    if not metrics.exists():
        candidates = sorted(Path("/kaggle/input").glob("**/metrics.json"))
        if candidates:
            shutil.copy2(candidates[-1], metrics)
    return checkpoint, metrics


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.inference_mode():
        for images, labels in loader:
            with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
                outputs = model(images.to(device, non_blocking=True))
            correct += (outputs.argmax(1).cpu() == labels).sum().item()
            total += labels.numel()
    return correct / max(total, 1)


def main():
    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_count = torch.cuda.device_count()
    print(f"GPU count: {gpu_count}")
    train_path, test_path = ensure_splits()
    train_ids = read_ids(train_path)
    test_ids = read_ids(test_path)
    new_ids, batch_name = batch_ids()
    checkpoint_path, metrics_path = restore_checkpoint(ROOT)
    old_metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else None
    if old_metrics and new_ids:
        random.seed(1552152090)
        train_ids = new_ids + random.sample(train_ids, min(30000, len(train_ids)))
        epochs = 5
    else:
        batch_name, epochs = "none", 15

    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    if checkpoint_path.exists():
        saved = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(saved.get("model_state", saved))
    model.to(device)
    if gpu_count > 1:
        model = nn.DataParallel(model)

    loader = DataLoader(
        FoodIds(train_ids, train_transform), batch_size=128, shuffle=True,
        num_workers=8, pin_memory=True, persistent_workers=True, prefetch_factor=4,
    )
    test_loader = DataLoader(
        FoodIds(test_ids, eval_transform), batch_size=256, shuffle=False,
        num_workers=8, pin_memory=True, persistent_workers=True, prefetch_factor=4,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4 if old_metrics else 1e-4)
    loss_fn = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    for epoch in range(epochs):
        model.train()
        for images, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
                loss = loss_fn(model(images.to(device, non_blocking=True)), labels.to(device, non_blocking=True))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        print(f"epoch={epoch + 1}/{epochs} accuracy={evaluate(model, test_loader, device):.4f}")

    accuracy = evaluate(model, test_loader, device)
    state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
    torch.save({"model_state": state}, checkpoint_path)
    metrics = {
        "accuracy": accuracy,
        "model_version": os.getenv("MODEL_VERSION", "build-1"),
        "trained_on_batch": batch_name,
        "gpus": old_metrics["gpus"] if old_metrics else gpu_count,
        "train_minutes": old_metrics["train_minutes"] if old_metrics else (time.time() - started) / 60,
        "student_id": STUDENT_ID,
        "classes": CLASSES,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
