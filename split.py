"""Create the deterministic per-student Food-101 train/test split.

Usage: python split.py config/FA23-BCS-112.json /path/to/food-101 [out_dir]
"""
import json
import random
import sys
from pathlib import Path


def split(seed, food_dir, tr=0.70, te=0.20):
    meta = Path(food_dir) / "meta"
    classes = [line.strip() for line in open(meta / "classes.txt") if line.strip()]
    per = {name: [] for name in classes}
    for name in ("train.txt", "test.txt"):
        for line in open(meta / name):
            if line.strip():
                per[line.strip().split("/")[0]].append(line.strip())
    train, test, reserved = [], [], []
    for class_index, class_name in enumerate(sorted(classes)):
        ids = sorted(per[class_name])
        random.Random(seed * 1000 + class_index).shuffle(ids)
        train_end = round(len(ids) * tr)
        test_end = round(len(ids) * (tr + te))
        train += ids[:train_end]
        test += ids[train_end:test_end]
        reserved += ids[test_end:]
    return train, test, reserved


if __name__ == "__main__":
    cfg = json.load(open(sys.argv[1]))
    output = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(".")
    train, test, _ = split(cfg["seed"], sys.argv[2], cfg["train_frac"], cfg["test_frac"])
    (output / "train.txt").write_text("\n".join(train) + "\n")
    (output / "test.txt").write_text("\n".join(test) + "\n")
    print(f"train={len(train)} test={len(test)}")
