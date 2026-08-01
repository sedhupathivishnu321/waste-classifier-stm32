"""
Preprocess the raw dataset downloaded by download_dataset.py:

  1. Verify images (drop corrupted / unreadable files)
  2. Remove exact duplicates (by file hash)
  3. Resize + convert to RGB
  4. Split into train / val / test folders (stratified per class)
  5. Print class distribution report

Usage:
    python scripts/preprocess.py
    python scripts/preprocess.py --src datasets/raw --dst datasets/processed
"""

import argparse
import hashlib
import os
import random
import shutil
import sys

from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs import config  # noqa: E402


def _file_hash(path, block_size=65536):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(block_size), b""):
            h.update(block)
    return h.hexdigest()


def _collect_class_images(src_dir, cls):
    cls_dir = os.path.join(src_dir, cls)
    if not os.path.isdir(cls_dir):
        return []
    valid_ext = (".jpg", ".jpeg", ".png", ".bmp")
    return [
        os.path.join(cls_dir, f) for f in os.listdir(cls_dir)
        if f.lower().endswith(valid_ext)
    ]


def clean_and_dedupe(paths):
    """Return list of (path) that are valid, readable, non-duplicate images."""
    seen_hashes = set()
    kept = []
    for p in tqdm(paths, desc="Verifying/deduping", leave=False):
        try:
            with Image.open(p) as img:
                img.verify()
        except (UnidentifiedImageError, OSError):
            continue
        h = _file_hash(p)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        kept.append(p)
    return kept


def resize_and_save(src_path, dst_path, size):
    with Image.open(src_path) as img:
        img = img.convert("RGB")
        img = img.resize(size, Image.BILINEAR)
        img.save(dst_path, quality=95)


def split_list(items, train_ratio, val_ratio, seed):
    rnd = random.Random(seed)
    items = items[:]
    rnd.shuffle(items)
    n = len(items)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    return items[:n_train], items[n_train:n_train + n_val], items[n_train + n_val:]


def main():
    parser = argparse.ArgumentParser(description="Preprocess and split the waste dataset.")
    parser.add_argument("--src", default=config.RAW_DATA_DIR)
    parser.add_argument("--dst", default=config.PROCESSED_DATA_DIR)
    parser.add_argument("--size", type=int, nargs=2, default=list(config.IMAGE_SIZE),
                         metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--train-ratio", type=float, default=config.TRAIN_SPLIT)
    parser.add_argument("--val-ratio", type=float, default=config.VAL_SPLIT)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    args = parser.parse_args()

    size_wh = (args.size[1], args.size[0])  # PIL expects (width, height)

    print("=" * 60)
    print("Preprocessing dataset")
    print(f"  Source:      {args.src}")
    print(f"  Destination: {args.dst}")
    print(f"  Image size:  {args.size[0]}x{args.size[1]}")
    print("=" * 60)

    if os.path.isdir(args.dst):
        shutil.rmtree(args.dst)

    report = {}

    for cls in config.CLASSES:
        raw_paths = _collect_class_images(args.src, cls)
        if not raw_paths:
            print(f"  WARNING: no images found for class '{cls}' in {args.src}")
            continue

        clean_paths = clean_and_dedupe(raw_paths)
        train_p, val_p, test_p = split_list(
            clean_paths, args.train_ratio, args.val_ratio, args.seed
        )

        for split_name, split_paths in (("train", train_p), ("val", val_p), ("test", test_p)):
            out_dir = os.path.join(args.dst, split_name, cls)
            os.makedirs(out_dir, exist_ok=True)
            for i, p in enumerate(tqdm(split_paths, desc=f"{cls}/{split_name}", leave=False)):
                ext = os.path.splitext(p)[1].lower() or ".jpg"
                out_path = os.path.join(out_dir, f"{cls}_{i:05d}{ext}")
                try:
                    resize_and_save(p, out_path, size_wh)
                except Exception as e:  # noqa: BLE001
                    print(f"    Skipping {p}: {e}")

        report[cls] = {
            "raw": len(raw_paths),
            "clean": len(clean_paths),
            "train": len(train_p),
            "val": len(val_p),
            "test": len(test_p),
        }

    print("\nClass distribution report")
    print(f"{'Class':<12}{'Raw':>8}{'Clean':>8}{'Train':>8}{'Val':>8}{'Test':>8}")
    for cls, r in report.items():
        print(f"{cls:<12}{r['raw']:>8}{r['clean']:>8}{r['train']:>8}{r['val']:>8}{r['test']:>8}")

    print(f"\nDone. Processed dataset written to: {args.dst}")
    print("Next step:")
    print("    python scripts/train.py")


if __name__ == "__main__":
    main()
