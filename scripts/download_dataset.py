"""
Download and stage the dataset(s) used to train the waste classifier.

Primary dataset: TrashNet
    Source:  https://huggingface.co/datasets/garythung/trashnet
    Classes: cardboard, glass, metal, paper, plastic, trash
    ~5,054 images (MIT licensed)

HOW THIS SCRIPT WORKS (and why it's written this way):
  - The garythung/trashnet GitHub repo no longer bundles the image archive
    (it exceeded git/git-lfs size limits). The images now live on the
    Hugging Face Hub, auto-converted to Parquet shards under the
    `refs/convert/parquet` ref (this sidesteps a broken legacy loading
    script on the dataset's default revision).
  - We download each parquet shard directly via huggingface_hub's
    hf_hub_download (which shows a real byte-level progress bar - no long
    silent stretches), decode images with pyarrow + Pillow, write them out
    as JPEGs into per-class folders, and then DELETE the shard file before
    moving to the next one.
  - Deleting each shard after processing keeps peak disk usage to roughly
    one shard's size (~1.5 GB) plus the output images, instead of needing
    all ~3.7 GB of shards cached at once - this is what previously caused
    'No space left on device' on small disks (e.g. Codespaces, small VMs).
  - This also avoids `streaming=True` mode's confusing UX: streaming has
    to fetch large chunks of a shard before yielding the first image, so
    a progress bar wrapped only around "images saved" can sit at 0% for
    several minutes with no feedback, looking hung even though it isn't.

Usage:
    python scripts/download_dataset.py
    python scripts/download_dataset.py --dest datasets/raw --force
    python scripts/download_dataset.py --taco   # also clone TACO repo (annotations only;
                                                   images must be downloaded via TACO's own
                                                   download.py per their terms of use)

Requires: pip install huggingface_hub pyarrow pillow tqdm
(these are in requirements.txt)

After downloading, run scripts/preprocess.py to resize, clean and split
the raw images into datasets/processed/{train,val,test}.
"""

import argparse
import io
import os
import shutil
import subprocess
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs import config  # noqa: E402

HF_DATASET_ID = "garythung/trashnet"
HF_PARQUET_REVISION = "refs/convert/parquet"
TACO_REPO_URL = "https://github.com/pedropro/TACO.git"

# Verified against an actual run of this dataset (matches the order printed
# by `ds.features["label"].names` when loaded via the `datasets` library).
KNOWN_TOTAL_IMAGES = 5054


def _check_disk_space(path, min_free_gb=2.0):
    total, used, free = shutil.disk_usage(path)
    free_gb = free / (1024 ** 3)
    if free_gb < min_free_gb:
        print(
            f"  WARNING: only {free_gb:.2f} GB free on the volume containing {path}.\n"
            f"  This download needs ~1.5-2 GB free at peak (one shard at a time). If it fails\n"
            f"  with 'No space left on device', free up space and retry with --force.\n"
        )
    return free_gb


def download_trashnet(dest_dir, force=False):
    """
    Downloads TrashNet from the Hugging Face Hub (parquet shards, one at a
    time, deleted after processing) and writes it out as plain image files
    organized into per-class folders:

        dest_dir/
            cardboard/*.jpg
            glass/*.jpg
            metal/*.jpg
            paper/*.jpg
            plastic/*.jpg
            trash/*.jpg
    """
    os.makedirs(dest_dir, exist_ok=True)
    _check_disk_space(dest_dir)

    already_present = all(
        os.path.isdir(os.path.join(dest_dir, cls)) and os.listdir(os.path.join(dest_dir, cls))
        for cls in config.CLASSES
    )
    if already_present and not force:
        print(f"TrashNet already present at {dest_dir} (use --force to re-download). Skipping.")
        return

    try:
        import pyarrow.parquet as pq
    except ImportError as e:
        raise SystemExit(
            "The 'pyarrow' package is required to download TrashNet.\n"
            "Install it with:\n"
            "    pip install pyarrow huggingface_hub\n"
        ) from e

    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as e:
        raise SystemExit(
            "The 'huggingface_hub' package is required to download TrashNet.\n"
            "Install it with:\n"
            "    pip install huggingface_hub\n"
        ) from e

    from PIL import Image
    from tqdm import tqdm

    class_names = list(config.CLASSES)  # cardboard, glass, metal, paper, plastic, trash

    for cls in class_names:
        cls_dir = os.path.join(dest_dir, cls)
        if force and os.path.isdir(cls_dir):
            shutil.rmtree(cls_dir)
        os.makedirs(cls_dir, exist_ok=True)

    print(f"Listing parquet shards for '{HF_DATASET_ID}' ({HF_PARQUET_REVISION})...")
    api = HfApi()
    all_files = api.list_repo_files(HF_DATASET_ID, repo_type="dataset", revision=HF_PARQUET_REVISION)
    shard_files = sorted(f for f in all_files if f.startswith("default/train/") and f.endswith(".parquet"))
    if not shard_files:
        shard_files = sorted(f for f in all_files if f.endswith(".parquet") and "train" in f)
    if not shard_files:
        raise RuntimeError(
            f"No parquet shards found under {HF_PARQUET_REVISION} for {HF_DATASET_ID}. "
            f"The dataset layout may have changed - check "
            f"https://huggingface.co/datasets/{HF_DATASET_ID} manually."
        )
    print(f"Found {len(shard_files)} shard(s):")
    for s in shard_files:
        print(f"  - {s}")

    tmp_dir = os.path.join(dest_dir, "_tmp_parquet_shards")
    os.makedirs(tmp_dir, exist_ok=True)

    counts = {cls: 0 for cls in class_names}
    skipped = 0

    try:
        with tqdm(total=KNOWN_TOTAL_IMAGES, desc="Saving images") as pbar:
            for shard in shard_files:
                print(f"\nDownloading shard: {shard}")
                local_path = hf_hub_download(
                    HF_DATASET_ID, filename=shard, repo_type="dataset",
                    revision=HF_PARQUET_REVISION, local_dir=tmp_dir,
                )

                pf = pq.ParquetFile(local_path)
                for batch in pf.iter_batches(batch_size=200, columns=["image", "label"]):
                    for row in batch.to_pylist():
                        img_field = row.get("image")
                        label_idx = row.get("label")

                        if label_idx is None or not isinstance(img_field, dict):
                            skipped += 1
                            continue

                        img_bytes = img_field.get("bytes")
                        if img_bytes is None:
                            skipped += 1
                            continue

                        cls = class_names[label_idx]
                        try:
                            image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                        except Exception:  # noqa: BLE001
                            skipped += 1
                            continue

                        out_path = os.path.join(dest_dir, cls, f"{cls}_{counts[cls]:05d}.jpg")
                        image.save(out_path, quality=90)
                        counts[cls] += 1
                        pbar.update(1)

                # Free disk before the next (potentially ~1.5 GB) shard downloads.
                try:
                    os.remove(local_path)
                except OSError:
                    pass
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print()
    for cls, n in counts.items():
        print(f"  {cls:<10s}: {n} images")
    if skipped:
        print(f"  (skipped {skipped} rows with missing/unreadable image data)")

    print(f"\nTrashNet staged at: {dest_dir}")


def clone_taco(dest_dir):
    """
    Clones the TACO annotations repo. NOTE: TACO images are hosted on
    Flickr and must be downloaded via TACO's own `download.py` script
    (per their dataset license/terms) - this function only fetches the
    repo + annotation JSON, it does not scrape images itself.
    """
    taco_path = os.path.join(dest_dir, "TACO")
    if os.path.isdir(taco_path):
        print(f"TACO repo already cloned at {taco_path}, skipping clone.")
    else:
        print(f"Cloning TACO repo into {taco_path} ...")
        subprocess.run(["git", "clone", "--depth", "1", TACO_REPO_URL, taco_path], check=True)

    print(
        "\nTo fetch TACO images, run (inside the cloned repo):\n"
        f"    cd {taco_path}\n"
        "    python download.py\n"
        "This downloads images from their original Flickr URLs as required "
        "by the TACO dataset's terms of use.\n"
    )


def main():
    parser = argparse.ArgumentParser(description="Download waste classification dataset(s).")
    parser.add_argument(
        "--dest", default=config.RAW_DATA_DIR,
        help=f"Destination directory for raw images (default: {config.RAW_DATA_DIR})"
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if data exists.")
    parser.add_argument(
        "--taco", action="store_true",
        help="Also clone the TACO repository (images require a separate download step)."
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Waste Classification Dataset Downloader")
    print("=" * 60)

    download_trashnet(args.dest, force=args.force)

    if args.taco:
        clone_taco(os.path.dirname(args.dest))

    print("\nDone. Next step:")
    print("    python scripts/preprocess.py")


if __name__ == "__main__":
    main()
