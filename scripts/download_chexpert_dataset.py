"""
Download and prepare CheXpert for the diffusion-anomaly pipeline.

Matches Wolleb et al. (MICCAI 2022): frontal chest X-rays, binary healthy vs
*pleural effusion* (default --task pleural_effusion). The paper trained a
classifier and diffusion model on healthy + diseased subjects and evaluated
pleural-effusion detection on CheXpert.

Output layout (compatible with guided_diffusion/chexpert_loader.py):

    data/chexpert/data/healthy/<stem>.jpg
    data/chexpert/data/diseased/<stem>.jpg

Usage
-----
# Auto-download CheXpert-v1.0-small from Kaggle (needs KAGGLE_API_TOKEN):
python scripts/download_chexpert_dataset.py

# From an official Stanford download:
python scripts/download_chexpert_dataset.py --chexpert_root /path/to/CheXpert-v1.0-small

# Wolleb-style pleural-effusion task (default), balanced classes:
python scripts/download_chexpert_dataset.py --balance

# Broader diseased = any positive pathology (not the paper task):
python scripts/download_chexpert_dataset.py --task any_pathology
"""

import argparse
import csv
import glob
import os
import random
import re
import shutil
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

DEFAULT_OUTPUT = os.path.join(PROJECT_ROOT, "data", "chexpert", "data")
DEFAULT_RAW = os.path.join(PROJECT_ROOT, "data", "chexpert", "raw")

# Kaggle mirrors of CheXpert-v1.0-small (tried in order).
KAGGLE_CHEXPERT_DATASETS = (
    "willarevalo/chexpert-v10-small",
    "ashery/chexpert",
)

PATHOLOGY_COLS = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema",
    "Enlarged Cardiomediastinum", "Fracture", "Lung Lesion", "Lung Opacity",
    "No Finding", "Pleural Effusion", "Pleural Other", "Pneumonia",
    "Pneumothorax", "Support Devices",
]


def load_kaggle_token():
    token = os.environ.get("KAGGLE_API_TOKEN")
    if token:
        return token
    env_path = os.path.join(PROJECT_ROOT, ".env")
    if os.path.isfile(env_path):
        with open(env_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("KAGGLE_API_TOKEN="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def download_raw(raw_dir):
    token = load_kaggle_token()
    if not token:
        print("Error: set KAGGLE_API_TOKEN in .env or environment.")
        sys.exit(1)
    os.environ["KAGGLE_API_TOKEN"] = token
    os.makedirs(raw_dir, exist_ok=True)
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    last_err = None
    for slug in KAGGLE_CHEXPERT_DATASETS:
        try:
            print(f"Downloading {slug} from Kaggle ...")
            api.dataset_download_files(slug, path=raw_dir, unzip=True)
            print(f"Downloaded {slug} -> {raw_dir}")
            return raw_dir
        except Exception as exc:
            print(f"  failed: {exc}")
            last_err = exc
    raise RuntimeError(
        f"Could not download CheXpert from Kaggle ({last_err}). "
        "Download CheXpert-v1.0-small from Stanford and pass --chexpert_root."
    )


def discover_chexpert_root(search_dir):
    """Find a directory containing train.csv (and images)."""
    search_dir = os.path.abspath(search_dir)
    if os.path.isfile(os.path.join(search_dir, "train.csv")):
        return search_dir
    for path in glob.glob(os.path.join(search_dir, "**", "train.csv"), recursive=True):
        return os.path.dirname(path)
    raise FileNotFoundError(
        f"No train.csv found under {search_dir}. "
        "Expected CheXpert-v1.0-small layout."
    )


def _is_frontal(row):
    return str(row.get("Frontal/Lateral", "")).strip().lower() == "frontal"


def _label_positive(row, task):
    if task == "pleural_effusion":
        val = row.get("Pleural Effusion", "")
        return val in ("1.0", 1, 1.0)
    for col in PATHOLOGY_COLS:
        if col == "No Finding":
            continue
        val = row.get(col, "")
        if val in ("1.0", 1, 1.0):
            return True
    return False


def _label_negative(row, task):
    """Healthy / control class (skip uncertain labels)."""
    if task == "pleural_effusion":
        eff = row.get("Pleural Effusion", "")
        if eff in ("1.0", 1, 1.0, "-1.0", -1, -1.0):
            return False
        if row.get("No Finding") in ("1.0", 1, 1.0):
            return True
        if eff in ("0.0", 0, 0.0):
            return True
        return False
    if row.get("No Finding") in ("1.0", 1, 1.0):
        return True
    for col in PATHOLOGY_COLS:
        if col == "No Finding":
            continue
        val = row.get(col, "")
        if val not in ("", "0.0", 0, 0.0, "-1.0", -1):
            return False
    return True


def _stem_from_path(rel_path):
    base = rel_path.replace("\\", "/").strip("/")
    base = os.path.splitext(base)[0]
    return re.sub(r"[^a-zA-Z0-9_]+", "_", base)


def _find_csvs(chexpert_root):
    chexpert_root = os.path.abspath(chexpert_root)
    found = []
    for base in (chexpert_root, os.path.join(chexpert_root, "CheXpert-v1.0-small")):
        for name in ("train.csv", "valid.csv"):
            path = os.path.join(base, name)
            if os.path.isfile(path):
                found.append(path)
    if not found:
        raise FileNotFoundError(
            f"No train.csv / valid.csv under {chexpert_root}. "
            "Download from https://stanfordmlgroup.github.io/competitions/chexpert/"
        )
    return list(dict.fromkeys(found))


def _normalize_csv_rel(rel):
    """Strip dataset prefix from CheXpert CSV Path column."""
    rel = rel.lstrip("/").replace("\\", "/")
    for prefix in (
        "CheXpert-v1.0-small/",
        "CheXpert-v1.0/",
        "chexpert-v1.0-small/",
        "chexpert/",
    ):
        if rel.lower().startswith(prefix.lower()):
            rel = rel[len(prefix) :]
    return rel


def _resolve_image(chexpert_root, rel):
    rel = _normalize_csv_rel(rel)
    for base in (
        chexpert_root,
        os.path.join(chexpert_root, "CheXpert-v1.0-small"),
        os.path.dirname(chexpert_root),
    ):
        path = os.path.join(base, rel)
        if os.path.isfile(path):
            return path
    return None


def prepare(
    chexpert_root,
    output_dir,
    task="pleural_effusion",
    max_images=0,
    balance=False,
    seed=42,
):
    chexpert_root = os.path.abspath(chexpert_root)
    healthy_dir = os.path.join(output_dir, "healthy")
    diseased_dir = os.path.join(output_dir, "diseased")
    os.makedirs(healthy_dir, exist_ok=True)
    os.makedirs(diseased_dir, exist_ok=True)

    healthy_rows, diseased_rows = [], []
    seen = set()
    for csv_path in _find_csvs(chexpert_root):
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if not _is_frontal(row):
                    continue
                rel = _normalize_csv_rel(row["Path"])
                src = _resolve_image(chexpert_root, rel)
                if src is None:
                    continue
                key = (src, rel)
                if key in seen:
                    continue
                seen.add(key)
                if _label_positive(row, task):
                    diseased_rows.append((src, rel))
                elif _label_negative(row, task):
                    healthy_rows.append((src, rel))

    print(f"Task: {task} (Wolleb MICCAI 2022 uses pleural_effusion)")
    print(f"  candidates: healthy={len(healthy_rows)} diseased={len(diseased_rows)}")

    rng = random.Random(seed)
    rng.shuffle(healthy_rows)
    rng.shuffle(diseased_rows)

    if balance and healthy_rows and diseased_rows:
        n = min(len(healthy_rows), len(diseased_rows))
        healthy_rows = healthy_rows[:n]
        diseased_rows = diseased_rows[:n]

    selected = [(h, "healthy") for h in healthy_rows] + [
        (d, "diseased") for d in diseased_rows
    ]
    if max_images > 0:
        selected = selected[:max_images]

    copied = 0
    for (src, rel), split in selected:
        stem = _stem_from_path(rel)
        dst_dir = healthy_dir if split == "healthy" else diseased_dir
        dst = os.path.join(dst_dir, f"{stem}.jpg")
        if not os.path.isfile(dst):
            shutil.copy2(src, dst)
        copied += 1

    n_healthy = len([f for f in os.listdir(healthy_dir) if not f.startswith(".")])
    n_diseased = len([f for f in os.listdir(diseased_dir) if not f.startswith(".")])
    print(f"Prepared {copied} images -> {output_dir}")
    print(f"  healthy : {n_healthy}")
    print(f"  diseased: {n_diseased}")
    if n_healthy == 0 or n_diseased == 0:
        raise RuntimeError(
            f"Empty class after prep (healthy={n_healthy}, diseased={n_diseased}). "
            f"Check --task and that images exist under {chexpert_root}."
        )
    return copied


def main():
    p = argparse.ArgumentParser(
        description="Download/prepare CheXpert (Wolleb et al. pleural-effusion task)"
    )
    p.add_argument(
        "--chexpert_root",
        default="",
        help="Path to extracted CheXpert-v1.0-small. If omitted, downloads from Kaggle.",
    )
    p.add_argument("--raw_dir", default=DEFAULT_RAW, help="Kaggle download cache")
    p.add_argument("--output", default=DEFAULT_OUTPUT, help="Pipeline output root")
    p.add_argument(
        "--task",
        choices=("pleural_effusion", "any_pathology"),
        default="pleural_effusion",
        help="Label rule: pleural_effusion = Wolleb MICCAI 2022 (default)",
    )
    p.add_argument("--max_images", type=int, default=0, help="Cap copied images (0=all)")
    p.add_argument("--balance", action="store_true", help="Balance healthy vs diseased")
    p.add_argument("--skip_download", action="store_true", help="Only prep existing raw_dir")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.chexpert_root:
        root = discover_chexpert_root(args.chexpert_root)
    else:
        raw = args.raw_dir
        if not args.skip_download and not os.path.isfile(
            os.path.join(raw, "train.csv")
        ) and not glob.glob(os.path.join(raw, "**", "train.csv"), recursive=True):
            download_raw(raw)
        root = discover_chexpert_root(raw)

    prepare(
        root,
        args.output,
        task=args.task,
        max_images=args.max_images,
        balance=args.balance,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
