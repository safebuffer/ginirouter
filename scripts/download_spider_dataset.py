"""
Download the SPIDER MRI Spine T2 PNG dataset from Kaggle.

Requires KAGGLE_API_TOKEN in .env or environment (see kaggle.com/settings).

Usage:
    python scripts/download_spider_dataset.py
    python scripts/download_spider_dataset.py --output data/spider
"""

import argparse
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)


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


def main():
    parser = argparse.ArgumentParser(description="Download SPIDER MRI Spine T2 PNG from Kaggle")
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(PROJECT_ROOT, "data", "spider"),
        help="Directory to extract the dataset into",
    )
    args = parser.parse_args()

    token = load_kaggle_token()
    if not token:
        print("Error: set KAGGLE_API_TOKEN in .env or environment.")
        sys.exit(1)
    os.environ["KAGGLE_API_TOKEN"] = token

    os.makedirs(args.output, exist_ok=True)

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    print("Downloading anoukstein/spider-mri-spine-t2-png ...")
    api.dataset_download_files(
        "anoukstein/spider-mri-spine-t2-png",
        path=args.output,
        unzip=True,
    )

    data_root = os.path.join(args.output, "data")
    n_images = len(os.listdir(os.path.join(data_root, "images"))) if os.path.isdir(
        os.path.join(data_root, "images")
    ) else 0
    print(f"Done. {n_images} images at {data_root}")


if __name__ == "__main__":
    main()
