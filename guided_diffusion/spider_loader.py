"""
Dataset loader for the SPIDER MRI Spine T2 PNG dataset (Kaggle).

Expected layout after download:
    data/spider/data/images/{patient_id}_{slice_idx}.png
    data/spider/data/masks/{patient_id}_{slice_idx}.png

SPIDER provides anatomical segmentation masks, not pathology labels. For the
classifier and evaluation pipeline we inject synthetic intensity anomalies on
held-out test slices (and on a fraction of training slices for classifier
training).
"""

import os
import random

import numpy as np
import torch

from .dataset_splits import split_patients  # noqa: F401 — re-exported for loader imports
from .grayscale_io import load_grayscale as _load_grayscale

DEFAULT_SPIDER_ROOT = os.path.join("data", "spider", "data")


def discover_spider_samples(root):
    """Return sorted list of (image_path, mask_path, patient_id, slice_name)."""
    image_dir = os.path.join(root, "images")
    mask_dir = os.path.join(root, "masks")
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(
            f"SPIDER images directory not found: {image_dir}. "
            "Run: python scripts/download_spider_dataset.py"
        )
    samples = []
    for fname in sorted(os.listdir(image_dir)):
        if not fname.lower().endswith(".png"):
            continue
        stem = os.path.splitext(fname)[0]
        patient_id = stem.split("_")[0]
        img_path = os.path.join(image_dir, fname)
        mask_path = os.path.join(mask_dir, fname)
        if not os.path.isfile(mask_path):
            continue
        samples.append((img_path, mask_path, patient_id, stem))
    return samples


def inject_synthetic_anomaly(image_2d, rng, max_frac=0.08):
    """
    Add a bright elliptical blob to a (H, W) image in [-1, 1].
    Returns (corrupted_image, binary_mask).
    """
    h, w = image_2d.shape
    mask = np.zeros((h, w), dtype=np.float32)
    cy = rng.randint(int(h * 0.2), int(h * 0.8))
    cx = rng.randint(int(w * 0.2), int(w * 0.8))
    ry = rng.randint(max(4, int(h * 0.02)), max(5, int(h * max_frac)))
    rx = rng.randint(max(4, int(w * 0.02)), max(5, int(w * max_frac)))
    yy, xx = np.ogrid[:h, :w]
    ellipse = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0
    mask[ellipse] = 1.0
    strength = rng.uniform(0.35, 0.75)
    corrupted = image_2d.copy()
    corrupted = np.clip(corrupted + mask * strength, -1.0, 1.0)
    return corrupted, mask


class SpiderDataset(torch.utils.data.Dataset):
    """
    SPIDER T2 spine PNG dataset compatible with the BRATS training loop.

    Patient-level splits (no slice leakage). ``split_patients`` partitions
    *patients* (70/15/15, seeded), then samples are filtered by patient id so no
    subject ever appears in two splits.

    Modes / splits:
      - test_flag=False, mode='diffusion': TRAIN patients, healthy slices
      - test_flag=False, mode='classifier': TRAIN patients, healthy + synthetic
        anomalies (VAL patients are deliberately held out so val stays a clean
        tuning set; see split='val' below).
      - test_flag=True, split='val' : VAL patients, synthetic anomalies  -> tune here
      - test_flag=True, split='test': TEST patients, synthetic anomalies -> touch once

    ``split`` only takes effect when ``test_flag=True``; it selects which held-out
    partition (val or test) to evaluate on, mirroring BratsNpzDataset so the
    leak-free protocol is identical across datasets.
    """

    def __init__(
        self,
        directory=DEFAULT_SPIDER_ROOT,
        test_flag=False,
        mode="diffusion",
        image_size=256,
        seed=42,
        anomaly_prob=0.5,
        split="test",
        include_anomalous=False,
    ):
        super().__init__()
        self.directory = os.path.expanduser(directory)
        self.test_flag = test_flag
        self.mode = mode
        self.image_size = image_size
        self.rng = random.Random(seed)
        self.anomaly_prob = anomaly_prob
        # CFG training: also synthesise anomalous (label=1) slices during the
        # generative training phase, conditioned on the class label.
        self.include_anomalous = include_anomalous
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train'|'val'|'test', got {split!r}")
        self.split = split

        all_samples = discover_spider_samples(self.directory)
        if not all_samples:
            raise RuntimeError(f"No PNG samples found under {self.directory}")

        patient_ids = [s[2] for s in all_samples]
        train_pids, val_pids, test_pids = split_patients(patient_ids, seed=seed)

        if test_flag:
            # Evaluation: pick the requested held-out partition (val for tuning,
            # test for the final once-only report).
            allowed = val_pids if split == "val" else test_pids
        elif mode == "classifier":
            # Train classifier on TRAIN patients only -> val stays a clean,
            # unseen tuning set. (Previously train+val, which contaminated val.)
            allowed = train_pids
        else:
            allowed = train_pids

        self.database = [s for s in all_samples if s[2] in allowed]
        if not self.database:
            raise RuntimeError(
                f"No samples for mode={mode}, test_flag={test_flag} under {self.directory}"
            )

    def __len__(self):
        return len(self.database)

    def __getitem__(self, idx):
        img_path, _mask_path, patient_id, stem = self.database[idx]
        arr = _load_grayscale(img_path, self.image_size)
        image = torch.from_numpy(arr).unsqueeze(0)  # (1, H, W)
        label = torch.zeros(1, self.image_size, self.image_size)
        weak_label = 0

        if self.test_flag:
            arr, anomaly_mask = inject_synthetic_anomaly(arr, self.rng)
            image = torch.from_numpy(arr).unsqueeze(0)
            label[0] = torch.from_numpy(anomaly_mask)
            weak_label = 1
        elif (self.mode == "classifier"
              or (self.include_anomalous and self.mode == "diffusion")) \
                and self.rng.random() < self.anomaly_prob:
            arr, anomaly_mask = inject_synthetic_anomaly(arr, self.rng)
            image = torch.from_numpy(arr).unsqueeze(0)
            label[0] = torch.from_numpy(anomaly_mask)
            weak_label = 1

        out_dict = {"y": weak_label}
        return image, out_dict, weak_label, label, stem
