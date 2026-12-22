"""
BraTS2020 per-slice loader for the diffusion-anomaly pipeline.

Reads the .npz slices produced by scripts/download_brats_dataset.py and exposes
the same interface as SpiderDataset so train_pipeline.py can
train on it via --dataset brats. Unlike the CT/MRI-spine loaders, BraTS has
REAL tumour masks, so no synthetic anomalies are injected.

Each npz holds:
  img : float16 (4, H, W)  channels [t1, t1ce, t2, flair] in [0, 1]
  seg : uint8   (H, W)     binary tumour mask

__getitem__ returns (image, {"y": weak_label}, weak_label, label, stem) with
image in [-1, 1] shaped (4, image_size, image_size) and label (1, image_size, image_size).
"""

import glob
import os
import random

import numpy as np
import torch

from .dataset_splits import split_patients

DEFAULT_BRATS_ROOT = os.path.join("data", "brats", "data")


def _fit(arr, size):
    """Center pad/crop the last two dims of arr to (size, size)."""
    h, w = arr.shape[-2], arr.shape[-1]
    # crop if larger
    if h > size:
        top = (h - size) // 2
        arr = arr[..., top:top + size, :]
        h = size
    if w > size:
        left = (w - size) // 2
        arr = arr[..., :, left:left + size]
        w = size
    # pad if smaller
    if h < size or w < size:
        pad_h, pad_w = size - h, size - w
        pad = [(0, 0)] * (arr.ndim - 2) + [
            (pad_h // 2, pad_h - pad_h // 2),
            (pad_w // 2, pad_w - pad_w // 2),
        ]
        arr = np.pad(arr, pad, mode="constant")
    return arr


def _patient_of(stem):
    # "BraTS20_Training_001_057" -> "BraTS20_Training_001"
    return stem.rsplit("_", 1)[0]


def discover_brats_slices(root):
    files = sorted(glob.glob(os.path.join(root, "*.npz")))
    if not files:
        raise FileNotFoundError(
            f"No BraTS slices found under {root}. "
            "Run: python scripts/download_brats_dataset.py"
        )
    return files


class BratsNpzDataset(torch.utils.data.Dataset):
    """
    Patient-level splits (no slice leakage). ``split_patients`` partitions
    *patients*, then slices are filtered by patient id, so no subject ever
    appears in two splits.

    Modes / splits:
      - test_flag=False, mode='diffusion': TRAIN patients, HEALTHY slices only
      - test_flag=False, mode='classifier': TRAIN patients, healthy + tumour
        (NOTE: val patients are deliberately held out of classifier training so
        the val split is a clean tuning set; see ``split='val'`` below.)
      - test_flag=True, split='val' : VAL patients, TUMOUR slices  -> tune here
      - test_flag=True, split='test': TEST patients, TUMOUR slices -> touch once

    ``split`` only takes effect when ``test_flag=True``; it selects which held-out
    partition (val or test) to evaluate on. This is the mechanism that lets us
    choose hyper-parameters on val and report the final number on test exactly
    once, avoiding test-set tuning (a standard medical-ML reviewer red flag).
    """

    def __init__(self, directory=DEFAULT_BRATS_ROOT, test_flag=False,
                 mode="diffusion", image_size=256, seed=42, anomaly_prob=0.5,
                 split="test", include_anomalous=False):
        super().__init__()
        self.directory = os.path.expanduser(directory)
        self.test_flag = test_flag
        self.mode = mode
        self.image_size = image_size
        # Classifier-free-guidance training needs the generative model to see
        # *both* healthy and diseased anatomy (conditioned on the class label),
        # so callers can opt in to keep tumour slices during diffusion training.
        self.include_anomalous = include_anomalous
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train'|'val'|'test', got {split!r}")
        self.split = split

        files = discover_brats_slices(self.directory)
        tumour_index = self._load_index(self.directory)
        pids = [_patient_of(os.path.splitext(os.path.basename(f))[0]) for f in files]
        train_p, val_p, test_p = split_patients(pids, seed=seed)

        if test_flag:
            # Evaluation: pick the requested held-out partition (val for tuning,
            # test for the final once-only report).
            allowed = val_p if split == "val" else test_p
        elif mode == "classifier":
            # Train classifier on TRAIN patients only -> val stays a clean,
            # unseen tuning set. (Previously train+val, which contaminated val.)
            allowed = train_p
        else:
            allowed = train_p

        self.database = []
        for f in files:
            stem = os.path.splitext(os.path.basename(f))[0]
            if _patient_of(stem) not in allowed:
                continue
            if tumour_index is not None:
                has_tumour = bool(tumour_index.get(stem, 0))
            else:
                has_tumour = bool(np.load(f)["seg"].any())
            if (mode == "diffusion" and not test_flag and has_tumour
                    and not self.include_anomalous):
                continue          # default: diffusion trains on healthy anatomy only
            if test_flag and not has_tumour:
                continue          # need a GT mask to score localisation
            self.database.append((f, stem, has_tumour))

        if not self.database:
            raise RuntimeError(
                f"No BraTS samples for mode={mode}, test_flag={test_flag} under {self.directory}"
            )

    @staticmethod
    def _load_index(directory):
        path = os.path.join(directory, "index.csv")
        if not os.path.isfile(path):
            return None
        index = {}
        with open(path, encoding="utf-8") as f:
            next(f, None)  # header
            for line in f:
                line = line.strip()
                if not line:
                    continue
                stem, ht = line.split(",")
                index[stem] = int(ht)
        return index

    def __len__(self):
        return len(self.database)

    def __getitem__(self, idx):
        path, stem, has_tumour = self.database[idx]
        npz = np.load(path)
        img = _fit(npz["img"].astype(np.float32), self.image_size)   # (4, H, W) in [0,1]
        img = img * 2.0 - 1.0                                        # -> [-1, 1]
        seg = _fit(npz["seg"].astype(np.float32), self.image_size)   # (H, W)

        image = torch.from_numpy(img)
        label = torch.from_numpy(seg).unsqueeze(0)                   # (1, H, W)
        weak_label = 1 if has_tumour else 0
        return image, {"y": weak_label}, weak_label, label, stem
