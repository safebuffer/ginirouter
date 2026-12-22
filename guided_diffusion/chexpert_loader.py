"""
CheXpert chest X-ray loader for the diffusion-anomaly pipeline.

Expected layout (produced by scripts/download_chexpert_dataset.py):

    data/chexpert/data/
        healthy/<patient_id>_<view>.jpg
        diseased/<patient_id>_<view>.jpg

CheXpert provides image-level pathology labels only (no pixel masks). The
generative model trains on healthy frontal PA views; the classifier sees both
classes. Evaluation injects synthetic intensity anomalies on held-out healthy
slices (same protocol as SPIDER) so localization metrics remain comparable
across datasets. Image-level detection on real pathology is reported separately
via weak labels at eval time when ``eval_real_pathology=True``.
"""

import os
import random
import re

import numpy as np
import torch

from .dataset_splits import split_patients
from .grayscale_io import load_grayscale as _load_grayscale
from .spider_loader import inject_synthetic_anomaly

DEFAULT_CHEXPERT_ROOT = os.path.join("data", "chexpert", "data")
_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def _patient_of(stem):
    m = re.search(r"(patient\d+)", stem, re.IGNORECASE)
    if m:
        return m.group(1).lower()
    return stem.split("_")[0]


def _class_from_path(path):
    """Infer healthy (0) vs diseased (1) from directory or filename."""
    parts = path.replace("\\", "/").lower().split("/")
    for token in ("diseased", "pathology", "positive", "abnormal"):
        if any(token in p for p in parts):
            return 1
    for token in ("healthy", "normal", "negative"):
        if any(token in p for p in parts):
            return 0
    return None


def discover_chexpert_samples(root):
    """
    Return sorted list of (image_path, patient_id, stem, is_diseased).
    """
    root = os.path.expanduser(root)
    if not os.path.isdir(root):
        raise FileNotFoundError(
            f"CheXpert data directory not found: {root}. "
            "Run: python scripts/download_chexpert_dataset.py"
        )
    samples = []
    for dirpath, _dirs, files in os.walk(root):
        for fname in sorted(files):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in _IMAGE_EXTS:
                continue
            path = os.path.join(dirpath, fname)
            rel = os.path.relpath(path, root).replace("\\", "/")
            stem = os.path.splitext(rel.replace("/", "_"))[0]
            is_diseased = _class_from_path(rel)
            if is_diseased is None:
                continue
            patient_id = _patient_of(stem)
            samples.append((path, patient_id, stem, is_diseased))
    if not samples:
        raise RuntimeError(
            f"No CheXpert images found under {root}. "
            "Expected subfolders named healthy/ and diseased/."
        )
    return samples


class ChexpertDataset(torch.utils.data.Dataset):
    """
    CheXpert PA chest X-ray dataset compatible with BratsNpzDataset / SpiderDataset.

    Patient-level splits (70/15/15, seeded). Modes mirror SPIDER:

      - test_flag=False, mode='diffusion': TRAIN patients, healthy only
      - test_flag=False, mode='classifier': TRAIN patients, healthy + diseased
      - test_flag=True, split='val'|'test': held-out healthy + synthetic anomaly
        (localization eval; GT mask from injection)

    ``include_anomalous`` keeps diseased slices during CFG / class-conditional
    diffusion training (label=1, no pixel mask).
    """

    def __init__(
        self,
        directory=DEFAULT_CHEXPERT_ROOT,
        test_flag=False,
        mode="diffusion",
        image_size=256,
        seed=42,
        anomaly_prob=0.5,
        split="test",
        include_anomalous=False,
        eval_real_pathology=False,
    ):
        super().__init__()
        self.directory = os.path.expanduser(directory)
        self.test_flag = test_flag
        self.mode = mode
        self.image_size = image_size
        self.rng = random.Random(seed)
        self.anomaly_prob = anomaly_prob
        self.include_anomalous = include_anomalous
        self.eval_real_pathology = eval_real_pathology
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train'|'val'|'test', got {split!r}")
        self.split = split

        all_samples = discover_chexpert_samples(self.directory)
        patient_ids = [s[1] for s in all_samples]
        train_pids, val_pids, test_pids = split_patients(patient_ids, seed=seed)

        if test_flag:
            allowed = val_pids if split == "val" else test_pids
            if eval_real_pathology:
                # Image-level detection: real healthy + diseased inputs (weak
                # labels, no pixel GT) so the detection AUROC has both classes.
                # Deterministically shuffle so a strided/truncated eval subset
                # stays class-balanced (the raw order is healthy-then-diseased,
                # which would otherwise make a small stride sample one class).
                det = [s for s in all_samples if s[1] in allowed]
                random.Random(1234).shuffle(det)
                self.database = det
            else:
                # Localization protocol: synthetic anomalies on healthy slices.
                self.database = [
                    s for s in all_samples if s[1] in allowed and s[3] == 0
                ]
        elif mode == "classifier":
            allowed = train_pids
            self.database = [s for s in all_samples if s[1] in allowed]
        else:
            allowed = train_pids
            self.database = [
                s for s in all_samples
                if s[1] in allowed and (s[3] == 0 or self.include_anomalous)
            ]

        if not self.database:
            raise RuntimeError(
                f"No CheXpert samples for mode={mode}, test_flag={test_flag} "
                f"under {self.directory}"
            )

    def __len__(self):
        return len(self.database)

    def __getitem__(self, idx):
        img_path, _patient_id, stem, is_diseased = self.database[idx]
        arr = _load_grayscale(img_path, self.image_size)
        image = torch.from_numpy(arr).unsqueeze(0)
        label = torch.zeros(1, self.image_size, self.image_size)
        weak_label = int(is_diseased)

        if self.test_flag and self.eval_real_pathology:
            # Real pathology detection: keep the true weak label (healthy=0,
            # diseased=1), no synthetic injection and no pixel GT.
            weak_label = int(is_diseased)
        elif self.test_flag or (
            (self.mode == "classifier"
             or (self.include_anomalous and self.mode == "diffusion"))
            and self.rng.random() < self.anomaly_prob
            and not is_diseased
        ):
            arr, anomaly_mask = inject_synthetic_anomaly(arr, self.rng)
            image = torch.from_numpy(arr).unsqueeze(0)
            label[0] = torch.from_numpy(anomaly_mask)
            weak_label = 1

        out_dict = {"y": weak_label}
        return image, out_dict, weak_label, label, stem
