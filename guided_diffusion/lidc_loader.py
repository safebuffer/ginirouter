"""
LIDC-IDRI lung-CT per-slice loader for the diffusion-anomaly pipeline.

Reads the .npz slices produced by scripts/download_lidc_dataset.py and exposes
the same 5-tuple interface as BratsNpzDataset so train_pipeline.py can train on
it via ``--dataset lidc``. Like BraTS (and unlike SPIDER/CheXpert),
LIDC-IDRI has REAL lesion masks - radiologist-annotated lung-nodule
segmentations - so NO synthetic anomalies are injected. This is the second
real-pathology dataset in the benchmark and the first real-pathology
*localization* task on CT.

Each npz holds:
  img : float16 (1, H, W)  lung-windowed CT in [0, 1]
  seg : uint8   (H, W)     binary nodule mask: every >=3 mm nodule outlined
                           by >=1 radiologist, each bounded by the pylidc
                           consensus of its annotators (download_lidc_dataset.py
                           --consensus_level, default 0.5 = >=half of them)

__getitem__ returns (image, {"y": weak_label}, weak_label, label, stem) with
image in [-1, 1] shaped (1, image_size, image_size) and label (1, image_size,
image_size).
"""

import glob
import os

import numpy as np
import torch
import torch.nn.functional as F

from .dataset_splits import split_patients

DEFAULT_LIDC_ROOT = os.path.join("data", "lidc", "data")


def _resize_img(arr, size):
    """Resize a (1, H, W) float image to (1, size, size) with bilinear interp.

    Chest CT is 512x512 and lung nodules are frequently peripheral/subpleural,
    so we RESIZE (preserve the full lung field) rather than centre-crop, which
    would discard the outer border and silently drop peripheral nodules.
    """
    if arr.shape[-1] == size and arr.shape[-2] == size:
        return arr
    t = torch.from_numpy(np.ascontiguousarray(arr)).float().unsqueeze(0)  # (1,1,H,W)
    t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    return t.squeeze(0).numpy()  # (1, size, size)


def _resize_mask(arr, size):
    """Resize a (H, W) binary mask to (size, size), preserving small nodules.

    Uses area ("any-footprint") pooling + threshold so that a nodule with any
    overlap in a target cell survives downsampling (nearest-neighbour can drop
    tiny nodules when image_size < stored size).
    """
    if arr.shape[-1] == size and arr.shape[-2] == size:
        return arr
    t = torch.from_numpy(np.ascontiguousarray(arr)).float().unsqueeze(0).unsqueeze(0)
    t = F.interpolate(t, size=(size, size), mode="area")
    return (t.squeeze(0).squeeze(0) > 0).float().numpy()


def _patient_of(stem):
    # "LIDC-IDRI-0001_042" -> "LIDC-IDRI-0001"
    return stem.rsplit("_", 1)[0]


def discover_lidc_slices(root):
    files = sorted(glob.glob(os.path.join(root, "*.npz")))
    if not files:
        raise FileNotFoundError(
            f"No LIDC slices found under {root}. "
            "Run: python scripts/download_lidc_dataset.py"
        )
    return files


class LidcNpzDataset(torch.utils.data.Dataset):
    """
    Patient-level splits (no slice leakage), mirroring BratsNpzDataset.

    Modes / splits:
      - test_flag=False, mode='diffusion': TRAIN patients, HEALTHY slices only
        (nodule-free), unless ``include_anomalous`` (CFG backbone) also keeps
        nodule slices with label=1.
      - test_flag=False, mode='classifier': TRAIN patients, healthy + nodule
      - test_flag=True, split='val' : VAL patients, NODULE slices  -> tune here
      - test_flag=True, split='test': TEST patients, NODULE slices -> touch once

    ``split`` only takes effect when ``test_flag=True``. ``eval_real_pathology``
    is accepted for interface parity with CheXpert but is a no-op: LIDC always
    has real pixel masks, so localization eval uses them directly.
    """

    def __init__(self, directory=DEFAULT_LIDC_ROOT, test_flag=False,
                 mode="diffusion", image_size=256, seed=42, anomaly_prob=0.5,
                 split="test", include_anomalous=False, eval_real_pathology=False):
        super().__init__()
        self.directory = os.path.expanduser(directory)
        self.test_flag = test_flag
        self.mode = mode
        self.image_size = image_size
        self.include_anomalous = include_anomalous
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train'|'val'|'test', got {split!r}")
        self.split = split

        files = discover_lidc_slices(self.directory)
        nodule_index = self._load_index(self.directory)
        pids = [_patient_of(os.path.splitext(os.path.basename(f))[0]) for f in files]
        train_p, val_p, test_p = split_patients(pids, seed=seed)

        if test_flag:
            allowed = val_p if split == "val" else test_p
        else:
            allowed = train_p  # diffusion + classifier both train on TRAIN patients

        self.database = []
        for f in files:
            stem = os.path.splitext(os.path.basename(f))[0]
            if _patient_of(stem) not in allowed:
                continue
            if nodule_index is not None:
                has_nodule = bool(nodule_index.get(stem, 0))
            else:
                has_nodule = bool(np.load(f)["seg"].any())
            if (mode == "diffusion" and not test_flag and has_nodule
                    and not self.include_anomalous):
                continue          # default: diffusion trains on healthy anatomy only
            if test_flag and not has_nodule:
                continue          # need a GT mask to score localization
            self.database.append((f, stem, has_nodule))

        if not self.database:
            raise RuntimeError(
                f"No LIDC samples for mode={mode}, test_flag={test_flag} "
                f"under {self.directory}"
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
                stem, hn = line.split(",")
                index[stem] = int(hn)
        return index

    def __len__(self):
        return len(self.database)

    def __getitem__(self, idx):
        path, stem, has_nodule = self.database[idx]
        npz = np.load(path)
        img = npz["img"].astype(np.float32)                          # (1, H, W) or (H, W) in [0,1]
        if img.ndim == 2:
            img = img[None]                                          # (1, H, W)
        img = _resize_img(img, self.image_size)                     # (1, size, size)
        img = img * 2.0 - 1.0                                        # -> [-1, 1]
        seg = _resize_mask(npz["seg"].astype(np.float32), self.image_size)  # (size, size)

        image = torch.from_numpy(np.ascontiguousarray(img))
        label = torch.from_numpy(np.ascontiguousarray(seg)).unsqueeze(0)    # (1, size, size)
        weak_label = 1 if has_nodule else 0
        return image, {"y": weak_label}, weak_label, label, stem
