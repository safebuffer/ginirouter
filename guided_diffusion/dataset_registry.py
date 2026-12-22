"""
Central registry for all pipeline datasets.

Adding a new dataset:
  1. Implement a loader in guided_diffusion/<name>_loader.py (5-tuple contract).
  2. Add an entry to DATASET_SPECS below.
  3. Add a download/prep script under scripts/.

Consumers: train_pipeline.py, script_util.py.
"""

import os

from .brats_npz_loader import BratsNpzDataset, DEFAULT_BRATS_ROOT, _patient_of as _brats_patient_of
from .chexpert_loader import ChexpertDataset, DEFAULT_CHEXPERT_ROOT, _patient_of as _chexpert_patient_of
from .lidc_loader import LidcNpzDataset, DEFAULT_LIDC_ROOT, _patient_of as _lidc_patient_of
from .spider_loader import SpiderDataset, DEFAULT_SPIDER_ROOT

# name -> metadata + wiring
DATASET_SPECS = {
    "spider": {
        "class": SpiderDataset,
        "root": DEFAULT_SPIDER_ROOT,
        "in_channels": 1,
        "download_script": "scripts/download_spider_dataset.py",
        "presence_subpath": "images",
        "presence_glob": "*.png",
        "presence_recurse": False,
        "short_name": "spider",
        # Expanded-N protocol (2026-07): evaluate the FULL held-out test split
        # (eval_samples=0) at a stride that reaches every test patient. Verified
        # coverage: stride 8 -> 32/32 test patients (was stride 22 -> 25).
        "benchmark": {
            "brain_mask": False,
            "eval_stride": 8,
            "sampler": "ddim",
            "eval_samples": 0,
        },
    },
    "brats": {
        "class": BratsNpzDataset,
        "root": DEFAULT_BRATS_ROOT,
        "in_channels": 4,
        "download_script": "scripts/download_brats_dataset.py",
        "presence_subpath": "",
        "presence_glob": "*.npz",
        "presence_recurse": False,
        "short_name": "brats",
        # Expanded-N protocol (2026-07): full held-out test split. Verified
        # coverage: stride 16, eval_samples=0 -> 56/56 test patients, ~115
        # tumour slices (was stride 64 -> 29 patients).
        "benchmark": {
            "brain_mask": True,
            "eval_stride": 16,
            "sampler": "ddim",
            "eval_samples": 0,
        },
    },
    "chexpert": {
        "class": ChexpertDataset,
        "root": DEFAULT_CHEXPERT_ROOT,
        "in_channels": 1,
        "download_script": "scripts/download_chexpert_dataset.py",
        "presence_subpath": "",
        "presence_glob": "*.jpg",
        "presence_recurse": True,
        "short_name": "chexpert",
        # Expanded-N protocol (2026-07): CheXpert test split is huge (3818
        # healthy test patients); fix a large defensible subset of n=300 (one
        # frontal slice each, stride 8 -> 299 patients). Was n=60.
        "benchmark": {
            "brain_mask": False,
            "eval_stride": 8,
            "sampler": "ddim",
            "eval_samples": 300,
        },
    },
    "lidc": {
        "class": LidcNpzDataset,
        "root": DEFAULT_LIDC_ROOT,
        "in_channels": 1,
        "download_script": "scripts/download_lidc_dataset.py",
        "presence_subpath": "",
        "presence_glob": "*.npz",
        "presence_recurse": False,
        "short_name": "lidc",
        # Expanded-N protocol (2026-07): full held-out test split
        # (eval_samples=0, stride 4) to maximise real-mask nodule patients
        # (was n=16).
        "benchmark": {
            "brain_mask": False,
            "eval_stride": 4,
            "sampler": "ddim",
            "eval_samples": 0,
        },
    },
}

DATASET_NAMES = list(DATASET_SPECS.keys())
# BraTS, SPIDER, CheXpert, LIDC-IDRI.
PAPER_DATASET_NAMES = [
    name for name, spec in DATASET_SPECS.items() if spec.get("paper_default", True)
]

DATASET_ALIASES = {
    "mri": "spider",
    "brain": "brats",
    "chest": "chexpert",
    "xray": "chexpert",
    "chex": "chexpert",
    "lung": "lidc",
    "lidc_idri": "lidc",
    "lidc-idri": "lidc",
}

SHORT_NAME = {name: spec["short_name"] for name, spec in DATASET_SPECS.items()}

# Back-compat: name -> (DatasetClass, relative root path)
DATASETS = {name: (spec["class"], spec["root"]) for name, spec in DATASET_SPECS.items()}

DATASET_BENCHMARK_DEFAULTS = {
    name: dict(spec["benchmark"]) for name, spec in DATASET_SPECS.items()
}

BENCHMARK_GRID_CONFIGS = ("baseline", "calibrated", "cfg", "cfg_calibrated")

_PATIENT_ID_FN = {
    "brats": _brats_patient_of,
    "chexpert": _chexpert_patient_of,
    "lidc": _lidc_patient_of,
}


def normalise_dataset(name):
    """Resolve CLI aliases to canonical dataset names."""
    key = name.strip().lower()
    return DATASET_ALIASES.get(key, key)


def get_dataset_class(name):
    if name not in DATASET_SPECS:
        raise ValueError(f"Unknown dataset '{name}'. Choose from {DATASET_NAMES}.")
    return DATASET_SPECS[name]["class"]


def dataset_in_channels(name):
    if name not in DATASET_SPECS:
        raise ValueError(f"Unknown dataset '{name}'. Choose from {DATASET_NAMES}.")
    return DATASET_SPECS[name]["in_channels"]


def default_data_dir(project_root, name):
    return os.path.join(project_root, DATASET_SPECS[name]["root"])


def presence_dir(project_root, name):
    """Directory where slice files live (for shell download/presence checks)."""
    spec = DATASET_SPECS[name]
    base = os.path.join(project_root, spec["root"])
    sub = spec.get("presence_subpath") or ""
    return os.path.join(base, sub) if sub else base


def normalize_data_dir(dataset, data_dir):
    """Map common mistaken paths to the loader root each dataset expects."""
    data_dir = os.path.abspath(os.path.expanduser(data_dir))
    leaf = os.path.basename(data_dir.rstrip(os.sep)).lower()
    if dataset == "chexpert" and leaf in ("healthy", "diseased"):
        return os.path.dirname(data_dir)
    if dataset == "spider" and leaf == "images":
        return os.path.dirname(data_dir)
    return data_dir


def patient_id_from_stem(stem, dataset):
    """Dataset-aware patient id for per-patient metrics (must match loader splits)."""
    fn = _PATIENT_ID_FN.get(dataset)
    if fn is not None:
        return fn(stem)
    return stem.split("_")[0]
