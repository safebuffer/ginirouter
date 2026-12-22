"""Patient-level train/val/test splits shared by all dataset loaders."""

import random

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15


def split_patients(patient_ids, seed=42):
    """Deterministic patient-level train / val / test split (70/15/15)."""
    ids = sorted(set(patient_ids))
    rng = random.Random(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)
    train = set(ids[:n_train])
    val = set(ids[n_train : n_train + n_val])
    test = set(ids[n_train + n_val :])
    return train, val, test
