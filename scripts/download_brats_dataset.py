"""
Download BraTS2020 (Kaggle mirror) and preprocess into per-slice .npz files for
the diffusion-anomaly pipeline.

Requires KAGGLE_API_TOKEN in .env or environment.

Source: awsaf49/brats20-dataset-training-validation
  BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/BraTS20_Training_XXX/
    BraTS20_Training_XXX_{flair,t1,t1ce,t2,seg}.nii   (each 240x240x155)

Output: data/brats/data/<volume_id>_<slice>.npz, each containing
  img : float16 (4, H, W)  channels = [t1, t1ce, t2, flair], per-volume p99-normalised to [0,1]
  seg : uint8   (H, W)     binary tumour mask (BraTS labels 1/2/4 -> 1)

Usage:
  python scripts/download_brats_dataset.py
  python scripts/download_brats_dataset.py --max_volumes 150 --slice_step 2
"""

import argparse
import glob
import os
import shutil
import sys

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

KAGGLE_DATASET = "awsaf49/brats20-dataset-training-validation"
MODALITIES = ["t1", "t1ce", "t2", "flair"]  # channel order (matches bratsloader)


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
    print(f"Downloading {KAGGLE_DATASET} (this is ~30GB unzipped) ...")
    api.dataset_download_files(KAGGLE_DATASET, path=raw_dir, unzip=True)


def normalize_modality(vol):
    """Per-volume p99 normalisation of nonzero voxels -> [0, 1] float32."""
    vol = vol.astype(np.float32)
    nz = vol[vol > 0]
    if nz.size == 0:
        return np.zeros_like(vol)
    p99 = np.percentile(nz, 99)
    if p99 <= 0:
        return np.zeros_like(vol)
    return np.clip(vol / p99, 0.0, 1.0)


def find_volume_dirs(raw_dir):
    flairs = glob.glob(os.path.join(raw_dir, "**", "*_flair.nii*"), recursive=True)
    vol_dirs = sorted({os.path.dirname(p) for p in flairs})
    return vol_dirs


def modality_path(vol_dir, vol_id, mod):
    hits = glob.glob(os.path.join(vol_dir, f"*_{mod}.nii*"))
    return hits[0] if hits else None


def preprocess(raw_dir, out_dir, max_volumes, slice_step, margin, brain_frac):
    import nibabel

    os.makedirs(out_dir, exist_ok=True)
    vol_dirs = find_volume_dirs(raw_dir)
    if not vol_dirs:
        raise RuntimeError(f"No BraTS volumes found under {raw_dir}")
    if max_volumes > 0:
        vol_dirs = vol_dirs[:max_volumes]
    print(f"Preprocessing {len(vol_dirs)} volumes -> {out_dir}")

    n_slices = n_tumor = 0
    index_rows = []
    for vi, vol_dir in enumerate(vol_dirs, 1):
        vol_id = os.path.basename(vol_dir)
        try:
            mods = []
            for m in MODALITIES:
                p = modality_path(vol_dir, vol_id, m)
                if p is None:
                    raise FileNotFoundError(f"missing {m} for {vol_id}")
                mods.append(normalize_modality(nibabel.load(p).get_fdata()))
            seg_p = modality_path(vol_dir, vol_id, "seg")
            seg = (nibabel.load(seg_p).get_fdata() > 0).astype(np.uint8)
        except Exception as e:
            print(f"  [skip] {vol_id}: {e}")
            continue

        stack = np.stack(mods, axis=0)          # (4, H, W, Z)
        z_dim = stack.shape[-1]
        for z in range(margin, z_dim - margin, slice_step):
            flair_slice = stack[3, :, :, z]
            if (flair_slice > 0).mean() < brain_frac:
                continue
            img = stack[:, :, :, z].astype(np.float16)     # (4, H, W)
            seg_slice = seg[:, :, z].astype(np.uint8)       # (H, W)
            stem = f"{vol_id}_{z:03d}"
            np.savez_compressed(
                os.path.join(out_dir, f"{stem}.npz"),
                img=img, seg=seg_slice,
            )
            has_tumour = int(bool(seg_slice.any()))
            index_rows.append((stem, has_tumour))
            n_slices += 1
            n_tumor += has_tumour
        if vi % 25 == 0 or vi == len(vol_dirs):
            print(f"  [{vi}/{len(vol_dirs)}] {vol_id}: {n_slices} slices ({n_tumor} with tumour)")

    with open(os.path.join(out_dir, "index.csv"), "w", encoding="utf-8") as f:
        f.write("stem,has_tumour\n")
        for stem, ht in index_rows:
            f.write(f"{stem},{ht}\n")

    print(f"Done. {n_slices} slices ({n_tumor} tumour / {n_slices - n_tumor} healthy) at {out_dir}")
    return n_slices


def main():
    ap = argparse.ArgumentParser(description="Download + preprocess BraTS2020 to per-slice npz")
    ap.add_argument("--output", default=os.path.join(PROJECT_ROOT, "data", "brats"))
    ap.add_argument("--max_volumes", type=int, default=0, help="0 = all volumes")
    ap.add_argument("--slice_step", type=int, default=2)
    ap.add_argument("--margin", type=int, default=20, help="skip this many axial slices top & bottom")
    ap.add_argument("--brain_frac", type=float, default=0.02, help="min nonzero (brain) fraction to keep a slice")
    ap.add_argument("--force_download", action="store_true")
    ap.add_argument("--keep_raw", action="store_true", help="don't delete the raw .nii volumes after preprocessing")
    args = ap.parse_args()

    raw_dir = os.path.join(args.output, "raw")
    out_dir = os.path.join(args.output, "data")

    have_raw = bool(find_volume_dirs(raw_dir))
    if args.force_download or not have_raw:
        download_raw(raw_dir)

    existing = glob.glob(os.path.join(out_dir, "*.npz"))
    if existing:
        print(f"Processed slices already present ({len(existing)} npz at {out_dir})")
    else:
        preprocess(raw_dir, out_dir, args.max_volumes, args.slice_step,
                   args.margin, args.brain_frac)
        if not args.keep_raw:
            print("Removing raw volumes to free disk ...")
            shutil.rmtree(raw_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
