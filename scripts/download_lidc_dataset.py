"""
Download LIDC-IDRI (TCIA lung-CT, real radiologist nodule annotations) and
preprocess into per-slice .npz files for the diffusion-anomaly pipeline.

LIDC-IDRI is the benchmark's second REAL-pathology dataset (alongside BraTS) and
its first real-pathology *localization* task: ~1,018 thoracic CT scans with lung
nodules contoured by up to four radiologists. Annotations come from the
``pylidc`` library (which ships its own annotation database); we only need the
DICOM images on disk.

IMAGE SOURCE - NCI Imaging Data Commons (IDC), via the ``idc-index`` package.
LIDC-IDRI is fully public (CC BY 3.0, no login/token). IDC pulls the DICOMs from
cloud object storage with ``s5cmd`` (fast + resumable) and writes them in the
exact layout pylidc expects:

    <root>/LIDC-IDRI-XXXX/<StudyInstanceUID>/<SeriesInstanceUID>/*.dcm

(NOTE: the Kaggle dataset ``justinkirby/the-cancer-imaging-archive-lidcidri`` is
METADATA ONLY - XML annotations + a .tcia manifest, ~169 MB - it does NOT contain
the DICOM images, which is why we download from IDC instead.)

Output: data/lidc/data/<patient_id>_<slice>.npz, each containing
  img : float16 (1, S, S)  lung-windowed CT in [0, 1]   (S = --store_size)
  seg : uint8   (S, S)     binary nodule mask (consensus of >=1 reader, >=3 mm)
plus data/lidc/data/index.csv  (stem,has_nodule) for fast split filtering.

Requires:  pip install idc-index pylidc pydicom scipy

Usage:
  python scripts/download_lidc_dataset.py                     # full download + prep
  python scripts/download_lidc_dataset.py --lidc_root /data/LIDC-IDRI  # local DICOM
  python scripts/download_lidc_dataset.py --max_scans 5       # quick smoke test
"""

import argparse
import configparser
import glob
import os
import shutil
import sys

import numpy as np

# pylidc still calls configparser.SafeConfigParser, removed in Python 3.12.
if not hasattr(configparser, "SafeConfigParser"):
    configparser.SafeConfigParser = configparser.ConfigParser

# --- NumPy >=1.24 compatibility shim for pylidc -----------------------------
# pylidc's cluster_annotations() still uses the deprecated aliases np.int /
# np.float / np.bool, which were REMOVED in NumPy 1.24+. Without this shim every
# scan throws "module 'numpy' has no attribute 'int'" and silently falls back to
# "healthy-only", yielding a dataset with ZERO nodule masks. Restore the aliases.
for _alias, _builtin in (("int", int), ("float", float), ("bool", bool),
                         ("object", object), ("str", str)):
    if not hasattr(np, _alias):
        setattr(np, _alias, _builtin)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

IDC_COLLECTION_ID = "lidc_idri"
# pylidc "option 1" layout: <root>/LIDC-IDRI-XXXX/<studyUID>/<seriesUID>/*.dcm
IDC_DIR_TEMPLATE = "%PatientID/%StudyInstanceUID/%SeriesInstanceUID"


# ---------------------------------------------------------------------------
# image download (NCI Imaging Data Commons)
# ---------------------------------------------------------------------------
def download_images_idc(raw_dir, max_scans, modality="CT"):
    """Download LIDC-IDRI CT DICOMs from IDC into ``raw_dir`` (pylidc layout).

    Returns the directory that directly contains the LIDC-IDRI-XXXX folders.
    """
    from idc_index import IDCClient

    os.makedirs(raw_dir, exist_ok=True)
    client = IDCClient()

    # Try to restrict to CT (and to N patients for a smoke test) via the index.
    series_uids = None
    try:
        idx = client.index
        col = "collection_id" if "collection_id" in idx.columns else "collection"
        sel = idx[idx[col] == IDC_COLLECTION_ID]
        if modality and "Modality" in sel.columns:
            sel = sel[sel["Modality"] == modality]
        if max_scans and max_scans > 0 and "PatientID" in sel.columns:
            keep = sorted(sel["PatientID"].unique())[:max_scans]
            sel = sel[sel["PatientID"].isin(keep)]
        if "SeriesInstanceUID" in sel.columns and len(sel):
            series_uids = sorted(sel["SeriesInstanceUID"].unique().tolist())
    except Exception as e:
        print(f"[warn] could not filter IDC index ({e}); "
              "falling back to full-collection download.")

    if series_uids:
        print(f"Downloading {len(series_uids)} LIDC-IDRI {modality} series from IDC "
              f"-> {raw_dir} (s5cmd) ...")
        client.download_from_selection(
            seriesInstanceUID=series_uids,
            downloadDir=raw_dir,
            dirTemplate=IDC_DIR_TEMPLATE,
            use_s5cmd_sync=True,
            show_progress_bar=True,
        )
    else:
        print(f"Downloading full LIDC-IDRI collection from IDC -> {raw_dir} (s5cmd) ...")
        client.download_from_selection(
            collection_id=IDC_COLLECTION_ID,
            downloadDir=raw_dir,
            dirTemplate=IDC_DIR_TEMPLATE,
            use_s5cmd_sync=True,
            show_progress_bar=True,
        )
    return find_dicom_root(raw_dir)


def find_dicom_root(raw_dir):
    """Locate the directory that directly contains the LIDC-IDRI-XXXX folders."""
    hits = glob.glob(os.path.join(raw_dir, "**", "LIDC-IDRI-*"), recursive=True)
    subject_dirs = [h for h in hits if os.path.isdir(h)]
    if not subject_dirs:
        return None
    return os.path.dirname(sorted(subject_dirs)[0])


# ---------------------------------------------------------------------------
# pylidc configuration (points the library at our DICOM tree)
# ---------------------------------------------------------------------------
def configure_pylidc(dicom_root):
    """Write ~/.pylidcrc so pylidc can locate the DICOM files."""
    cfg = configparser.ConfigParser()
    cfg["dicom"] = {"path": dicom_root, "warn": "False"}
    conf_path = os.path.join(os.path.expanduser("~"), ".pylidcrc")
    with open(conf_path, "w", encoding="utf-8") as f:
        cfg.write(f)
    print(f"Wrote pylidc config -> {conf_path} (dicom path: {dicom_root})")


# ---------------------------------------------------------------------------
# HU windowing + resize
# ---------------------------------------------------------------------------
def lung_window(vol_hu, hu_min, hu_max):
    """Clip HU to a lung/soft-tissue window and scale to [0, 1] float32."""
    vol = np.clip(vol_hu.astype(np.float32), hu_min, hu_max)
    return (vol - hu_min) / float(hu_max - hu_min)


def resize_volume(vol, mask, store_size):
    """Downsample (H, W) of the volume + mask to store_size x store_size.

    Chest CT is 512x512; we resize (preserve full lung field) rather than crop,
    since nodules are frequently peripheral. Image -> bilinear (order=1),
    mask -> nearest (order=0) so labels stay binary.
    """
    from scipy.ndimage import zoom

    h, w = vol.shape[0], vol.shape[1]
    if (h, w) == (store_size, store_size):
        return vol, mask
    fy, fx = store_size / float(h), store_size / float(w)
    vol_r = zoom(vol, (fy, fx, 1), order=1)
    mask_r = zoom(mask, (fy, fx, 1), order=0)
    return vol_r.astype(np.float32), (mask_r > 0).astype(np.uint8)


# ---------------------------------------------------------------------------
# preprocessing
# ---------------------------------------------------------------------------
def preprocess(out_dir, max_scans, healthy_step, consensus_level,
               hu_min, hu_max, min_tissue_frac, store_size):
    import pylidc as pl
    from pylidc.utils import consensus

    os.makedirs(out_dir, exist_ok=True)
    scans = pl.query(pl.Scan)
    total = scans.count()
    if total == 0:
        raise RuntimeError(
            "pylidc found no scans. Check the DICOM path in ~/.pylidcrc and that "
            "the tree contains LIDC-IDRI-XXXX/<study>/<series>/*.dcm files."
        )
    if max_scans > 0:
        scans = scans.limit(max_scans)
    n_do = min(total, max_scans) if max_scans > 0 else total
    print(f"Preprocessing {n_do}/{total} LIDC scans -> {out_dir}")

    n_slices = n_nodule = 0
    index_rows = []
    for si, scan in enumerate(scans, 1):
        pid = scan.patient_id                       # "LIDC-IDRI-0001"
        try:
            vol = scan.to_volume(verbose=False)     # (H, W, Z) in HU
        except Exception as e:
            print(f"  [skip] {pid}: to_volume failed ({e})")
            continue

        mask = np.zeros(vol.shape, dtype=np.uint8)
        try:
            nodules = scan.cluster_annotations()
        except Exception as e:
            print(f"  [warn] {pid}: cluster_annotations failed ({e}); healthy-only")
            nodules = []
        for anns in nodules:
            if not anns:
                continue
            try:
                cmask, cbbox, _ = consensus(anns, clevel=consensus_level)
            except Exception:
                continue
            mask[cbbox] |= cmask.astype(np.uint8)

        img_vol = lung_window(vol, hu_min, hu_max)  # (H, W, Z) in [0,1]
        if store_size > 0:
            img_vol, mask = resize_volume(img_vol, mask, store_size)
        z_dim = img_vol.shape[-1]
        for z in range(z_dim):
            seg_slice = mask[:, :, z].astype(np.uint8)
            has_nodule = bool(seg_slice.any())
            if not has_nodule:
                # subsample healthy slices; require lung/tissue actually present
                if z % healthy_step != 0:
                    continue
                if (img_vol[:, :, z] > 0.05).mean() < min_tissue_frac:
                    continue
            img = img_vol[:, :, z].astype(np.float16)[None]   # (1, S, S)
            stem = f"{pid}_{z:03d}"
            np.savez_compressed(
                os.path.join(out_dir, f"{stem}.npz"),
                img=img, seg=seg_slice,
            )
            index_rows.append((stem, int(has_nodule)))
            n_slices += 1
            n_nodule += int(has_nodule)
        if si % 10 == 0 or si == n_do:
            print(f"  [{si}/{n_do}] {pid}: {n_slices} slices ({n_nodule} with nodule)")

    with open(os.path.join(out_dir, "index.csv"), "w", encoding="utf-8") as f:
        f.write("stem,has_nodule\n")
        for stem, hn in index_rows:
            f.write(f"{stem},{hn}\n")

    print(f"Done. {n_slices} slices ({n_nodule} nodule / "
          f"{n_slices - n_nodule} healthy) at {out_dir}")
    return n_slices


def main():
    ap = argparse.ArgumentParser(
        description="Download (IDC) + preprocess LIDC-IDRI to per-slice npz")
    ap.add_argument("--output", default=os.path.join(PROJECT_ROOT, "data", "lidc"))
    ap.add_argument("--lidc_root", default=None,
                    help="Path to a pre-downloaded DICOM tree (skips IDC download).")
    ap.add_argument("--max_scans", type=int, default=0, help="0 = all scans")
    ap.add_argument("--healthy_step", type=int, default=8,
                    help="Keep every Nth nodule-free slice (nodule slices always kept).")
    ap.add_argument("--consensus_level", type=float, default=0.5,
                    help="pylidc consensus threshold across readers (0-1).")
    ap.add_argument("--hu_min", type=float, default=-1000.0,
                    help="Lower HU clip for the lung window.")
    ap.add_argument("--hu_max", type=float, default=400.0,
                    help="Upper HU clip for the lung window.")
    ap.add_argument("--min_tissue_frac", type=float, default=0.05,
                    help="Min fraction of non-air pixels to keep a healthy slice.")
    ap.add_argument("--store_size", type=int, default=256,
                    help="Downsample slices+masks to this size on disk "
                         "(0 = keep native 512; the loader resizes to image_size anyway).")
    ap.add_argument("--keep_raw", action="store_true",
                    help="Don't delete the raw DICOM tree after preprocessing.")
    args = ap.parse_args()

    raw_dir = os.path.join(args.output, "raw")
    out_dir = os.path.join(args.output, "data")

    existing = glob.glob(os.path.join(out_dir, "*.npz"))
    if existing:
        print(f"Processed slices already present ({len(existing)} npz at {out_dir})")
        return

    if args.lidc_root:
        dicom_root = args.lidc_root
    else:
        dicom_root = find_dicom_root(raw_dir)
        have = 0
        if dicom_root and os.path.isdir(dicom_root):
            have = len([
                name for name in os.listdir(dicom_root)
                if name.startswith("LIDC-IDRI-")
            ])
        need = args.max_scans if args.max_scans > 0 else 1018
        if dicom_root is None or have < need:
            dicom_root = download_images_idc(raw_dir, args.max_scans)
    if not dicom_root or not os.path.isdir(dicom_root):
        print(f"Error: could not locate LIDC-IDRI DICOM tree under {raw_dir}.")
        sys.exit(1)

    configure_pylidc(dicom_root)
    n_slices = preprocess(
        out_dir, args.max_scans, args.healthy_step, args.consensus_level,
        args.hu_min, args.hu_max, args.min_tissue_frac, args.store_size)
    if not n_slices:
        print("Preprocess wrote no slices; keeping the raw DICOM tree.")
        sys.exit(1)

    if not args.lidc_root and not args.keep_raw:
        print("Removing raw DICOM tree to free disk ...")
        shutil.rmtree(raw_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
