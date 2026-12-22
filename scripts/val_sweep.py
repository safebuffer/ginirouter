#!/usr/bin/env python3
"""
val_sweep.py - validation sweeps (eval-only, reuses trained ckpts).

Runs the VAL diagnostics / frozen-TEST subset on an already
-trained run (diffusion EMA + classifier already under results/<run_name>/):

  * cfg_scale sweep        (CFG datasets: chexpert, spider, lidc) on config `cfg`
  * classifier_scale sweep (CG dataset:  brats)                   on config `baseline`
  * noise-level (L) sweep  (all)                                  on the primary config
  * small-lesion 2x2       (lesion_area_max=200): baseline/calibrated/cfg/cfg_calibrated
  * multi-mask consensus   (brats)                               config `consensus`, n=5
  * real-pathology detection AUROC (chexpert)                    eval_real_pathology

Each point gets a UNIQUE eval tag so nothing is overwritten. Every point reuses
scripts.run_ablations.run_one, i.e. the exact same eval command as the validated
benchmark grid - this script only varies one scalar at a time and the tag.

NOTE on "DDIM steps": the eval path reconstructs by DDIM-encoding to `noise_level`
over the full 1000-step schedule; there is no separate DDIM-step-count knob in the
eval code. The temporal/denoising-depth axis is therefore the `noise_level (L)`
sweep. A distinct step-count sweep would need a sampler change and is out of scope.

Usage (on the remote box, dataset already downloaded):
  python scripts/val_sweep.py --dataset chexpert --run_name run_chexpert_cfg \
      --eval_split val --phase val --sweep_eval_samples 24
"""
import argparse
import copy
import csv
import os
import sys
import time
import traceback

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from scripts import run_ablations as ra
from scripts import train_pipeline as tp

# --- sweep grids -------------------------
CFG_SCALES = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0]
CLF_SCALES = [50.0, 100.0, 150.0, 200.0]
NOISE_LEVELS = [250, 400, 500, 600, 750]
ANCHOR_L = 500
ANCHOR_CFG = 3.0
ANCHOR_CLF = 100.0
SMALL_LESION_MAX = 200
GRID_2X2 = ["baseline", "calibrated", "cfg", "cfg_calibrated"]

# datasets whose winning arm is classifier-free guidance
CFG_PARADIGM = {"chexpert", "spider", "lidc"}


def _tag_scalar(v):
    return str(v).replace(".", "p").rstrip("p") if isinstance(v, float) else str(int(v))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=sorted(tp.DATASETS.keys()))
    p.add_argument("--run_name", required=True)
    p.add_argument("--eval_split", choices=["val", "test"], default="val")
    p.add_argument("--phase", choices=["val", "test"], default="val")
    p.add_argument("--sweep_eval_samples", type=int, default=24,
                   help="patient cap for scale/noise sweep points (speed; ranking only)")
    p.add_argument("--data_dir", default=None)
    args = p.parse_args()

    dataset = args.dataset
    run_name = args.run_name
    is_cfg = dataset in CFG_PARADIGM
    primary = "cfg" if is_cfg else "baseline"

    # Build a fully-populated run_ablations args namespace, then apply the
    # per-dataset benchmark protocol (brain_mask, stride, sampler, eval_samples).
    base = ra.build_parser().parse_args([
        "--dataset", dataset,
        "--run_name", run_name,
        "--eval_split", args.eval_split,
        "--python", sys.executable,
    ])
    base.dataset = dataset
    base.run_name = run_name
    base.diffusion_num_classes = 3          # all P0 ckpts are CFG backbones
    base.cfg_scale = ANCHOR_CFG
    base.classifier_scale = ANCHOR_CLF
    base.noise_level = ANCHOR_L
    base.n_consensus = 5
    base.eval_real_pathology = False
    base.lesion_area_min = 0
    base.lesion_area_max = 0
    base.per_patient_cap = 1
    base.eval_samples_cap = 0
    if args.data_dir:
        base.data_dir = args.data_dir
    tp.apply_dataset_benchmark_defaults(base)
    protocol_eval_samples = base.eval_samples

    cfgs = ra.base_configs(base)

    out_csv = os.path.join(PROJECT_ROOT, "results", run_name,
                           f"p0_sweep_{args.phase}.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    cols = ["tag", "axis", "value", "n_patients", "patient_dice_mean",
            "patient_best_dice_mean", "patient_auroc_brain_mean",
            "patient_auprc_brain_mean", "image_detection_auroc", "eval_seconds"]
    rows = []
    failures = []

    def flush():
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in cols})

    def do_point(tag, extra_flags, axis, value):
        a = copy.copy(base)
        # apply per-point scalar overrides already baked on `base` before call
        print(f"\n########## P0 point: {tag}  (axis={axis} value={value}) ##########",
              flush=True)
        t0 = time.time()
        try:
            s = ra.run_one(a, tag, extra_flags)
        except Exception as e:  # noqa: BLE001 - keep sweeping if one point dies
            failures.append((tag, repr(e)))
            print(f"[val_sweep] POINT FAILED {tag}: {e}", flush=True)
            traceback.print_exc()
            rows.append({"tag": tag, "axis": axis, "value": value,
                         "n_patients": "ERROR"})
            flush()
            return
        row = {"tag": tag, "axis": axis, "value": value}
        for k in cols[3:]:
            row[k] = s.get(k)
        rows.append(row)
        flush()
        print(f"[val_sweep] {tag}: dice={s.get('patient_dice_mean')} "
              f"auprc={s.get('patient_auprc_brain_mean')} "
              f"detA={s.get('image_detection_auroc')} "
              f"n={s.get('n_patients')} ({time.time()-t0:.0f}s)", flush=True)

    # ======================= VAL diagnostics =========================
    if args.phase == "val":
        # Cap patients for the ranking sweeps only (speed). Applied AFTER the
        # per-dataset benchmark protocol via train_pipeline --eval_samples_cap.
        base.eval_samples_cap = args.sweep_eval_samples if args.sweep_eval_samples > 0 else 0

        # (1) scale sweep on primary config at anchor L
        base.noise_level = ANCHOR_L
        if is_cfg:
            for v in CFG_SCALES:
                base.cfg_scale = v
                do_point(f"cfg_cs{_tag_scalar(v)}", cfgs["cfg"], "cfg_scale", v)
            base.cfg_scale = ANCHOR_CFG
        else:
            for v in CLF_SCALES:
                base.classifier_scale = v
                do_point(f"baseline_ks{_tag_scalar(v)}", cfgs["baseline"],
                         "classifier_scale", v)
            base.classifier_scale = ANCHOR_CLF

        # (2) noise-level (L) sweep on primary config at anchor scale
        for v in NOISE_LEVELS:
            base.noise_level = v
            do_point(f"{primary}_L{v}", cfgs[primary], "noise_level", v)
        base.noise_level = ANCHOR_L

        # (3) small-lesion 2x2 (val diagnostic) - full protocol (no speed cap)
        base.eval_samples_cap = 0
        base.eval_samples = protocol_eval_samples
        base.lesion_area_max = SMALL_LESION_MAX
        for c in GRID_2X2:
            do_point(f"{c}_sm{SMALL_LESION_MAX}", cfgs[c], "small_lesion", c)
        base.lesion_area_max = 0

        # (consensus is a fixed config, not a swept knob -> run it once in the
        #  frozen TEST phase rather than paying the 5x reconstruction cost twice.)

        # (4) detection AUROC (chexpert only)
        if dataset == "chexpert":
            base.eval_real_pathology = True
            do_point("detection", cfgs["cfg"], "detection", "cfg")
            base.eval_real_pathology = False

    # ======================= frozen TEST subset ======================
    else:  # phase == test
        base.eval_samples = protocol_eval_samples
        base.noise_level = ANCHOR_L
        base.cfg_scale = ANCHOR_CFG
        base.classifier_scale = ANCHOR_CLF

        # small-lesion 2x2 on TEST (frozen final; Wilcoxon computed locally)
        base.lesion_area_max = SMALL_LESION_MAX
        for c in GRID_2X2:
            do_point(f"{c}_sm{SMALL_LESION_MAX}", cfgs[c], "small_lesion", c)
        base.lesion_area_max = 0

        # consensus on TEST (brats) - consistent n=5 arm
        if not is_cfg:
            do_point("consensus_n5", cfgs["consensus"], "consensus", 5)

        # detection AUROC on TEST (chexpert)
        if dataset == "chexpert":
            base.eval_real_pathology = True
            do_point("detection", cfgs["cfg"], "detection", "cfg")
            base.eval_real_pathology = False

    flush()
    print("\n" + "=" * 78)
    print(f"[val_sweep] DONE dataset={dataset} phase={args.phase} "
          f"points={len(rows)} failures={len(failures)}")
    print(f"[val_sweep] summary CSV: {out_csv}")
    if failures:
        print("[val_sweep] FAILED POINTS:")
        for tag, err in failures:
            print(f"   - {tag}: {err}")
    # Non-fatal: a couple of failed points should not void the whole sweep, but
    # a total wipeout should surface as a nonzero exit.
    if rows and len(failures) >= len(rows):
        sys.exit(2)


if __name__ == "__main__":
    main()
