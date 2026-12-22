#!/usr/bin/env python3
"""
Run the paper's 2x2 localization benchmark grid for one or all datasets.

Reuses trained checkpoints under ``results/<run_name>/`` and writes one
``eval_<config>/`` directory per arm (baseline, calibrated, cfg, cfg_calibrated).

Examples
--------
# BraTS (trained run already on disk):
python scripts/run_benchmark.py --dataset brats --run_name run_20260624_125855

# All four datasets (expects run_<dataset> or custom --run_prefix):
python scripts/run_benchmark.py --all --run_prefix run

# CheXpert supplementary detection AUROC (real pathology, no pixel GT):
python scripts/run_benchmark.py --dataset chexpert --run_name run_chexpert \\
    --eval_real_pathology --configs detection
"""
import argparse
import os
import subprocess
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from scripts import train_pipeline as tp

GRID = list(tp.BENCHMARK_GRID_CONFIGS)


def resolve_run_name(dataset, run_name, run_prefix):
    if run_name:
        return run_name
    if run_prefix:
        return f"{run_prefix}_{dataset}"
    return f"run_{dataset}"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=sorted(tp.DATASETS), default=None,
                   help="Single dataset to benchmark.")
    p.add_argument("--all", action="store_true",
                   help="Benchmark every dataset in DATASETS.")
    p.add_argument("--run_name", default=None,
                   help="Existing results/<run_name>/ with trained checkpoints.")
    p.add_argument("--run_prefix", default="run",
                   help="When --all: use <prefix>_<dataset> per dataset (default: run).")
    p.add_argument("--configs", nargs="+", default=None,
                   help=f"Eval configs (default: {GRID}). Use 'detection' for "
                        "CheXpert image-level AUROC only.")
    p.add_argument("--data_dir", default=None)
    p.add_argument("--eval_real_pathology", action="store_true",
                   help="CheXpert: real diseased slices, image-level detection AUROC.")
    p.add_argument("--no_dino", action="store_true")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--dry_run", action="store_true")
    args, extra = p.parse_known_args()

    if args.all:
        datasets = sorted(tp.DATASETS)
    elif args.dataset:
        datasets = [args.dataset]
    else:
        p.error("Specify --dataset <name> or --all.")

    configs = args.configs
    if configs == ["detection"]:
        configs = ["baseline"]
        args.eval_real_pathology = True

    for ds in datasets:
        run = resolve_run_name(ds, args.run_name, args.run_prefix)
        run_dir = os.path.join(PROJECT_ROOT, "results", run)
        if not os.path.isdir(run_dir):
            print(f"[skip] {ds}: no results dir {run_dir}", file=sys.stderr)
            continue
        diff_ckpt = os.path.join(run_dir, "diffusion", "ckpt", "diffusion_ema_latest.pt")
        clf_ckpt = os.path.join(run_dir, "classifier", "ckpt", "classifier_latest.pt")
        if not os.path.isfile(diff_ckpt):
            print(f"[skip] {ds}: missing {diff_ckpt}", file=sys.stderr)
            continue
        if not os.path.isfile(clf_ckpt):
            print(f"[skip] {ds}: missing {clf_ckpt}", file=sys.stderr)
            continue

        cmd = [
            args.python, os.path.join("scripts", "run_ablations.py"),
            "--run_name", run,
            "--dataset", ds,
            "--use_benchmark_protocol",
        ]
        if configs:
            cmd += ["--configs", *configs]
        else:
            cmd += ["--benchmark"]
        if args.data_dir:
            data_dir = tp.normalize_data_dir(ds, args.data_dir)
            cmd += ["--data_dir", data_dir]
        if args.eval_real_pathology:
            cmd += ["--eval_real_pathology"]
        if args.no_dino:
            cmd += ["--no_dino"]
        cmd += extra

        print("\n" + "=" * 72)
        print(f"BENCHMARK {ds} -> results/{run}")
        print("=" * 72)
        if args.dry_run:
            print(" ".join(cmd))
            continue
        subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)

    print("\nDone. Collate tables with:")
    print("  python scripts/collate_paper_tables.py --runs <run_names...>")


if __name__ == "__main__":
    main()
