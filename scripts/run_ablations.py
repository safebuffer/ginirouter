"""
Ablation / hyperparameter-sweep runner for the BraTS anomaly-detection pipeline.

Reuses ONE already-trained run (diffusion + classifier checkpoints) and re-runs
only the evaluation phase under different guidance / consensus configurations, so
the whole grid costs inference time only. Each config writes to a separate
``results/<run>/eval_<tag>/`` directory, and the summaries are collated into
``results/<run>/ablations.csv`` plus a printed Markdown table.

Prerequisite: a finished/partly-finished run produced by ``train_pipeline.py``
under ``results/<run_name>/`` containing
``diffusion/ckpt`` and ``classifier/ckpt``.

Examples
--------
# Default benchmark: dino + multi-mask consensus across all four datasets
# (brats, chexpert, lidc, spider), each run located via the {dataset} template.
python scripts/run_ablations.py --run_name "run_{dataset}"

# Only a noise-level sweep on the baseline for one dataset:
python scripts/run_ablations.py --run_name run_brats --dataset brats \
    --configs baseline --noise_levels 300 400 500 600

# Skip DINO configs (no internet on the box):
python scripts/run_ablations.py --run_name "run_{dataset}" --no_dino
"""

import os
import sys
import copy
import json
import argparse
import subprocess

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from scripts import train_pipeline as tp
# Named ablation configurations. Each maps to extra CLI flags for train_pipeline.
# All run eval-only (--skip_diffusion --skip_classifier) on the SAME checkpoints.
def base_configs(args):
    n = args.n_consensus
    cfgs = {
        # Vanilla Wolleb et al. classifier guidance, single reconstruction.
        "baseline": ["--guidance_source", "classifier", "--n_consensus", "1"],
        # Enhancement #1: uncertainty-weighted (MC-Dropout) guidance.
        "uncertainty": ["--guidance_source", "classifier", "--n_consensus", "1",
                        "--uncertainty_guidance",
                        "--classifier_dropout", str(args.classifier_dropout),
                        "--mc_samples", str(args.mc_samples)],
        # Enhancement #2: DINO-v2 self-supervised guidance (replaces classifier).
        "dino": ["--guidance_source", "dino", "--n_consensus", "1",
                 "--dino_probe_steps", str(args.dino_probe_steps)],
        # Classifier + DINO guidance summed.
        "both_guides": ["--guidance_source", "both", "--n_consensus", "1",
                        "--dino_probe_steps", str(args.dino_probe_steps)],
        # Enhancement #3: multi-mask consensus (Mahalanobis over N reconstructions).
        "consensus": ["--guidance_source", "classifier",
                      "--n_consensus", str(n), "--consensus_agg", "mahalanobis",
                      "--consensus_noise_jitter", str(args.consensus_noise_jitter)],
        # Everything together.
        "all": ["--guidance_source", "both", "--uncertainty_guidance",
                "--classifier_dropout", str(args.classifier_dropout),
                "--mc_samples", str(args.mc_samples),
                "--n_consensus", str(n), "--consensus_agg", "mahalanobis",
                "--consensus_combine", "multiply",
                "--consensus_noise_jitter", str(args.consensus_noise_jitter),
                "--dino_probe_steps", str(args.dino_probe_steps)],
        # Method #2: unconditional-reconstruction calibration (residual).
        "calibrated": ["--guidance_source", "classifier", "--n_consensus", "1",
                       "--calibrate", "residual"],
        # Method #1: multi-noise (size-adaptive) fusion.
        "multinoise": ["--guidance_source", "classifier", "--n_consensus", "1",
                       "--multi_noise", args.multi_noise,
                       "--multi_noise_fuse", args.multi_noise_fuse],
        # Methods #1 + #2 combined (the proposed full method).
        "calib_multinoise": ["--guidance_source", "classifier", "--n_consensus", "1",
                             "--calibrate", "residual",
                             "--multi_noise", args.multi_noise,
                             "--multi_noise_fuse", args.multi_noise_fuse],

        # ---- Direction B: classifier-free (implicit) guidance arm ----
        # Requires a CFG-trained diffusion checkpoint (--diffusion_num_classes 3).
        # The 2x2 head-to-head is: {baseline, calibrated} (classifier-guided) x
        # {cfg, cfg_calibrated} (classifier-free), all on the same backbone.
        "cfg": ["--guidance_source", "cfg", "--n_consensus", "1"],
        # Classifier-free guidance + the post-hoc residual calibration plug-in.
        "cfg_calibrated": ["--guidance_source", "cfg", "--n_consensus", "1",
                           "--calibrate", "residual"],
        # CFG backbone + multi-mask consensus (brings the consensus robustness that
        # helped BraTS onto the classifier-free arm that wins spider/chexpert/lidc).
        "cfg_consensus": ["--guidance_source", "cfg",
                          "--n_consensus", str(n), "--consensus_agg", "mahalanobis",
                          "--consensus_noise_jitter", str(args.consensus_noise_jitter)],
        # CFG backbone + residual calibration + size-adaptive multi-noise fusion
        # (the "proposed full method" on the classifier-free arm). Note: multi_noise
        # and consensus are mutually exclusive, so this runs n_consensus=1.
        "cfg_calib_multinoise": ["--guidance_source", "cfg", "--n_consensus", "1",
                                 "--calibrate", "residual",
                                 "--multi_noise", args.multi_noise,
                                 "--multi_noise_fuse", args.multi_noise_fuse],

        # ---- Cross-paradigm guidance fusion (the proposed contribution) ----
        # Per-slice fuse the classifier-guided (CG; wins focal real tumors) and
        # classifier-free (CFG; wins diffuse/synthetic) anomaly maps. Requires a
        # CFG backbone (diffusion_num_classes>=3) + trained classifier.
        "fused": ["--n_consensus", "1",
                  "--fuse_guidance", args.fuse_guidance_mode],
        # Cross-paradigm fusion + residual calibration on both arms.
        "fused_calibrated": ["--n_consensus", "1",
                             "--fuse_guidance", args.fuse_guidance_mode,
                             "--calibrate", "residual"],
        # Confidence-adaptive fusion: per-image Gini-concentration weighting of
        # CG vs CFG (unsupervised paradigm selection). Should recover CFG on
        # diffuse/synthetic and CG on focal-real, unlike blind max/mean.
        "fused_adaptive": ["--n_consensus", "1",
                           "--fuse_guidance", "adaptive"],
        "fused_adaptive_calibrated": ["--n_consensus", "1",
                                      "--fuse_guidance", "adaptive",
                                      "--calibrate", "residual"],
        # HARD per-image paradigm selection (clean single-paradigm map => the
        # unsupervised Otsu threshold recovers the winning paradigm's operating
        # point). This is the primary proposed method.
        "fused_select": ["--n_consensus", "1",
                         "--fuse_guidance", "select"],
        # Same hard selection but ALSO dumps per-image candidate confidence
        # signals (Gini/neg-entropy/variance/kurtosis/top1%%/max) for CG & CFG +
        # each map's Otsu Dice -> select_signals.csv, for the offline selection-
        # signal ablation. Produces identical metrics.json to fused_select.
        "fused_select_sig": ["--n_consensus", "1",
                             "--fuse_guidance", "select",
                             "--dump_select_signals"],

        # ---- External baseline: AnoDDPM (Wyatt et al., CVPR-W 2022) ----
        # Unconditional stochastic reconstruction from partial Gaussian noise
        # (no classifier, no CFG). Reuses the SAME diffusion backbone; the
        # anomaly map is |input - reconstruction|. train_pipeline forces the
        # ancestral DDPM sampler internally for this config regardless of
        # --sampler (deterministic DDIM inversion would give an empty map).
        "anoddpm": ["--guidance_source", "unguided", "--n_consensus", "1"],

        # ---- External baseline: AutoDDPM (Bercea et al., 2023) ----
        # "Mask, Stitch, and Re-Sample". Unconditional reconstruction (as
        # AnoDDPM) + automatic anomaly masking + stitching the healthy
        # reconstruction into the masked region + a masked RePaint re-sampling
        # harmonisation pass. Reuses the SAME diffusion backbone (no retrain,
        # no classifier/CFG); the anomaly map is |input - harmonised|. Pinning
        # the healthy region during harmonisation suppresses the global
        # reconstruction-error false positives that inflate a plain AnoDDPM map.
        "autoddpm": ["--guidance_source", "autoddpm", "--n_consensus", "1"],
    }
    return cfgs


def run_one(args, tag, extra_flags):
    cmd = [
        args.python, os.path.join("scripts", "train_pipeline.py"),
        "--dataset", args.dataset,
        "--run_name", args.run_name,
        "--eval_tag", tag,
        "--image_size", str(args.image_size),
        "--num_channels", str(args.num_channels),
        "--eval_samples", str(args.eval_samples),
        "--eval_stride", str(args.eval_stride),
        "--save_panels", str(args.save_panels),
        "--classifier_scale", str(args.classifier_scale),
        "--noise_level", str(args.noise_level),
        "--num_workers", "0",
        # Forwarded to every config: must match the loaded checkpoint (3 for a
        # CFG-trained backbone). cfg_scale is harmless for non-cfg configs.
        "--diffusion_num_classes", str(args.diffusion_num_classes),
        "--cfg_scale", str(args.cfg_scale),
        "--skip_diffusion", "--skip_classifier",
    ]
    if args.data_dir:
        cmd += ["--data_dir", args.data_dir]
    # Eval-wide sampler + anomaly-map postprocessing (applied to every config so
    # the whole grid is compared under the same, paper-matching protocol).
    cmd += ["--sampler", args.sampler, "--ddim_eta", str(args.ddim_eta),
            "--map_norm", args.map_norm, "--map_pct", str(args.map_pct),
            "--map_smooth", str(args.map_smooth),
            "--brain_erode", str(args.brain_erode),
            "--eval_split", args.eval_split]
    if args.use_benchmark_protocol:
        cmd += ["--use_benchmark_protocol"]
    else:
        cmd += ["--no-use_benchmark_protocol"]
    if args.eval_real_pathology:
        cmd += ["--eval_real_pathology"]
    if getattr(args, "eval_samples_cap", 0):
        cmd += ["--eval_samples_cap", str(int(args.eval_samples_cap))]
    if args.lesion_area_max > 0:
        cmd += ["--lesion_area_min", str(args.lesion_area_min),
                "--lesion_area_max", str(args.lesion_area_max),
                "--per_patient_cap", str(args.per_patient_cap)]
    if args.brain_mask:
        cmd += ["--brain_mask"]
    cmd += extra_flags
    print("\n" + "=" * 80)
    print(f"[ablation] {tag}: {' '.join(extra_flags)}")
    print("=" * 80)
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)

    metrics_path = os.path.join(PROJECT_ROOT, "results", args.run_name,
                                f"eval_{tag}", "metrics.json")
    with open(metrics_path, encoding="utf-8") as f:
        return json.load(f)["summary"]


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_name", default="run_{dataset}",
                   help="Template for the existing results/<run_name>/ with trained "
                        "ckpts. A '{dataset}' placeholder is filled per dataset "
                        "(e.g. 'run_{dataset}' -> run_brats, run_chexpert, ...).")
    p.add_argument("--dataset", nargs="+",
                   default=["brats", "chexpert", "lidc", "spider"],
                   choices=sorted(tp.DATASETS.keys()),
                   help="One or more datasets to run the grid over "
                        "(default: brats chexpert lidc spider).")
    p.add_argument("--data_dir", default=None)
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--num_channels", type=int, default=128)
    p.add_argument("--eval_samples", type=int, default=200)
    p.add_argument("--eval_stride", type=int, default=1,
                   help="Evaluate every Nth slice to spread samples across patients. "
                        "Overridden by --use_benchmark_protocol per dataset.")
    p.add_argument("--save_panels", type=int, default=20)
    p.add_argument("--classifier_scale", type=float, default=100.0)
    p.add_argument("--noise_level", type=int, default=500)
    p.add_argument("--classifier_dropout", type=float, default=0.1)
    p.add_argument("--mc_samples", type=int, default=8)
    p.add_argument("--n_consensus", type=int, default=5)
    p.add_argument("--consensus_noise_jitter", type=float, default=0.1)
    p.add_argument("--dino_probe_steps", type=int, default=1000)
    p.add_argument("--configs", nargs="+", default=None,
                   help="Subset of named configs to run "
                        "(baseline uncertainty dino both_guides consensus all).")
    p.add_argument("--no_dino", action="store_true",
                   help="Skip DINO configs (e.g. no internet to fetch the backbone).")
    p.add_argument("--noise_levels", type=int, nargs="+", default=None,
                   help="Optional noise-level sweep on the BASELINE config.")
    # eval-wide sampler + postprocessing (forwarded to every config)
    p.add_argument("--sampler", choices=["ddpm", "ddim"], default="ddim",
                   help="'ddim' = paper-style deterministic encode/decode (cleaner "
                        "maps, higher Dice). Applied to all configs in the grid.")
    p.add_argument("--ddim_eta", type=float, default=0.0)
    p.add_argument("--brain_mask", action="store_true",
                   help="Mask the anomaly map to the brain (kills background FPs).")
    p.add_argument("--brain_erode", type=int, default=0)
    p.add_argument("--map_smooth", type=int, default=0,
                   help="Median-filter window for the anomaly map (0=off).")
    p.add_argument("--map_norm", choices=["minmax", "percentile"], default="minmax")
    p.add_argument("--map_pct", type=float, default=99.0)
    # leak-free protocol + new methods (forwarded to every config)
    p.add_argument("--eval_split", choices=["val", "test"], default="test",
                   help="Tune on 'val'; use 'test' only for the final number.")
    p.add_argument("--multi_noise", default="250,500,750",
                   help="Noise levels fused by the 'multinoise'/'calib_multinoise' "
                        "configs.")
    p.add_argument("--multi_noise_fuse", choices=["max", "mean"], default="max")
    p.add_argument("--fuse_guidance_mode", choices=["max", "mean"], default="max",
                   help="Per-pixel fusion op for the 'fused'/'fused_calibrated' "
                        "cross-paradigm (CG+CFG) configs.")
    # small-lesion-targeted sampling (forwarded to every config)
    p.add_argument("--lesion_area_min", type=int, default=0,
                   help="Only evaluate slices with GT lesion area >= this (px).")
    p.add_argument("--lesion_area_max", type=int, default=0,
                   help="Only evaluate slices with GT lesion area <= this (px). "
                        "0 disables (use --eval_stride).")
    p.add_argument("--per_patient_cap", type=int, default=1,
                   help="Max in-range slices per patient when area-filtering.")
    # Direction B (classifier-free guidance arm)
    p.add_argument("--diffusion_num_classes", type=int, default=2,
                   help="Class-embedding size of the diffusion checkpoint: 2 = "
                        "legacy, 3 = CFG-trained (healthy/diseased/null). Must "
                        "match the checkpoint for ALL configs in the grid.")
    p.add_argument("--cfg_scale", type=float, default=3.0,
                   help="Classifier-free guidance strength for the cfg/cfg_calibrated "
                        "configs.")
    p.add_argument("--benchmark", action="store_true",
                   help="Run paper 2x2 grid only: baseline, calibrated, cfg, cfg_calibrated.")
    p.add_argument("--use_benchmark_protocol", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="Apply per-dataset eval defaults (brain_mask, stride, etc.).")
    p.add_argument("--eval_real_pathology", action="store_true",
                   help="CheXpert: supplementary image-level detection eval.")
    p.add_argument("--python", default=sys.executable)
    return p


def main():
    args = build_parser().parse_args()

    datasets = args.dataset if isinstance(args.dataset, list) else [args.dataset]
    template = args.run_name
    if len(datasets) > 1 and "{dataset}" not in template:
        p.error("--run_name must contain a '{dataset}' placeholder when running "
                "multiple datasets, e.g. --run_name 'run_{dataset}'.")

    for dataset in datasets:
        run_name = template.format(dataset=dataset)
        print("\n" + "#" * 80)
        print(f"[ablation] dataset={dataset}  run_name={run_name}")
        print("#" * 80)
        run_dataset(args, dataset, run_name)


def run_dataset(base_args, dataset, run_name):
    # Per-dataset copy so benchmark-protocol overrides don't leak across datasets.
    args = copy.copy(base_args)
    args.dataset = dataset
    args.run_name = run_name
    if args.data_dir:
        args.data_dir = tp.normalize_data_dir(dataset, args.data_dir)
    tp.apply_dataset_benchmark_defaults(args)

    cfgs = base_configs(args)
    if args.benchmark:
        selected = list(tp.BENCHMARK_GRID_CONFIGS)
    elif args.configs:
        selected = args.configs
    else:
        # Default benchmark: DINO self-supervised guidance + multi-mask consensus.
        selected = ["dino", "consensus"]
    if args.no_dino:
        selected = [c for c in selected if c not in ("dino", "both_guides")
                    and c != "all"]

    cfg_needs_null_token = any(
        c in selected for c in ("cfg", "cfg_calibrated", "cfg_consensus",
                                "cfg_calib_multinoise", "fused", "fused_calibrated",
                                "fused_adaptive", "fused_adaptive_calibrated",
                                "fused_select", "fused_select_sig"))
    if cfg_needs_null_token and args.diffusion_num_classes < 3:
        print(f"[info] cfg arm(s) selected -> diffusion_num_classes "
              f"{args.diffusion_num_classes} -> 3 (CFG backbone required)")
        args.diffusion_num_classes = 3

    results = {}
    for name in selected:
        if name not in cfgs:
            print(f"[skip] unknown config '{name}'")
            continue
        results[name] = run_one(args, name, cfgs[name])

    # optional noise-level sweep on the baseline (run_one bakes args.noise_level
    # into the command, so we temporarily override it per sweep point).
    if args.noise_levels:
        saved = args.noise_level
        for nl in args.noise_levels:
            args.noise_level = nl
            results[f"baseline_nl{nl}"] = run_one(
                args, f"baseline_nl{nl}",
                ["--guidance_source", "classifier", "--n_consensus", "1"])
        args.noise_level = saved

    # ---- collate (patient-level mean+/-std are the headline, reviewer-safe
    # numbers; slice-level means kept for continuity) ----
    cols = ["patient_dice_mean", "patient_dice_std",
            "patient_best_dice_mean", "patient_auroc_brain_mean",
            "patient_auprc_brain_mean", "patient_auroc_mean", "patient_auprc_mean",
            "n_patients", "mean_dice", "mean_best_dice",
            "mean_pixel_auroc", "mean_auprc"]
    int_cols = {"n_patients"}

    def csv_cell(c, v):
        if v is None:
            return ""
        return f"{int(v)}" if c in int_cols else f"{v:.4f}"

    out_csv = os.path.join(PROJECT_ROOT, "results", args.run_name, "ablations.csv")
    with open(out_csv, "w", encoding="utf-8") as f:
        f.write("config," + ",".join(cols) + "\n")
        for name, s in results.items():
            f.write(name + "," + ",".join(csv_cell(c, s.get(c)) for c in cols) + "\n")

    # ---- pretty Markdown table ----
    def fmt(v, nd=3):
        return "-" if v is None else f"{v:.{nd}f}"

    split = next((s.get("eval_split") for s in results.values()), args.eval_split)
    print("\n\n# Ablation results (run=%s, split=%s, %d eval samples)\n" %
          (args.run_name, split, args.eval_samples))
    print("Patient-level mean +/- std. AUROC/AUPRC are brain-restricted "
          "(region-consistent with Dice); 'AUROC(full)' scores the whole slice.\n")
    header = ("| config | Dice (pt) | bestDice (pt) | AUROC (pt) | AUPRC (pt) "
              "| AUROC(full) |")
    print(header)
    print("|" + "---|" * 6)
    for name, s in results.items():
        dice_pt = (f"{fmt(s.get('patient_dice_mean'))}+/-{fmt(s.get('patient_dice_std'))}"
                   if s.get("patient_dice_mean") is not None else "-")
        print(f"| {name} | {dice_pt} | {fmt(s.get('patient_best_dice_mean'))} "
              f"| {fmt(s.get('patient_auroc_brain_mean'))} "
              f"| {fmt(s.get('patient_auprc_brain_mean'))} "
              f"| {fmt(s.get('patient_auroc_mean'))} |")
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
