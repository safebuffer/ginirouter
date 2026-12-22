"""
End-to-end medical anomaly-detection training pipeline (BraTS / SPIDER).

Phases:
  1. Train the conditional diffusion model on the healthy training split.
  2. Train the noised classifier (healthy vs synthetic anomaly).
  3. Evaluate on the held-out test split: reconstruct "healthy" versions of
     anomalous slices, build anomaly heatmaps, and compute pixel-level
     AUROC / Dice metrics.

Designed for small GPUs (e.g. 6 GB RTX 4050) and Apple Silicon (Metal):
  - CUDA when an NVIDIA GPU is present, otherwise Apple MPS, otherwise CPU
  - automatic mixed precision (fp16) on CUDA; fp32 on Metal
  - gradient checkpointing on CUDA; on macOS, checkpointing stays off and the
    effective batch stays 8 (the fastest measured M-series setting)
  - automatic micro-batch size probing to avoid device OOM
  - gradient accumulation to reach a target effective batch size

Everything is logged (console + pipeline.log + per-phase progress.csv +
config/env JSON + loss curves + per-sample eval panels + metrics).

Run directly:
    python scripts/train_pipeline.py --diffusion_steps 20000 --classifier_steps 8000
"""

import os
import sys
import json
import time
import types
import inspect
import logging
import argparse
import platform
from collections import deque
from datetime import datetime, timedelta

# --- make guided_diffusion importable & stub visdom (no server needed) ---
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

_visdom = types.ModuleType("visdom")


class _VisdomStub:
    def __init__(self, *a, **k):
        pass

    def __getattr__(self, _name):
        return lambda *a, **k: None


_visdom.Visdom = _VisdomStub
sys.modules["visdom"] = _visdom

import numpy as np
import torch as th
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from guided_diffusion import dist_util
from guided_diffusion.dataset_registry import (
    BENCHMARK_GRID_CONFIGS,
    DATASETS,
    DATASET_BENCHMARK_DEFAULTS,
    default_data_dir as _default_data_dir,
    get_dataset_class,
    normalize_data_dir,
    patient_id_from_stem,
)
from guided_diffusion.resample import UniformSampler
from guided_diffusion.script_util import (
    model_and_diffusion_defaults,
    classifier_and_diffusion_defaults,
    create_model_and_diffusion,
    create_classifier_and_diffusion,
    dataset_in_channels,
)
from guided_diffusion.guidance import make_guidance_fn


# ===========================================================================
# Dataset selection (see guided_diffusion/dataset_registry.py)
# ===========================================================================


def default_data_dir(name):
    return _default_data_dir(PROJECT_ROOT, name)


def apply_dataset_benchmark_defaults(args):
    """Apply per-dataset eval protocol knobs (brain mask, stride, DDIM, n)."""
    if not getattr(args, "use_benchmark_protocol", True):
        return
    cfg = DATASET_BENCHMARK_DEFAULTS.get(args.dataset)
    if not cfg:
        return
    args.brain_mask = bool(cfg.get("brain_mask", args.brain_mask))
    args.eval_stride = int(cfg.get("eval_stride", args.eval_stride))
    args.sampler = cfg.get("sampler", args.sampler)
    if "eval_samples" in cfg:
        args.eval_samples = int(cfg["eval_samples"])
    # Optional speed cap for VAL sweeps: applied AFTER the protocol default so a
    # ranking sweep can evaluate fewer patients without disabling the rest of the
    # benchmark protocol (brain_mask/stride/sampler). 0 = no cap.
    cap = int(getattr(args, "eval_samples_cap", 0) or 0)
    if cap > 0:
        cur = args.eval_samples if args.eval_samples and args.eval_samples > 0 else cap
        args.eval_samples = min(cur, cap)


def make_eval_dataset(args, eval_split):
    """Build the held-out dataset for localization (or detection) eval."""
    cls = get_dataset_class(args.dataset)
    kwargs = dict(
        test_flag=True,
        image_size=args.image_size,
        split=eval_split,
    )
    if args.dataset == "chexpert" and getattr(args, "eval_real_pathology", False):
        kwargs["eval_real_pathology"] = True
    # Pass only kwargs the loader accepts, but NEVER silently drop `split`:
    # falling back to the default split during a VAL sweep would evaluate on
    # TEST (test-set tuning -- a fatal leak). Fail loudly if it can't be honored.
    params = inspect.signature(cls.__init__).parameters
    accepts_var_kw = any(p.kind == p.VAR_KEYWORD for p in params.values())
    if "split" not in params and not accepts_var_kw:
        raise TypeError(
            f"{cls.__name__} does not accept a `split` argument; cannot honor "
            f"eval_split={eval_split!r} without risking a val/test leak.")
    kwargs = {k: v for k, v in kwargs.items() if k in params or accepts_var_kw}
    return cls(args.data_dir, **kwargs)


# ===========================================================================
# Logging helpers
# ===========================================================================

def setup_logging(run_dir):
    log_path = os.path.join(run_dir, "pipeline.log")
    logger = logging.getLogger("pipeline")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(levelname)-7s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    return logger


def human_time(seconds):
    if seconds < 0 or seconds != seconds:  # nan guard
        return "?"
    return str(timedelta(seconds=int(seconds)))


def gpu_mem_str():
    kind = dist_util.accelerator()
    if kind == "cpu":
        return "cpu"
    alloc = dist_util.memory_allocated_gb()
    reserved = dist_util.memory_reserved_gb()
    peak = dist_util.max_memory_allocated_gb()
    return f"{kind} alloc={alloc:.2f}G reserved={reserved:.2f}G peak={peak:.2f}G"


def capture_env(args):
    env = {
        "timestamp": datetime.now().isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": th.__version__,
        "accelerator": dist_util.accelerator(),
        "cuda_available": th.cuda.is_available(),
        "mps_available": bool(
            getattr(getattr(th, "backends", None), "mps", None)
            and th.backends.mps.is_available()
        ),
        "args": vars(args),
        "cpu_count": os.cpu_count(),
    }
    kind = dist_util.accelerator()
    if kind == "cuda":
        props = th.cuda.get_device_properties(0)
        env.update({
            "gpu_name": props.name,
            "gpu_total_mem_GB": round(props.total_memory / 1e9, 2),
            "gpu_capability": f"{props.major}.{props.minor}",
            "cudnn": th.backends.cudnn.version(),
        })
    elif kind == "mps":
        env.update({
            "gpu_name": dist_util.device_name(),
            "gpu_total_mem_GB": round(dist_util.device_total_memory_gb(), 2),
        })
    return env


# ===========================================================================
# Metrics (numpy-only, no sklearn dependency)
# ===========================================================================

def pixel_auroc(scores, labels):
    """Rank-based (Mann-Whitney) AUROC. scores: float array, labels: {0,1}."""
    scores = scores.ravel().astype(np.float64)
    labels = labels.ravel().astype(np.int32)
    n_pos = int(labels.sum())
    n_neg = labels.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = scores.argsort()
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, scores.size + 1)
    # average ranks for ties
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    cum = np.cumsum(counts)
    avg_rank_per_val = (cum - (counts - 1) / 2.0)
    ranks = avg_rank_per_val[inv]
    auc = (ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def otsu_threshold(img, mask=None):
    """Otsu threshold on a float image normalized to [0,1].

    When ``mask`` is given, the histogram is built from masked pixels only. This
    is important for anomaly maps that have been brain-masked: the large block of
    exact-zero background pixels otherwise dominates the histogram and drags the
    Otsu split toward ~0, which makes the threshold flag the entire brain as
    anomalous (over-prediction -> near-zero Dice). Restricting Otsu to brain
    pixels fixes that failure mode (it was the cause of the consensus Dice ~0 bug
    and also helps the more diffuse maps).
    """
    vals = img[mask] if mask is not None else img.ravel()
    if vals.size == 0:
        return 0.5
    hist, edges = np.histogram(vals.ravel(), bins=256, range=(0.0, 1.0))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 0.5
    prob = hist / total
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * (np.arange(256) + 0.5) / 256.0)
    mu_t = mu[-1]
    denom = omega * (1 - omega)
    denom[denom == 0] = 1e-12
    sigma_b2 = (mu_t * omega - mu) ** 2 / denom
    idx = int(np.nanargmax(sigma_b2))
    return (idx + 0.5) / 256.0


def dice_score(pred_mask, gt_mask):
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    denom = pred.sum() + gt.sum()
    if denom == 0:
        return 1.0 if inter == 0 else 0.0
    return float(2.0 * inter / denom)


def pixel_auprc(scores, labels):
    """Average precision (area under precision-recall curve).

    BraTS lesions are tiny relative to the brain, so AUPRC is a far more
    discriminative metric than AUROC under heavy class imbalance. Uses sklearn
    when available, otherwise a numpy step-wise AP.
    """
    labels = labels.ravel().astype(np.int32)
    scores = scores.ravel().astype(np.float64)
    n_pos = int(labels.sum())
    if n_pos == 0 or n_pos == labels.size:
        return float("nan")
    try:
        from sklearn.metrics import average_precision_score
        return float(average_precision_score(labels, scores))
    except Exception:
        order = np.argsort(-scores)
        ls = labels[order]
        tp = np.cumsum(ls)
        fp = np.cumsum(1 - ls)
        precision = tp / np.maximum(tp + fp, 1)
        recall = tp / n_pos
        recall_prev = np.concatenate([[0.0], recall[:-1]])
        return float(np.sum((recall - recall_prev) * precision))


def best_dice(scores, labels, n_thr=64):
    """Best Dice obtained by sweeping the anomaly-map threshold.

    Reports the upper bound a fixed-threshold scheme (e.g. Otsu) approximates,
    decoupling map quality from threshold choice.
    """
    labels = labels.astype(np.int32)
    if labels.sum() == 0:
        return float("nan")
    s = scores.ravel()
    qs = np.linspace(0.0, 1.0, n_thr + 2)[1:-1]
    thrs = np.unique(np.quantile(s, qs))
    best = 0.0
    for thr in thrs:
        d = dice_score((scores >= thr).astype(np.int32), labels)
        if d > best:
            best = d
    return float(best)


def map_concentration(m, mask=None):
    """Gini concentration of an anomaly map in [0,1].

    A localisation-useful map puts most of its mass in a few pixels (high Gini);
    a diffuse / noisy map spreads mass evenly (low Gini). Used as an unsupervised,
    per-image reliability proxy for confidence-adaptive cross-paradigm fusion:
    the paradigm whose map is more concentrated is trusted more for that image.
    """
    x = m[mask] if mask is not None else m.ravel()
    x = np.sort(np.clip(x.astype(np.float64), 0.0, None))
    n = x.size
    s = x.sum()
    if n == 0 or s <= 1e-12:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((np.sum((2 * idx - n - 1) * x)) / (n * s))


def map_confidence_signals(m, mask=None):
    """Candidate unsupervised per-image "confidence / peakedness" signals for a
    normalised anomaly map, used ONLY to ablate the Gini router's selection
    signal offline. All are oriented so that a LARGER value == a more peaky /
    trustworthy localiser (entropy is returned negated). Returns a dict.
    """
    x = (m[mask] if mask is not None else m.ravel()).astype(np.float64)
    n = x.size
    out = {"gini": 0.0, "neg_entropy": 0.0, "variance": 0.0,
           "kurtosis": 0.0, "top1pct_mass": 0.0, "max": 0.0}
    if n == 0:
        return out
    s = x.sum()
    out["gini"] = map_concentration(m, mask)
    out["variance"] = float(x.var())
    out["max"] = float(x.max())
    # Shannon entropy of the mass distribution (returned negated: peaky => high).
    if s > 1e-12:
        p = x / s
        p = p[p > 0]
        out["neg_entropy"] = float(-(-(p * np.log(p)).sum()))
    # excess kurtosis (peakedness of the intensity distribution)
    mu, sd = x.mean(), x.std()
    if sd > 1e-9:
        out["kurtosis"] = float(((x - mu) ** 4).mean() / (sd ** 4) - 3.0)
    # fraction of total mass held by the top 1% brightest pixels
    if s > 1e-12:
        k = max(1, int(round(0.01 * n)))
        out["top1pct_mass"] = float(np.sort(x)[-k:].sum() / s)
    return out


def normalize01(arr):
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-8:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


SAMPLE_DUMP_SUBDIRS = ("input", "reconstruction", "anomaly_map", "ground_truth", "arrays")


def dump_sample_io(out_root, name, org_np, rec_np, anomaly_n, gt, extra=None):
    """Write one evaluated slice as separate input/output images + raw arrays.

    Complements the 4-panel figure: each stage is saved standalone (greyscale
    input and reconstruction per modality channel, 'hot' anomaly heat map,
    binary GT) plus a float ``.npz`` so the maps can be re-analysed without
    re-running the sampler. Purely additive - never touches the metrics.
    """
    for sub in SAMPLE_DUMP_SUBDIRS:
        os.makedirs(os.path.join(out_root, sub), exist_ok=True)

    n_ch = org_np.shape[0]
    for c in range(n_ch):
        suffix = f"_c{c}" if n_ch > 1 else ""
        plt.imsave(os.path.join(out_root, "input", f"{name}{suffix}.png"),
                   normalize01(org_np[c]), cmap="gray")
        plt.imsave(os.path.join(out_root, "reconstruction", f"{name}{suffix}.png"),
                   normalize01(rec_np[c]), cmap="gray")
    plt.imsave(os.path.join(out_root, "anomaly_map", f"{name}.png"),
               anomaly_n, cmap="hot", vmin=0.0, vmax=1.0)
    plt.imsave(os.path.join(out_root, "ground_truth", f"{name}.png"),
               gt.astype(np.float32), cmap="gray", vmin=0.0, vmax=1.0)

    arrays = dict(input=org_np.astype(np.float32),
                  reconstruction=rec_np.astype(np.float32),
                  anomaly_map=anomaly_n.astype(np.float32),
                  ground_truth=gt.astype(np.uint8))
    for k, v in (extra or {}).items():
        if v is not None:
            arrays[k] = np.asarray(v, dtype=np.float32)
    np.savez_compressed(os.path.join(out_root, "arrays", f"{name}.npz"), **arrays)


def brain_mask_from_input(org_np, erode=0):
    """Boolean brain mask from the input modalities (background is 0).

    A pixel is "brain" if any modality is non-zero. Optionally erode the mask by
    ``erode`` pixels to suppress the brain-border reconstruction artifacts that
    Wolleb et al. explicitly note dominate the false positives near the skull.
    """
    mask = (np.abs(org_np).sum(axis=0) > 1e-6)
    if erode and erode > 0:
        try:
            from scipy.ndimage import binary_erosion
            mask = binary_erosion(mask, iterations=int(erode), border_value=0)
        except Exception:
            pass
    return mask


def postprocess_anomaly_map(raw, org_np, brain_mask=False, brain_erode=0,
                            smooth=0, norm="minmax", pct=99.0):
    """Turn a raw (unnormalised) anomaly map into a clean [0,1] score map.

    Steps (each optional, controlled by flags):
      * brain masking  - zero out non-brain pixels (and an eroded border) so
        skull/background differences cannot create false positives.
      * smoothing      - median filter to remove single-pixel speckle that
        otherwise survives Otsu thresholding and tanks Dice.
      * normalisation  - 'percentile' clips to the p-th percentile *inside the
        brain* before scaling, so a lone bright artifact pixel no longer
        compresses the lesion signal toward zero (the failure mode of global
        min-max). 'minmax' reproduces the original behaviour.
    """
    m = raw.astype(np.float64)
    mask = None
    if brain_mask:
        mask = brain_mask_from_input(org_np, erode=brain_erode)
        m = m * mask

    if smooth and smooth > 0:
        try:
            from scipy.ndimage import median_filter
            m = median_filter(m, size=int(smooth))
        except Exception:
            pass
        if mask is not None:
            m = m * mask

    if norm == "percentile":
        region = m[mask] if mask is not None else m.ravel()
        region = region[region > 0]
        hi = float(np.percentile(region, pct)) if region.size else float(m.max())
        if hi <= 1e-8:
            return np.zeros_like(m)
        m = np.clip(m / hi, 0.0, 1.0)
        return m
    return normalize01(m)


# ===========================================================================
# Auto micro-batch probing
# ===========================================================================

def probe_microbatch(step_fn, candidates, log, mem_ceiling_gb=0.0):
    """
    Return the largest micro-batch that (a) does not OOM and (b) keeps peak
    GPU memory under `mem_ceiling_gb`.

    The ceiling matters on Windows/WDDM where CUDA does NOT raise OOM but
    silently spills into shared system RAM, which is ~10x slower. We therefore
    reject batch sizes whose measured peak exceeds the physical-VRAM ceiling so
    training stays in fast device memory.
    """
    best_fallback = None
    for mb in candidates:
        try:
            dist_util.empty_cache()
            dist_util.reset_peak_memory()
            step_fn(mb)
            peak = dist_util.max_memory_allocated_gb()
            dist_util.empty_cache()
            if mem_ceiling_gb and peak > mem_ceiling_gb:
                log.warning("  probe micro-batch=%d  peak %.2f GB > ceiling %.2f GB "
                            "(would spill to shared RAM) -> backing off", mb, peak, mem_ceiling_gb)
                if best_fallback is None:
                    best_fallback = (mb, peak)
                continue
            log.info("  probe micro-batch=%d  OK  (peak %.2f GB, ceiling %.2f GB)",
                     mb, peak, mem_ceiling_gb)
            return mb
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                log.warning("  probe micro-batch=%d  OOM -> backing off", mb)
                dist_util.empty_cache()
                continue
            raise
    if best_fallback is not None:
        log.warning("  no micro-batch fit under the VRAM ceiling; using %d "
                    "(peak %.2f GB, expect some slowdown)", best_fallback[0], best_fallback[1])
        return best_fallback[0]
    raise RuntimeError("Even micro-batch=1 runs out of memory; reduce image_size or num_channels.")


# ===========================================================================
# Loss-curve plotting
# ===========================================================================

def rotate_checkpoints(ckpt_dir, prefix, keep_last):
    """Keep only the most recent `keep_last` numbered checkpoints matching prefix."""
    import glob
    files = sorted(glob.glob(os.path.join(ckpt_dir, f"{prefix}_[0-9]*.pt")))
    for old in files[:-keep_last] if keep_last > 0 else []:
        try:
            os.remove(old)
        except OSError:
            pass


def plot_curve(steps, values, out_path, title, ylabel="loss"):
    if not steps:
        return
    plt.figure(figsize=(9, 4))
    plt.plot(steps, values, lw=1.0)
    if len(values) > 20:
        k = max(1, len(values) // 50)
        sm = np.convolve(values, np.ones(k) / k, mode="valid")
        plt.plot(steps[len(steps) - len(sm):], sm, lw=2.0, label=f"smoothed(k={k})")
        plt.legend()
    plt.xlabel("step")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=110)
    plt.close()


# ===========================================================================
# Phase 1: diffusion training
# ===========================================================================

def train_diffusion(args, run_dir, log):
    phase_dir = os.path.join(run_dir, "diffusion")
    ckpt_dir = os.path.join(phase_dir, "ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)
    device = dist_util.dev()

    log.info("=" * 70)
    log.info("PHASE 1/3 - Diffusion model training")
    log.info("=" * 70)

    cfg_train = getattr(args, "cfg_train", False)
    if cfg_train and args.diffusion_num_classes < 3:
        raise ValueError(
            "--cfg_train requires --diffusion_num_classes >= 3 "
            "(0=healthy, 1=diseased, 2=null); got "
            f"{args.diffusion_num_classes}. The null token must be distinct from "
            "the real class labels.")
    diffusion_num_classes = args.diffusion_num_classes if cfg_train else None
    defaults = model_and_diffusion_defaults()
    defaults.update(
        image_size=args.image_size,
        num_channels=args.num_channels,
        num_res_blocks=2,
        learn_sigma=True,
        class_cond=True,
        use_checkpoint=args.use_checkpoint,
        use_fp16=False,                  # we use autocast instead of the custom fp16 path
        attention_resolutions="16",
        diffusion_steps=1000,
        noise_schedule="linear",
        dataset=args.dataset,
        num_classes=diffusion_num_classes,
    )
    model, diffusion = create_model_and_diffusion(**defaults)
    model.to(device)
    schedule = UniformSampler(diffusion, diffusion.num_timesteps)

    n_params = sum(p.numel() for p in model.parameters())
    log.info("Diffusion UNet params: %.1fM | checkpointing=%s",
             n_params / 1e6, args.use_checkpoint)

    ds = get_dataset_class(args.dataset)(
        args.data_dir, test_flag=False, mode="diffusion",
        image_size=args.image_size, include_anomalous=cfg_train)
    if cfg_train:
        null_idx = args.diffusion_num_classes - 1
        log.info("CFG diffusion training: %d slices (healthy+diseased), "
                 "num_classes=%d (null=%d), label_dropout=%.2f",
                 len(ds), args.diffusion_num_classes, null_idx, args.cfg_label_dropout)
    else:
        log.info("Healthy training slices: %d", len(ds))

    opt = th.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    scaler = dist_util.grad_scaler()
    use_amp = dist_util.use_amp()

    # EMA of parameters (kept on GPU; same size as model)
    ema = [p.detach().clone() for p in model.parameters()]
    ema_rate = args.ema_rate

    def make_loader(batch_size):
        return DataLoader(
            ds, batch_size=batch_size, shuffle=True,
            num_workers=args.num_workers, drop_last=True,
            pin_memory=dist_util.pin_memory(), persistent_workers=args.num_workers > 0,
        )

    def one_train_step(images, labels):
        """Single forward/backward (no optimizer step). Returns scalar loss."""
        images = images.to(device, non_blocking=dist_util.non_blocking_copies())
        labels = labels.to(device, non_blocking=dist_util.non_blocking_copies())
        t, _ = schedule.sample(images.shape[0], device)
        with dist_util.autocast(enabled=use_amp):
            losses, _ = diffusion.training_losses(model, images, t, model_kwargs={"y": labels})
            loss = losses["loss"].mean()
        return loss

    # ---- probe micro-batch with synthetic data ----
    def probe_step(mb):
        model.train()
        opt.zero_grad(set_to_none=True)
        imgs = th.randn(mb, dataset_in_channels(args.dataset), args.image_size, args.image_size)
        lbls = th.zeros(mb, dtype=th.long)
        loss = one_train_step(imgs, lbls)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

    log.info("Probing safe micro-batch size (VRAM ceiling %.2f GB) ...", args.mem_ceiling_gb)
    micro_bs = probe_microbatch(probe_step, args.probe_batches, log, args.mem_ceiling_gb)
    accum = max(1, args.effective_batch // micro_bs)
    log.info("Using micro-batch=%d, grad-accum=%d -> effective batch=%d",
             micro_bs, accum, micro_bs * accum)

    # ---- resume ----
    start_step = 0
    latest = os.path.join(ckpt_dir, "diffusion_latest.pt")
    if args.resume and os.path.exists(latest):
        ck = th.load(latest, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        ema = [e.to(device) for e in ck["ema"]]
        start_step = ck["step"]
        log.info("Resumed diffusion from step %d", start_step)

    loader = make_loader(micro_bs)
    data_iter = iter(loader)

    csv_path = os.path.join(phase_dir, "progress.csv")
    if start_step == 0 or not os.path.exists(csv_path):
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("step,loss,loss_ema,it_per_s,eta_s,gpu_peak_GB\n")

    total = args.diffusion_steps
    step_times = deque(maxlen=50)
    loss_hist_steps, loss_hist_vals = [], []
    loss_ema = None
    model.train()
    log.info("Training for %d optimizer steps (start=%d)", total, start_step)
    run_start = time.time()

    step = start_step
    while step < total:
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(accum):
            try:
                images, cond, _, _, _ = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                images, cond, _, _, _ = next(data_iter)
            labels = cond["y"].long()
            if cfg_train and args.cfg_label_dropout > 0:
                # Replace a fraction of class labels with the null token so the
                # model also learns the unconditional score (classifier-free guidance).
                null_idx = args.diffusion_num_classes - 1
                drop = th.rand(labels.shape[0]) < args.cfg_label_dropout
                labels = labels.clone()
                labels[drop] = null_idx
            loss = one_train_step(images, labels) / accum
            scaler.scale(loss).backward()
            accum_loss += loss.item() * accum
        scaler.unscale_(opt)
        th.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        # EMA update
        with th.no_grad():
            for e, p in zip(ema, model.parameters()):
                e.mul_(ema_rate).add_(p.detach(), alpha=1 - ema_rate)

        step += 1
        avg_loss = accum_loss / accum
        loss_ema = avg_loss if loss_ema is None else 0.98 * loss_ema + 0.02 * avg_loss
        step_times.append(time.time() - t0)

        if step % args.log_interval == 0 or step == start_step + 1:
            it_s = 1.0 / (np.mean(step_times) + 1e-9)
            eta = (total - step) / it_s
            peak = dist_util.max_memory_allocated_gb()
            log.info(
                "[diff %d/%d] loss=%.4f ema=%.4f | %.2f it/s | ETA %s | %s",
                step, total, avg_loss, loss_ema, it_s, human_time(eta), gpu_mem_str(),
            )
            with open(csv_path, "a", encoding="utf-8") as f:
                f.write(f"{step},{avg_loss:.6f},{loss_ema:.6f},{it_s:.4f},{eta:.1f},{peak:.3f}\n")
            loss_hist_steps.append(step)
            loss_hist_vals.append(avg_loss)

        if step % args.save_interval == 0 or step == total:
            # full state (model+opt+ema) only in 'latest' for resume (overwritten)
            full = {"model": model.state_dict(), "opt": opt.state_dict(),
                    "ema": [e.cpu() for e in ema], "step": step, "config": defaults}
            th.save(full, latest)
            # lightweight EMA-only weights are what we use for sampling/eval
            ema_state = {k: v for k, v in zip(model.state_dict().keys(),
                                              [e.cpu() for e in ema])}
            th.save(ema_state, os.path.join(ckpt_dir, "diffusion_ema_latest.pt"))
            th.save(ema_state, os.path.join(ckpt_dir, f"diffusion_ema_{step:06d}.pt"))
            rotate_checkpoints(ckpt_dir, "diffusion_ema", args.keep_last)
            plot_curve(loss_hist_steps, loss_hist_vals,
                       os.path.join(phase_dir, "loss_curve.png"),
                       "Diffusion training loss")
            log.info("  checkpoint saved at step %d (latest + EMA snapshot)", step)

    log.info("Diffusion training done in %s", human_time(time.time() - run_start))
    # load EMA weights into model for downstream eval
    with th.no_grad():
        for p, e in zip(model.parameters(), ema):
            p.copy_(e.to(device))
    return model, diffusion, defaults


# ===========================================================================
# Phase 2: classifier training
# ===========================================================================

def train_classifier(args, run_dir, log):
    phase_dir = os.path.join(run_dir, "classifier")
    ckpt_dir = os.path.join(phase_dir, "ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)
    device = dist_util.dev()

    log.info("=" * 70)
    log.info("PHASE 2/3 - Noised classifier training")
    log.info("=" * 70)

    defaults = classifier_and_diffusion_defaults()
    defaults.update(
        image_size=args.image_size,
        classifier_depth=4,
        classifier_width=32,
        classifier_attention_resolutions="32,16,8",
        classifier_use_scale_shift_norm=True,
        classifier_resblock_updown=True,
        classifier_pool="attention",
        classifier_dropout=args.classifier_dropout,
        learn_sigma=True,
        diffusion_steps=1000,
        noise_schedule="linear",
        dataset=args.dataset,
    )
    clf, diffusion = create_classifier_and_diffusion(**defaults)
    clf.to(device)
    schedule = UniformSampler(diffusion, diffusion.num_timesteps)

    n_params = sum(p.numel() for p in clf.parameters())
    log.info("Classifier params: %.1fM", n_params / 1e6)

    ds = get_dataset_class(args.dataset)(args.data_dir, test_flag=False, mode="classifier", image_size=args.image_size)
    log.info("Classifier training slices (healthy+synthetic): %d", len(ds))

    opt = th.optim.AdamW(clf.parameters(), lr=args.lr, weight_decay=0.05)
    scaler = dist_util.grad_scaler()
    use_amp = dist_util.use_amp()

    def make_loader(batch_size):
        return DataLoader(
            ds, batch_size=batch_size, shuffle=True,
            num_workers=args.num_workers, drop_last=True,
            pin_memory=dist_util.pin_memory(), persistent_workers=args.num_workers > 0,
        )

    def forward_loss(images, labels):
        images = images.to(device, non_blocking=dist_util.non_blocking_copies())
        labels = labels.to(device, non_blocking=dist_util.non_blocking_copies())
        t, _ = schedule.sample(images.shape[0], device)
        noisy = diffusion.q_sample(images, t)
        with dist_util.autocast(enabled=use_amp):
            logits = clf(noisy, t)
            loss = F.cross_entropy(logits, labels)
        acc = (logits.argmax(1) == labels).float().mean().item()
        return loss, acc

    def probe_step(mb):
        clf.train()
        opt.zero_grad(set_to_none=True)
        imgs = th.randn(mb, dataset_in_channels(args.dataset), args.image_size, args.image_size)
        lbls = th.randint(0, 2, (mb,))
        loss, _ = forward_loss(imgs, lbls)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

    log.info("Probing safe micro-batch size (VRAM ceiling %.2f GB) ...", args.mem_ceiling_gb)
    micro_bs = probe_microbatch(probe_step, args.probe_batches, log, args.mem_ceiling_gb)
    accum = max(1, args.effective_batch // micro_bs)
    log.info("Using micro-batch=%d, grad-accum=%d -> effective batch=%d",
             micro_bs, accum, micro_bs * accum)

    start_step = 0
    latest = os.path.join(ckpt_dir, "classifier_latest.pt")
    if args.resume and os.path.exists(latest):
        ck = th.load(latest, map_location=device)
        clf.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = ck["step"]
        log.info("Resumed classifier from step %d", start_step)

    loader = make_loader(micro_bs)
    data_iter = iter(loader)

    csv_path = os.path.join(phase_dir, "progress.csv")
    if start_step == 0 or not os.path.exists(csv_path):
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("step,loss,acc,it_per_s,eta_s,gpu_peak_GB\n")

    total = args.classifier_steps
    step_times = deque(maxlen=50)
    hist_steps, hist_loss, hist_acc = [], [], []
    clf.train()
    run_start = time.time()
    step = start_step
    while step < total:
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        accum_loss, accum_acc = 0.0, 0.0
        for _ in range(accum):
            try:
                images, cond, _, _, _ = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                images, cond, _, _, _ = next(data_iter)
            labels = cond["y"].long()
            loss, acc = forward_loss(images, labels)
            loss = loss / accum
            scaler.scale(loss).backward()
            accum_loss += loss.item() * accum
            accum_acc += acc
        scaler.unscale_(opt)
        th.nn.utils.clip_grad_norm_(clf.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        avg_loss = accum_loss / accum
        avg_acc = accum_acc / accum
        step_times.append(time.time() - t0)

        if step % args.log_interval == 0 or step == start_step + 1:
            it_s = 1.0 / (np.mean(step_times) + 1e-9)
            eta = (total - step) / it_s
            peak = dist_util.max_memory_allocated_gb()
            log.info("[clf %d/%d] loss=%.4f acc=%.3f | %.2f it/s | ETA %s | %s",
                     step, total, avg_loss, avg_acc, it_s, human_time(eta), gpu_mem_str())
            with open(csv_path, "a", encoding="utf-8") as f:
                f.write(f"{step},{avg_loss:.6f},{avg_acc:.4f},{it_s:.4f},{eta:.1f},{peak:.3f}\n")
            hist_steps.append(step); hist_loss.append(avg_loss); hist_acc.append(avg_acc)

        if step % args.save_interval == 0 or step == total:
            ck = {"model": clf.state_dict(), "opt": opt.state_dict(),
                  "step": step, "config": defaults}
            th.save(ck, latest)
            th.save(ck, os.path.join(ckpt_dir, f"classifier_{step:06d}.pt"))
            rotate_checkpoints(ckpt_dir, "classifier", args.keep_last)
            plot_curve(hist_steps, hist_loss, os.path.join(phase_dir, "loss_curve.png"),
                       "Classifier loss")
            plot_curve(hist_steps, hist_acc, os.path.join(phase_dir, "acc_curve.png"),
                       "Classifier accuracy", ylabel="accuracy")
            log.info("  checkpoint saved at step %d", step)

    log.info("Classifier training done in %s", human_time(time.time() - run_start))
    return clf, diffusion


# ===========================================================================
# Phase 2.5: DINO-v2 self-supervised guidance probe (optional)
# ===========================================================================

def build_dino_guidance(args, run_dir, log):
    """Create a DinoGuidance and train its linear probe, or return None.

    Only runs when --guidance_source includes 'dino'. The frozen DINO-v2
    backbone is fetched via torch.hub; only the tiny linear probe (and optional
    1x1 adapter) is trained, so this phase is cheap relative to diffusion.
    """
    if args.guidance_source not in ("dino", "both"):
        return None

    from guided_diffusion.dino_guidance import DinoGuidance

    log.info("=" * 70)
    log.info("PHASE 2.5/3 - DINO-v2 self-supervised guidance probe")
    log.info("=" * 70)
    device = dist_util.dev()
    in_ch = dataset_in_channels(args.dataset)

    dino = DinoGuidance(
        in_channels=in_ch,
        dataset=args.dataset,
        model_name=args.dino_model,
        image_size=args.dino_image_size,
        learnable_adapter=args.dino_learnable_adapter,
        device=device,
    )
    log.info("DINO-v2 backbone '%s' loaded (feat_dim=%d, frozen)",
             args.dino_model, dino.feat_dim)

    ds = get_dataset_class(args.dataset)(args.data_dir, test_flag=False,
                                         mode="classifier", image_size=args.image_size)
    loader = DataLoader(ds, batch_size=max(2, min(16, args.effective_batch)),
                        shuffle=True, num_workers=args.num_workers, drop_last=True,
                        pin_memory=dist_util.pin_memory(), persistent_workers=args.num_workers > 0)
    probe_dir = os.path.join(run_dir, "dino")
    os.makedirs(probe_dir, exist_ok=True)
    probe_path = os.path.join(probe_dir, "dino_probe.pt")

    if args.resume and os.path.exists(probe_path):
        dino.load(probe_path, map_location=device)
        log.info("Resumed DINO probe from %s", probe_path)
    else:
        t0 = time.time()
        dino.fit_probe(loader, steps=args.dino_probe_steps, log=log)
        dino.save(probe_path)
        log.info("DINO probe trained in %s -> %s",
                 human_time(time.time() - t0), probe_path)
    return dino


# ===========================================================================
# Phase 3: evaluation / anomaly localisation
# ===========================================================================

def evaluate(args, run_dir, model, diffusion, classifier, log, dino_guide=None):
    tag = getattr(args, "eval_tag", "") or ""
    eval_dir = os.path.join(run_dir, f"eval_{tag}" if tag else "eval")
    panels_dir = os.path.join(eval_dir, "panels")
    os.makedirs(panels_dir, exist_ok=True)
    samples_dir = os.path.join(eval_dir, "samples")
    device = dist_util.dev()
    in_ch = dataset_in_channels(args.dataset)
    if args.guidance_source == "cfg" and args.diffusion_num_classes < 3:
        raise ValueError(
            "--guidance_source cfg requires a CFG-trained checkpoint and "
            "--diffusion_num_classes >= 3 (0=healthy, 1=diseased, 2=null); got "
            f"{args.diffusion_num_classes}.")
    fuse_guidance = getattr(args, "fuse_guidance", "none")
    if fuse_guidance != "none":
        if args.diffusion_num_classes < 3:
            raise ValueError(
                "--fuse_guidance requires a CFG-trained backbone "
                "(--diffusion_num_classes >= 3) to produce the classifier-free arm.")
        if classifier is None:
            raise ValueError(
                "--fuse_guidance requires a trained classifier for the "
                "classifier-guided arm (classifier is None).")

    log.info("=" * 70)
    log.info("PHASE 3/3 - Evaluation (anomaly localisation)")
    log.info("=" * 70)

    eval_split = getattr(args, "eval_split", "test")
    ds = make_eval_dataset(args, eval_split)
    n_eval = len(ds) if args.eval_samples <= 0 else min(args.eval_samples, len(ds))
    log.info("Eval split: %s | %s slices: %d | evaluating %d",
             eval_split.upper(), eval_split, len(ds), n_eval)

    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    model.eval()
    if classifier is not None:
        classifier.eval()

    # Optional small-lesion-targeted sampling. The stride sampler lands almost no
    # small lesions (one slice/patient near a fixed offset), so to test
    # size-dependent behaviour we pre-scan GT areas and keep only slices whose
    # lesion area (px) is in [lesion_area_min, lesion_area_max], at most
    # per_patient_cap (smallest first) per patient to preserve patient-level stats.
    area_min = int(getattr(args, "lesion_area_min", 0) or 0)
    area_max = int(getattr(args, "lesion_area_max", 0) or 0)
    selected_set = None
    if area_max > 0:
        cap = max(1, int(getattr(args, "per_patient_cap", 1) or 1))
        log.info("Small-lesion sampling: scanning %d slices for GT area in [%d, %d] (<=%d/patient)",
                 len(ds), area_min, area_max, cap)
        per_patient = {}
        for j, b in enumerate(loader):
            area = int((b[3][0, 0].cpu().numpy() > 0.5).sum())
            if area < area_min or area > area_max:
                continue
            pat = patient_id_from_stem(b[4][0], args.dataset)
            per_patient.setdefault(pat, []).append((area, j))
        chosen = [j for lst in per_patient.values() for _, j in sorted(lst)[:cap]]
        if chosen:
            selected_set = set(chosen)
            n_eval = len(chosen) if args.eval_samples <= 0 else min(args.eval_samples, len(chosen))
            log.info("Small-lesion sampling: matched %d patients, %d slices (evaluating %d)",
                     len(per_patient), len(chosen), n_eval)
        else:
            log.warning("No slices matched lesion-area filter [%d,%d]; using stride.",
                        area_min, area_max)

    # Shared guidance fn (classifier / DINO / both, optionally uncertainty-weighted)
    cond_fn = make_guidance_fn(
        classifier=classifier,
        classifier_scale=args.classifier_scale,
        uncertainty_guidance=args.uncertainty_guidance,
        mc_samples=args.mc_samples,
        guidance_scale_min=args.guidance_scale_min,
        guidance_scale_max=args.guidance_scale_max,
        guidance_source=args.guidance_source,
        dino_guide=dino_guide,
        dino_scale=None if args.dino_scale < 0 else args.dino_scale,
    )
    log.info("Guidance: source=%s scale=%.1f uncertainty=%s (mc=%d, scale in [%.2f,%.2f]) dino=%s",
             args.guidance_source, args.classifier_scale, args.uncertainty_guidance,
             args.mc_samples, args.guidance_scale_min, args.guidance_scale_max,
             dino_guide is not None)

    # AnoDDPM / AutoDDPM external baselines: no guidance at all.
    if args.guidance_source in ("unguided", "autoddpm"):
        cond_fn = None
        if args.guidance_source == "unguided":
            log.info("AnoDDPM baseline: guidance disabled (unconditional stochastic "
                     "reconstruction; ancestral DDPM sampler forced).")
        else:
            log.info("AutoDDPM baseline: guidance disabled; mask-stitch-resample "
                     "harmonisation (resample_level=%s, jumps=%d, mask_sigma=%.2f).",
                     "L//2" if args.autoddpm_resample_level < 0
                     else args.autoddpm_resample_level,
                     args.autoddpm_resample_jumps, args.autoddpm_mask_sigma)

    # Cross-paradigm fusion needs a *classifier* guidance fn regardless of the
    # nominal --guidance_source. Reuse cond_fn when it is already the CG fn,
    # otherwise build a dedicated one (plain classifier guidance, no uncertainty
    # tricks so the CG arm matches the benchmark 'baseline').
    cg_cond_fn = None
    if fuse_guidance != "none":
        cg_cond_fn = (cond_fn if args.guidance_source == "classifier"
                      else make_guidance_fn(
                          classifier=classifier,
                          classifier_scale=args.classifier_scale,
                          uncertainty_guidance=args.uncertainty_guidance,
                          mc_samples=args.mc_samples,
                          guidance_scale_min=args.guidance_scale_min,
                          guidance_scale_max=args.guidance_scale_max,
                          guidance_source="classifier",
                          dino_guide=None,
                          dino_scale=None))
        log.info("Cross-paradigm fusion ENABLED: CG (classifier_scale=%.1f) (+) "
                 "CFG (cfg_scale=%.1f), fuse=%s",
                 args.classifier_scale, args.cfg_scale, fuse_guidance)

    def model_fn(x, t, y=None):
        return model(x, t, y)

    sampler = getattr(args, "sampler", "ddpm")
    sample_fn = diffusion.p_sample_loop_known
    log.info("Sampler: %s%s", sampler,
             f" (eta={args.ddim_eta})" if sampler == "ddim" else "")
    pp = dict(brain_mask=getattr(args, "brain_mask", False),
              brain_erode=getattr(args, "brain_erode", 0),
              smooth=getattr(args, "map_smooth", 0),
              norm=getattr(args, "map_norm", "minmax"),
              pct=getattr(args, "map_pct", 99.0))
    if pp["brain_mask"] or pp["smooth"] or pp["norm"] != "minmax":
        log.info("Anomaly-map postproc: brain_mask=%s erode=%d smooth=%d norm=%s pct=%.1f",
                 pp["brain_mask"], pp["brain_erode"], pp["smooth"], pp["norm"], pp["pct"])

    # --- method #1 (multi-noise) + method #2 (calibration) config ----------
    calibrate = getattr(args, "calibrate", "none")
    fuse = getattr(args, "multi_noise_fuse", "max")
    mn_raw = getattr(args, "multi_noise", "") or ""
    levels = [int(x) for x in mn_raw.replace(" ", "").split(",") if x] or [args.noise_level]
    if len(levels) > 1:
        log.info("Multi-noise fusion (method #1): levels=%s fuse=%s", levels, fuse)
        if args.n_consensus > 1:
            log.warning("Multi-noise is active; Multi-Mask Consensus is disabled "
                        "for this run (mutually exclusive).")
    if calibrate != "none":
        log.info("Reconstruction calibration (method #2): mode=%s "
                 "(adds one unguided reconstruction per level)", calibrate)

    rows = []
    use_consensus = args.n_consensus > 1 and len(levels) == 1
    n_rec = max(1, args.n_consensus)
    if use_consensus:
        log.info("Multi-Mask Consensus enabled: %d reconstructions/slice "
                 "(agg=%s, seed base %d, eps %.1e, noise_jitter=%.2f, combine=%s)",
                 n_rec, args.consensus_agg, args.consensus_seed_base,
                 args.consensus_eps, args.consensus_noise_jitter, args.consensus_combine)
    csv_path = os.path.join(eval_dir, "metrics.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("idx,stem,pixel_auroc,auprc,dice,best_dice,"
                "auroc_brain,auprc_brain,"
                "pixel_auroc_consensus,auprc_consensus,dice_consensus,best_dice_consensus,"
                "anomaly_area_gt,recon_mse,weak_label,image_score\n")

    # Optional selection-signal dump for offline selector ablation. One row per
    # image with each candidate signal for BOTH paradigm maps + each map's own
    # Otsu Dice, so the picking rule can be replayed offline without a GPU.
    _SIG_KEYS = ["gini", "neg_entropy", "variance", "kurtosis", "top1pct_mass", "max"]
    sig_csv = os.path.join(eval_dir, "select_signals.csv")
    if args.dump_select_signals and args.fuse_guidance in ("select", "adaptive"):
        with open(sig_csv, "w", encoding="utf-8") as f:
            cols = ["idx", "stem", "dice_cg", "dice_cfg"]
            cols += [f"{k}_cg" for k in _SIG_KEYS] + [f"{k}_cfg" for k in _SIG_KEYS]
            f.write(",".join(cols) + "\n")

    def jittered_noise_level(idx, k):
        j = args.consensus_noise_jitter
        if j <= 0:
            return args.noise_level
        rng = np.random.RandomState(args.consensus_seed_base + idx * 100003 + k)
        factor = 1.0 + rng.uniform(-j, j)
        return int(max(1, round(args.noise_level * factor)))

    stride = max(1, getattr(args, "eval_stride", 1))
    if stride > 1:
        log.info("Eval stride: %d (spreading %d samples across patients)", stride, n_eval)
    t_start = time.time()
    done = 0
    for idx, batch in enumerate(loader):
        if done >= n_eval:
            break
        if selected_set is not None:
            if idx not in selected_set:
                continue
        elif idx % stride != 0:
            continue
        images, cond, weak, label, stem = batch
        stem = stem[0]
        y = th.zeros(1, dtype=th.long, device=device)  # guide toward healthy

        # One reconstruction at noise level `nl`. guided=True steers toward the
        # healthy class (cond_fn); guided=False is an unguided autoencode used by
        # the calibration methods. Seed is set for reproducible trajectories.
        def reconstruct_once(nl, seed, guided, gsource=None, cond_override=None):
            th.manual_seed(seed)
            gs = gsource or args.guidance_source
            cf = (cond_override if cond_override is not None else cond_fn) if guided else None
            if gs == "cfg":
                # Classifier-free / implicit label guidance from the conditional
                # backbone itself. guided=True -> w=cfg_scale (toward healthy);
                # guided=False -> w=0 (null reconstruction) for calibration.
                null_idx = args.diffusion_num_classes - 1
                y_null = th.full((1,), null_idx, dtype=th.long, device=device)
                w = args.cfg_scale if guided else 0.0
                sample, _x, org_k = diffusion.ddim_cfg_reconstruct(
                    model_fn, images, y_cond=y, y_null=y_null, cfg_scale=w,
                    noise_level=nl, clip_denoised=True, device=device,
                    eta=args.ddim_eta)
            elif gs == "unguided":
                # AnoDDPM (Wyatt et al., CVPR-W 2022), Gaussian variant. Add
                # stochastic Gaussian noise up to `nl` then denoise the image back
                # to t=0 UNCONDITIONALLY (no classifier / no CFG). The model's
                # healthy prior "heals" out-of-distribution lesions, so
                # |input - reconstruction| localises the anomaly. Force the
                # ancestral DDPM sampler here: deterministic DDIM inversion would
                # reconstruct the input almost perfectly and yield an empty map.
                # Use the null class token when the backbone has one so no label
                # information leaks into the "unconditional" reconstruction.
                y_anod = y
                if args.diffusion_num_classes >= 3:
                    y_anod = th.full((1,), args.diffusion_num_classes - 1,
                                     dtype=th.long, device=device)
                sample, _x, org_k = sample_fn(
                    model_fn, (1, in_ch, args.image_size, args.image_size), batch,
                    org=batch, clip_denoised=True, model_kwargs={"y": y_anod},
                    cond_fn=None, device=device, noise_level=nl)
            elif gs == "autoddpm":
                # AutoDDPM (Bercea et al. 2023): unconditional reconstruction ->
                # automatic mask+stitch -> masked RePaint re-sampling. Uses the
                # null class token (no label leakage) like the AnoDDPM branch.
                y_ad = y
                if args.diffusion_num_classes >= 3:
                    y_ad = th.full((1,), args.diffusion_num_classes - 1,
                                   dtype=th.long, device=device)
                rlevel = (None if args.autoddpm_resample_level < 0
                          else args.autoddpm_resample_level)
                x_harm, _rec, _mask = diffusion.autoddpm_reconstruct(
                    model_fn, images, noise_level=nl,
                    resample_level=rlevel,
                    resample_jumps=args.autoddpm_resample_jumps,
                    mask_sigma=args.autoddpm_mask_sigma,
                    clip_denoised=True, model_kwargs={"y": y_ad}, device=device)
                return x_harm[0, :in_ch].cpu().numpy(), images
            elif sampler == "ddim":
                sample, _x, org_k = diffusion.ddim_anomaly_reconstruct(
                    model_fn, images, noise_level=nl, clip_denoised=True,
                    cond_fn=cf, model_kwargs={"y": y}, device=device,
                    eta=args.ddim_eta)
            else:
                sample, _x, org_k = sample_fn(
                    model_fn, (1, in_ch, args.image_size, args.image_size), batch,
                    org=batch, clip_denoised=True, model_kwargs={"y": y},
                    cond_fn=cf, device=device, noise_level=nl)
            return sample[0, :in_ch].cpu().numpy(), org_k

        def raw_map_from(org_np, rec_g, rec_u):
            """Raw (unnormalised) anomaly map for the chosen calibration mode."""
            diff_g = np.abs(org_np - rec_g).sum(axis=0)
            if calibrate == "none" or rec_u is None:
                return diff_g
            if calibrate == "recdiff":
                # What the guidance changed, independent of input noise / model
                # reconstruction error on healthy tissue.
                return np.abs(rec_u - rec_g).sum(axis=0)
            # 'residual': subtract the model's own (unguided) reconstruction
            # error so only the lesion-specific guided change survives.
            diff_u = np.abs(org_np - rec_u).sum(axis=0)
            return np.clip(diff_g - diff_u, 0.0, None)

        gt = (label[0, 0].cpu().numpy() > 0.5).astype(np.int32)

        # ----- Baseline / method maps: per-level reconstruction + fusion -----
        # Build the (multi-noise-fused, calibrated, postprocessed) [0,1] anomaly
        # map for one guidance paradigm. Returns (map, guided_rec, raw_primary,
        # org_np).
        def build_paradigm_map(gsource, cond_override):
            org_np_l = None
            rec_np_l = None
            raw_primary_l = None
            per_level_maps = []
            with th.no_grad():
                for nl in levels:
                    rec_g, org_k = reconstruct_once(
                        nl, args.consensus_seed_base, guided=True,
                        gsource=gsource, cond_override=cond_override)
                    if org_np_l is None:
                        org_np_l = org_k[0, :in_ch].cpu().numpy()
                    rec_u = None
                    if calibrate != "none":
                        rec_u, _ = reconstruct_once(
                            nl, args.consensus_seed_base, guided=False,
                            gsource=gsource, cond_override=cond_override)
                    raw_lvl = raw_map_from(org_np_l, rec_g, rec_u)
                    per_level_maps.append(
                        postprocess_anomaly_map(raw_lvl, org_np_l, **pp))
                    if rec_np_l is None:
                        rec_np_l = rec_g
                        raw_primary_l = raw_lvl
            if len(per_level_maps) == 1:
                amap = per_level_maps[0]
            else:
                stack = np.stack(per_level_maps, axis=0)
                amap = stack.max(axis=0) if fuse == "max" else stack.mean(axis=0)
            return amap, rec_np_l, raw_primary_l, org_np_l

        if fuse_guidance != "none":
            # Cross-paradigm: CG map (+) CFG map, per-pixel max/mean.
            map_cg, rec_cg, raw_cg, org_np = build_paradigm_map("classifier", cg_cond_fn)
            map_cfg, _rec_cfg, raw_cfg, _ = build_paradigm_map("cfg", None)
            fuse_w = None
            if fuse_guidance == "max":
                anomaly_n = np.maximum(map_cg, map_cfg)
            elif fuse_guidance == "mean":
                anomaly_n = 0.5 * (map_cg + map_cfg)
            elif fuse_guidance in ("adaptive", "select"):
                # Confidence-based per-image paradigm selection. Score each map by
                # Gini concentration (peaky map => reliable localiser); pick CG on
                # real focal lesions (BraTS) and CFG on diffuse/synthetic anomalies
                # (chexpert/spider/lidc) with no labels.
                #   'select'   -> HARD pick the more-concentrated paradigm's map
                #                 (keeps a clean single-paradigm histogram so the
                #                 unsupervised Otsu threshold isn't poisoned by
                #                 blending in the diffuse loser).
                #   'adaptive' -> SOFT power-3 concentration weighting (kept for
                #                 ablation; degrades the fixed-threshold operating
                #                 point vs 'select').
                reg = (map_cg > 0) | (map_cfg > 0)
                if int(reg.sum()) < 16:
                    reg = np.ones_like(map_cg, dtype=bool)
                r_cg = map_concentration(map_cg, reg)
                r_cfg = map_concentration(map_cfg, reg)
                if args.dump_select_signals:
                    sig_cg = map_confidence_signals(map_cg, reg)
                    sig_cfg = map_confidence_signals(map_cfg, reg)
                if fuse_guidance == "select":
                    fuse_w = 1.0 if r_cg >= r_cfg else 0.0
                    anomaly_n = map_cg if r_cg >= r_cfg else map_cfg
                else:
                    p = 3.0
                    a, b = r_cg ** p, r_cfg ** p
                    fuse_w = a / (a + b + 1e-12)
                    anomaly_n = fuse_w * map_cg + (1.0 - fuse_w) * map_cfg
            rec_np = rec_cg                     # panels show the CG reconstruction
            raw_primary = raw_cg + raw_cfg      # combined magnitude for detection
        else:
            anomaly_n, rec_np, raw_primary, org_np = build_paradigm_map(
                args.guidance_source, None)

        # Brain mask for thresholding: when brain-masking is on, the map is zero
        # outside the brain; restrict Otsu to brain pixels (GT lives inside the
        # brain) so that zero background can't bias the split toward ~0 and flag
        # the whole brain (the consensus Dice~0 bug). When brain-masking is off
        # we keep the original full-image Otsu so the baseline is unchanged.
        eval_mask = (brain_mask_from_input(org_np, erode=pp["brain_erode"])
                     if pp["brain_mask"] else None)

        # Selection-signal dump: each paradigm's own Otsu Dice + candidate signals.
        if (args.dump_select_signals and fuse_guidance in ("select", "adaptive")):
            thr_cg = otsu_threshold(map_cg, eval_mask)
            thr_cfg = otsu_threshold(map_cfg, eval_mask)
            dice_cg = dice_score((map_cg >= thr_cg).astype(np.int32), gt)
            dice_cfg = dice_score((map_cfg >= thr_cfg).astype(np.int32), gt)
            vals = [idx, stem, f"{dice_cg:.6f}", f"{dice_cfg:.6f}"]
            vals += [f"{sig_cg[k]:.6f}" for k in _SIG_KEYS]
            vals += [f"{sig_cfg[k]:.6f}" for k in _SIG_KEYS]
            with open(sig_csv, "a", encoding="utf-8") as f:
                f.write(",".join(str(v) for v in vals) + "\n")

        auroc = pixel_auroc(anomaly_n, gt)
        auprc = pixel_auprc(anomaly_n, gt)
        # Region-consistent metrics: when brain-masking is on, evaluate AUROC/
        # AUPRC over the SAME brain region used for Otsu/Dice. Otherwise the
        # zeroed background adds ~60% trivial true-negatives that inflate AUROC
        # and make it inconsistent with the Dice region. Full-image values are
        # kept above for comparability with papers that score the whole slice.
        if eval_mask is not None:
            auroc_brain = pixel_auroc(anomaly_n[eval_mask], gt[eval_mask])
            auprc_brain = pixel_auprc(anomaly_n[eval_mask], gt[eval_mask])
        else:
            auroc_brain, auprc_brain = auroc, auprc
        thr = otsu_threshold(anomaly_n, eval_mask)
        dice = dice_score((anomaly_n >= thr).astype(np.int32), gt)
        bdice = best_dice(anomaly_n, gt)
        recon_mse = float(((org_np - rec_np) ** 2).mean())
        weak_i = int(weak[0].item()) if hasattr(weak[0], "item") else int(weak[0])
        # Image-level anomaly score for real-pathology detection. The per-image
        # min-max normalised map (anomaly_n) always has max==1, so it carries no
        # cross-image signal; use the raw (pre-normalisation) residual magnitude
        # restricted to the eval region instead.
        if raw_primary is not None:
            _score_region = raw_primary[eval_mask] if eval_mask is not None else raw_primary
            image_score = float(np.mean(_score_region))
        else:
            image_score = recon_mse

        # Multi-Mask Consensus map. Mahalanobis down-weights artifact-prone
        # regions where the healthy reconstructions disagree (false positives).
        anomaly_c_n = None
        sigma_map = None
        auroc_c = auprc_c = dice_c = bdice_c = float("nan")
        if use_consensus:
            recons = []
            with th.no_grad():
                for k in range(n_rec):
                    nl = jittered_noise_level(idx, k)
                    rec_k, _ = reconstruct_once(nl, args.consensus_seed_base + k, guided=True)
                    recons.append(rec_k)
            R = np.stack(recons, axis=0)         # (N, in_ch, H, W)
            mu = R.mean(axis=0)                  # (in_ch, H, W)
            sigma = R.std(axis=0) + args.consensus_eps
            sigma_map = sigma.sum(axis=0)
            if args.consensus_agg == "mahalanobis":
                maha = np.sqrt((((org_np - mu) / sigma) ** 2).sum(axis=0))
                consensus_raw = maha
            elif args.consensus_agg == "mean":
                consensus_raw = np.abs(org_np[None] - R).sum(axis=1).mean(axis=0)
            else:  # median
                consensus_raw = np.median(np.abs(org_np[None] - R).sum(axis=1), axis=0)
            anomaly_c_n = postprocess_anomaly_map(consensus_raw, org_np, **pp)
            if args.consensus_combine == "multiply":
                anomaly_c_n = normalize01(anomaly_c_n * anomaly_n)
            elif args.consensus_combine == "add":
                anomaly_c_n = normalize01(anomaly_c_n + anomaly_n)
            auroc_c = pixel_auroc(anomaly_c_n, gt)
            auprc_c = pixel_auprc(anomaly_c_n, gt)
            thr_c = otsu_threshold(anomaly_c_n, eval_mask)
            dice_c = dice_score((anomaly_c_n >= thr_c).astype(np.int32), gt)
            bdice_c = best_dice(anomaly_c_n, gt)

        patient = patient_id_from_stem(stem, args.dataset)
        rows.append({"idx": idx, "stem": stem, "patient": patient,
                     "pixel_auroc": auroc, "auprc": auprc, "dice": dice, "best_dice": bdice,
                     "auroc_brain": auroc_brain, "auprc_brain": auprc_brain,
                     "pixel_auroc_consensus": auroc_c, "auprc_consensus": auprc_c,
                     "dice_consensus": dice_c, "best_dice_consensus": bdice_c,
                     "anomaly_area_gt": int(gt.sum()), "recon_mse": recon_mse,
                     "weak_label": weak_i, "image_score": image_score,
                     "fuse_w_cg": (float(locals()["fuse_w"])
                                   if locals().get("fuse_w") is not None else None)})
        with open(csv_path, "a", encoding="utf-8") as f:
            f.write(f"{idx},{stem},{auroc:.4f},{auprc:.4f},{dice:.4f},{bdice:.4f},"
                    f"{auroc_brain:.4f},{auprc_brain:.4f},"
                    f"{auroc_c:.4f},{auprc_c:.4f},{dice_c:.4f},{bdice_c:.4f},"
                    f"{int(gt.sum())},{recon_mse:.6f},{weak_i},{image_score:.6f}\n")

        if done < args.save_panels:
            ncol = 6 if use_consensus else 4
            fig, axes = plt.subplots(1, ncol, figsize=(4 * ncol, 4))
            axes[0].imshow(normalize01(org_np[0]), cmap="gray"); axes[0].set_title("Input (anomalous)")
            axes[1].imshow(normalize01(rec_np[0]), cmap="gray"); axes[1].set_title("Healthy reconstruction")
            axes[2].imshow(anomaly_n, cmap="hot"); axes[2].set_title(f"Baseline (AP={auprc:.3f})")
            axes[3].imshow(gt, cmap="gray"); axes[3].set_title("Ground-truth anomaly")
            if use_consensus:
                axes[4].imshow(anomaly_c_n, cmap="hot")
                axes[4].set_title(f"Consensus (AP={auprc_c:.3f})")
                axes[5].imshow(normalize01(sigma_map), cmap="viridis")
                axes[5].set_title(f"Recon std (N={n_rec})")
            for ax in axes:
                ax.axis("off")
            fig.suptitle(stem)
            plt.tight_layout()
            plt.savefig(os.path.join(panels_dir, f"{done:03d}_{stem}.png"), dpi=110, bbox_inches="tight")
            plt.close()

            if getattr(args, "save_sample_arrays", False):
                dump_sample_io(samples_dir, f"{done:03d}_{stem}",
                               org_np, rec_np, anomaly_n, gt,
                               extra={"anomaly_map_consensus": anomaly_c_n,
                                      "recon_std": sigma_map})

        done += 1
        if done % max(1, args.log_interval // 10) == 0 or done == n_eval:
            elapsed = time.time() - t_start
            rate = done / max(elapsed, 1e-9)
            eta = (n_eval - done) / max(rate, 1e-9)
            if use_consensus:
                log.info("[eval %d/%d] %s base(auroc=%.3f ap=%.3f dice=%.3f) "
                         "cons(auroc=%.3f ap=%.3f dice=%.3f) | %.2f img/s | ETA %s",
                         done, n_eval, stem, auroc, auprc, dice, auroc_c, auprc_c,
                         dice_c, rate, human_time(eta))
            else:
                log.info("[eval %d/%d] %s auroc=%.3f ap=%.3f dice=%.3f bestD=%.3f | %.2f img/s | ETA %s",
                         done, n_eval, stem, auroc, auprc, dice, bdice, rate, human_time(eta))

    def _mean(key):
        vals = [r[key] for r in rows if r[key] == r[key]]
        return float(np.mean(vals)) if vals else None

    def _median(key):
        vals = [r[key] for r in rows if r[key] == r[key]]
        return float(np.median(vals)) if vals else None

    def _per_patient(key):
        """Patient-level mean +/- std: average per patient first, then across
        patients, so subjects with many slices don't dominate (the correct way
        to report on patient-split data). Returns (mean, std, n_patients)."""
        by_p = {}
        for r in rows:
            v = r[key]
            if v == v:  # not nan
                by_p.setdefault(r["patient"], []).append(v)
        p_means = [float(np.mean(v)) for v in by_p.values() if v]
        if not p_means:
            return None, None, 0
        return float(np.mean(p_means)), float(np.std(p_means)), len(p_means)

    def _per_patient_where(key, pred):
        """Patient-level mean +/- std over rows matching `pred` (e.g. a lesion-
        size bucket). Averages within patient first, then across patients."""
        by_p = {}
        for r in rows:
            v = r[key]
            if v == v and pred(r):
                by_p.setdefault(r["patient"], []).append(v)
        p_means = [float(np.mean(v)) for v in by_p.values() if v]
        if not p_means:
            return None, None, 0
        return float(np.mean(p_means)), float(np.std(p_means)), len(p_means)

    def _bootstrap_ci(key, pred=None, n_boot=2000, seed=0):
        """Patient-level bootstrap 95% CI: resample patients (with replacement)
        from their per-patient means and recompute the grand mean. This is the
        reviewer-defensible uncertainty estimate on patient-split data."""
        by_p = {}
        for r in rows:
            v = r[key]
            if v == v and (pred is None or pred(r)):
                by_p.setdefault(r["patient"], []).append(v)
        p_means = np.array([float(np.mean(v)) for v in by_p.values() if v])
        if p_means.size == 0:
            return None, None
        rng = np.random.RandomState(seed)
        n = p_means.size
        boots = [p_means[rng.randint(0, n, n)].mean() for _ in range(n_boot)]
        return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

    # Lesion-size stratification: bucket each slice by GT area (px), then report
    # patient-level Dice within each bucket. Small lesions are the SARCD story:
    # single-noise diffusion typically collapses to Dice~0 there.
    size_bins = getattr(args, "size_bins", [200, 1000]) or [200, 1000]
    lo_bin, hi_bin = size_bins[0], size_bins[1]

    def _bucket(area):
        if area < lo_bin:
            return "small"
        if area < hi_bin:
            return "medium"
        return "large"

    size_stratified = {}
    for _name in ("small", "medium", "large"):
        d_m, d_s, d_n = _per_patient_where(
            "dice", lambda r, nm=_name: _bucket(r["anomaly_area_gt"]) == nm)
        bd_m, _bd_s, _bd_n = _per_patient_where(
            "best_dice", lambda r, nm=_name: _bucket(r["anomaly_area_gt"]) == nm)
        n_slices = sum(1 for r in rows if _bucket(r["anomaly_area_gt"]) == _name)
        size_stratified[_name] = {
            "dice_mean": d_m, "dice_std": d_s,
            "best_dice_mean": bd_m,
            "n_patients": d_n, "n_slices": n_slices,
        }

    pp_dice = _per_patient("dice")
    pp_bdice = _per_patient("best_dice")
    pp_auroc = _per_patient("pixel_auroc")
    pp_auprc = _per_patient("auprc")
    pp_auroc_b = _per_patient("auroc_brain")
    pp_auprc_b = _per_patient("auprc_brain")
    ci_dice = _bootstrap_ci("dice")
    ci_auroc_b = _bootstrap_ci("auroc_brain")

    aurocs = [r["pixel_auroc"] for r in rows if r["pixel_auroc"] == r["pixel_auroc"]]
    aurocs_c = [r["pixel_auroc_consensus"] for r in rows
                if r["pixel_auroc_consensus"] == r["pixel_auroc_consensus"]]
    det_auroc = None
    if getattr(args, "eval_real_pathology", False) and rows:
        det_auroc = pixel_auroc(
            np.array([r["image_score"] for r in rows], dtype=np.float64),
            np.array([r["weak_label"] for r in rows], dtype=np.int32),
        )
    summary = {
        "n_evaluated": len(rows),
        "eval_split": eval_split,
        "eval_real_pathology": getattr(args, "eval_real_pathology", False),
        "image_detection_auroc": det_auroc,
        "n_patients": pp_dice[2],
        "calibrate": calibrate,
        "noise_levels": levels,
        "multi_noise_fuse": fuse if len(levels) > 1 else None,
        # patient-level mean +/- std (the headline, reviewer-defensible numbers)
        "patient_dice_mean": pp_dice[0], "patient_dice_std": pp_dice[1],
        "patient_best_dice_mean": pp_bdice[0], "patient_best_dice_std": pp_bdice[1],
        "patient_auroc_mean": pp_auroc[0], "patient_auroc_std": pp_auroc[1],
        "patient_auprc_mean": pp_auprc[0], "patient_auprc_std": pp_auprc[1],
        # brain-restricted (region-consistent with Dice); == full when unmasked
        "patient_auroc_brain_mean": pp_auroc_b[0], "patient_auroc_brain_std": pp_auroc_b[1],
        "patient_auprc_brain_mean": pp_auprc_b[0], "patient_auprc_brain_std": pp_auprc_b[1],
        # patient-level bootstrap 95% CI (2.5/97.5 percentiles over resampled patients)
        "patient_dice_ci95": list(ci_dice),
        "patient_auroc_brain_ci95": list(ci_auroc_b),
        # lesion-size-stratified patient-level Dice (small/medium/large) -- the
        # SARCD headline analysis. Buckets defined by --size_bins (GT px).
        "size_bins": size_bins,
        "size_stratified": size_stratified,
        "mean_auroc_brain": _mean("auroc_brain"),
        "mean_auprc_brain": _mean("auprc_brain"),
        "n_consensus": args.n_consensus,
        "guidance_source": args.guidance_source,
        "fuse_guidance": getattr(args, "fuse_guidance", "none"),
        "uncertainty_guidance": args.uncertainty_guidance,
        "consensus_agg": args.consensus_agg if use_consensus else None,
        "consensus_combine": args.consensus_combine if use_consensus else None,
        "mean_pixel_auroc": _mean("pixel_auroc"),
        "median_pixel_auroc": _median("pixel_auroc"),
        "mean_auprc": _mean("auprc"),
        "mean_dice": _mean("dice"),
        "mean_best_dice": _mean("best_dice"),
        "mean_pixel_auroc_consensus": _mean("pixel_auroc_consensus"),
        "median_pixel_auroc_consensus": _median("pixel_auroc_consensus"),
        "mean_auprc_consensus": _mean("auprc_consensus"),
        "mean_dice_consensus": _mean("dice_consensus"),
        "mean_best_dice_consensus": _mean("best_dice_consensus"),
        "noise_level": args.noise_level,
        "classifier_scale": args.classifier_scale,
        "eval_seconds": round(time.time() - t_start, 1),
    }
    with open(os.path.join(eval_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_sample": rows}, f, indent=2)

    # protocol.json: a compact, frozen description of EXACTLY how this number was
    # produced (method variant + eval-time hyper-parameters). Kept separate from
    # the big training config.json so each eval directory is self-describing and
    # the chosen test-time protocol can be cited/reproduced verbatim.
    protocol = {
        "dataset": args.dataset,
        "eval_split": eval_split,
        "eval_tag": tag,
        "image_size": args.image_size,
        "sampler": sampler,
        "ddim_eta": getattr(args, "ddim_eta", 0.0),
        "noise_level": args.noise_level,
        "multi_noise_levels": levels,
        "multi_noise_fuse": fuse if len(levels) > 1 else None,
        "calibrate": calibrate,
        "guidance_source": args.guidance_source,
        "fuse_guidance": getattr(args, "fuse_guidance", "none"),
        "classifier_scale": args.classifier_scale,
        "uncertainty_guidance": args.uncertainty_guidance,
        "n_consensus": args.n_consensus,
        "postproc": pp,
        "size_bins": size_bins,
        "eval_stride": stride,
        "n_eval": n_eval,
        "eval_real_pathology": getattr(args, "eval_real_pathology", False),
        "seed": getattr(args, "consensus_seed_base", 0),
    }
    with open(os.path.join(eval_dir, "protocol.json"), "w", encoding="utf-8") as f:
        json.dump(protocol, f, indent=2)

    # summary plots
    if aurocs:
        plt.figure(figsize=(7, 4))
        plt.hist(aurocs, bins=20, alpha=0.6, label="baseline")
        plt.axvline(summary["mean_pixel_auroc"], color="b", ls="--",
                    label=f"baseline mean={summary['mean_pixel_auroc']:.3f}")
        if aurocs_c:
            plt.hist(aurocs_c, bins=20, alpha=0.6, label="consensus")
            plt.axvline(summary["mean_pixel_auroc_consensus"], color="r", ls="--",
                        label=f"consensus mean={summary['mean_pixel_auroc_consensus']:.3f}")
        plt.xlabel("pixel AUROC"); plt.ylabel("count"); plt.legend()
        plt.title("Per-slice anomaly-localisation AUROC")
        plt.tight_layout()
        plt.savefig(os.path.join(eval_dir, "auroc_hist.png"), dpi=110)
        plt.close()

    if pp_dice[2]:
        log.info("PATIENT-LEVEL (%s split, n=%d patients): Dice=%.3f+/-%.3f "
                 "(95%% CI %.3f-%.3f)  bestDice=%.3f+/-%.3f  AUROC[full]=%.3f+/-%.3f  "
                 "AUROC[brain]=%.3f+/-%.3f (95%% CI %.3f-%.3f)  AUPRC[brain]=%.3f+/-%.3f",
                 eval_split, pp_dice[2], pp_dice[0], pp_dice[1],
                 ci_dice[0] if ci_dice[0] is not None else float("nan"),
                 ci_dice[1] if ci_dice[1] is not None else float("nan"),
                 pp_bdice[0], pp_bdice[1], pp_auroc[0], pp_auroc[1],
                 pp_auroc_b[0], pp_auroc_b[1],
                 ci_auroc_b[0] if ci_auroc_b[0] is not None else float("nan"),
                 ci_auroc_b[1] if ci_auroc_b[1] is not None else float("nan"),
                 pp_auprc_b[0], pp_auprc_b[1])
        sm = size_stratified
        log.info("SIZE-STRATIFIED Dice (px bins <%d / <%d): "
                 "small=%s (n=%d sl) | medium=%s (n=%d sl) | large=%s (n=%d sl)",
                 lo_bin, hi_bin,
                 f"{sm['small']['dice_mean']:.3f}" if sm['small']['dice_mean'] is not None else "n/a",
                 sm['small']['n_slices'],
                 f"{sm['medium']['dice_mean']:.3f}" if sm['medium']['dice_mean'] is not None else "n/a",
                 sm['medium']['n_slices'],
                 f"{sm['large']['dice_mean']:.3f}" if sm['large']['dice_mean'] is not None else "n/a",
                 sm['large']['n_slices'])
    log.info("Evaluation summary: %s", json.dumps(summary))
    return summary


# ===========================================================================
# Main
# ===========================================================================

def build_argparser():
    p = argparse.ArgumentParser(
        description="Medical anomaly-detection training pipeline (BraTS / SPIDER / CheXpert / LIDC)"
    )
    p.add_argument("--dataset", choices=list(DATASETS), default="brats",
                   help="Dataset: 'brats' (brain MRI), 'spider' (spine MRI T2), "
                        "'chexpert' (chest X-ray PA), 'lidc' (lung CT).")
    p.add_argument("--data_dir", default=None,
                   help="Dataset 'data' root. Defaults to data/<dataset>/data for the chosen --dataset.")
    p.add_argument("--run_name", default="")
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--num_channels", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--ema_rate", type=float, default=0.9999)
    p.add_argument("--effective_batch", type=int, default=8)
    p.add_argument("--probe_batches", type=int, nargs="+", default=[8, 4, 2, 1])
    p.add_argument("--mem_ceiling_gb", type=float, default=0.0,
                   help="Max peak GPU GB allowed when probing batch size. "
                        "0 = auto (82%% of total VRAM). Prevents shared-RAM spill on Windows.")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--diffusion_steps", type=int, default=20000)
    p.add_argument("--classifier_steps", type=int, default=8000)
    p.add_argument("--log_interval", type=int, default=50)
    p.add_argument("--save_interval", type=int, default=500)
    p.add_argument("--keep_last", type=int, default=3,
                   help="How many numbered checkpoint snapshots to retain (0=keep all).")
    p.add_argument("--noise_level", type=int, default=500,
                   help="Forward-diffusion noising level L before guided reverse "
                        "sampling (paper default 500). Sweep this as a hyperparameter.")
    p.add_argument("--classifier_scale", type=float, default=100.0)
    p.add_argument("--eval_samples", type=int, default=60, help="<=0 means all test slices")
    p.add_argument("--eval_samples_cap", type=int, default=0,
                   help="Cap eval_samples AFTER the per-dataset benchmark protocol "
                        "is applied (VAL-sweep speedup; 0 = no cap).")
    p.add_argument("--use_benchmark_protocol", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="Apply per-dataset benchmark defaults (brain_mask, eval_stride, "
                        "DDIM sampler, eval_samples). Disable to pass explicit flags.")
    p.add_argument("--eval_real_pathology", action="store_true",
                   help="CheXpert only: evaluate image-level detection on real diseased "
                        "slices (supplementary AUROC; no pixel GT).")
    p.add_argument("--eval_stride", type=int, default=1,
                   help="Evaluate every Nth slice. Slices are stored per-patient "
                        "in order, so a stride >1 spreads the evaluated slices "
                        "across many patients (better patient-level statistics) "
                        "instead of sampling one patient's contiguous slices.")
    p.add_argument("--eval_tag", default="",
                   help="Optional suffix so multiple eval configs (ablations) write "
                        "to separate results/<run>/eval_<tag>/ directories.")
    p.add_argument("--save_panels", type=int, default=40)
    p.add_argument("--save_sample_arrays", action="store_true",
                   help="For every slice that gets a panel, ALSO write the input, "
                        "healthy reconstruction, anomaly map and ground truth as "
                        "separate PNGs plus a float .npz under eval_<tag>/samples/. "
                        "Additive: does not change any metric.")
    p.add_argument("--n_consensus", type=int, default=1,
                   help="Number of healthy reconstructions per slice for Multi-Mask "
                        "Consensus. 1 reproduces the single-reconstruction baseline; "
                        ">1 enables the Mahalanobis consensus anomaly map.")
    p.add_argument("--consensus_seed_base", type=int, default=0,
                   help="Base RNG seed; reconstruction k uses consensus_seed_base+k "
                        "so the consensus ensemble is reproducible.")
    p.add_argument("--consensus_eps", type=float, default=1e-3,
                   help="Floor added to the per-pixel std in the Mahalanobis distance "
                        "to avoid division by near-zero reconstruction variance.")
    p.add_argument("--consensus_agg", choices=["mahalanobis", "mean", "median"],
                   default="mahalanobis",
                   help="How to aggregate the N reconstructions into a consensus "
                        "anomaly map.")
    p.add_argument("--consensus_noise_jitter", type=float, default=0.0,
                   help="Per-reconstruction noise-level diversity (mask-diversity "
                        "proxy): reconstruction k draws its noise_level uniformly "
                        "from [(1-j)L, (1+j)L]. 0 = identical L for all (seed-only "
                        "diversity).")
    p.add_argument("--consensus_combine", choices=["none", "multiply", "add"],
                   default="none",
                   help="Optionally fuse the consensus map with the baseline / "
                        "guided single-reconstruction map.")

    # ---- Enhancement #1: uncertainty-weighted (MC-Dropout) guidance ----
    p.add_argument("--classifier_dropout", type=float, default=0.0,
                   help="Dropout rate inside the classifier ResBlocks. Needed (>0) "
                        "for MC-Dropout uncertainty-weighted guidance.")
    p.add_argument("--uncertainty_guidance", action="store_true",
                   help="Scale guidance strength by classifier confidence via "
                        "Monte-Carlo Dropout (requires --classifier_dropout > 0).")
    p.add_argument("--mc_samples", type=int, default=8,
                   help="Number of MC-Dropout forward passes per guidance step.")
    p.add_argument("--guidance_scale_min", type=float, default=0.25,
                   help="Fraction of classifier_scale used at MAXIMUM uncertainty.")
    p.add_argument("--guidance_scale_max", type=float, default=1.0,
                   help="Fraction of classifier_scale used at MINIMUM uncertainty.")

    # ---- Enhancement #2: DINO-v2 self-supervised guidance ----
    p.add_argument("--guidance_source",
                   choices=["classifier", "dino", "both", "cfg", "unguided",
                            "autoddpm"],
                   default="classifier",
                   help="Guidance signal: noised classifier, frozen DINO-v2 probe, "
                        "both summed, 'cfg' (classifier-free/implicit label "
                        "guidance from a class-conditional+null diffusion model), "
                        "'unguided' (AnoDDPM external baseline: unconditional "
                        "stochastic reconstruction from partial noise, no guidance), "
                        "or 'autoddpm' (AutoDDPM external baseline: unconditional "
                        "reconstruction + automatic masking/stitching + masked "
                        "RePaint re-sampling harmonisation, no guidance).")
    p.add_argument("--fuse_guidance",
                   choices=["none", "max", "mean", "adaptive", "select"],
                   default="none",
                   help="Cross-paradigm guidance fusion: compute BOTH the "
                        "classifier-guided (CG) and classifier-free (CFG) anomaly "
                        "maps for each slice and fuse them per-pixel. 'max' keeps "
                        "the strongest paradigm response per pixel (CG for focal "
                        "real tumors, CFG for diffuse/synthetic), 'mean' averages. "
                        "Requires a CFG backbone (diffusion_num_classes>=3) and a "
                        "trained classifier. Overrides --guidance_source for the "
                        "eval map. Doubles reconstruction cost per slice.")
    p.add_argument("--dump_select_signals", action="store_true",
                   help="When fusing (select/adaptive), also log per-image "
                        "candidate confidence signals (Gini, neg-entropy, variance, "
                        "kurtosis, top-1%% mass, max) for BOTH the CG and CFG maps, "
                        "plus each map's own Otsu Dice, to select_signals.csv. Used "
                        "offline to ablate the selection signal vs the Gini router. "
                        "Additive: does not change the produced anomaly map or metrics.")

    # ---- AutoDDPM external baseline (Bercea et al. 2023) knobs ----
    p.add_argument("--autoddpm_resample_level", type=int, default=-1,
                   help="RePaint harmonisation re-noise level for --guidance_source "
                        "autoddpm. -1 => noise_level//2 (default). Lower = gentler "
                        "harmonisation that stays closer to the stitched image.")
    p.add_argument("--autoddpm_resample_jumps", type=int, default=1,
                   help="Number of mask-and-resample harmonisation passes for "
                        "AutoDDPM (RePaint jumps). 1 is the standard single pass.")
    p.add_argument("--autoddpm_mask_sigma", type=float, default=2.0,
                   help="Automatic stitching-mask threshold for AutoDDPM: pixels "
                        "whose input-vs-reconstruction residual exceeds "
                        "mean + sigma*std (per image) are treated as anomalous and "
                        "in-painted by the healthy reconstruction before harmonising.")

    # ---- Classifier-free guidance arm (Direction B head-to-head) ----
    # A class-conditional diffusion model trained on healthy+diseased slices with
    # a null/dropout token enables implicit guidance (no external classifier).
    p.add_argument("--cfg_train", action="store_true",
                   help="Train the diffusion model class-conditionally on "
                        "healthy+diseased slices with label dropout (num_classes=3: "
                        "0 healthy, 1 diseased, 2 null) for classifier-free guidance.")
    p.add_argument("--cfg_label_dropout", type=float, default=0.1,
                   help="Probability of replacing the class label with the null "
                        "token during CFG diffusion training.")
    p.add_argument("--cfg_scale", type=float, default=3.0,
                   help="Classifier-free guidance strength w when "
                        "--guidance_source cfg (eps_u + w*(eps_c - eps_u)).")
    p.add_argument("--diffusion_num_classes", type=int, default=2,
                   help="Class-embedding size of the diffusion UNet. 2 = legacy "
                        "(healthy/diseased); 3 adds a null token for CFG. Must match "
                        "the checkpoint being loaded.")
    p.add_argument("--dino_model", default="dinov2_vits14",
                   help="torch.hub DINO-v2 backbone name.")
    p.add_argument("--dino_image_size", type=int, default=224,
                   help="DINO-v2 input resolution (multiple of 14).")
    p.add_argument("--dino_scale", type=float, default=-1.0,
                   help="Guidance strength for the DINO term (<0 => use classifier_scale).")
    p.add_argument("--dino_probe_steps", type=int, default=1000,
                   help="Training steps for the frozen-feature linear probe.")
    p.add_argument("--dino_learnable_adapter", action="store_true",
                   help="Use a learnable 1x1 conv to map input channels to RGB "
                        "(default: fixed FLAIR/T1ce/T2 mapping for BraTS).")
    # --- eval sampler + anomaly-map postprocessing (key to matching the paper) -
    p.add_argument("--sampler", choices=["ddpm", "ddim"], default="ddpm",
                   help="Reverse-sampling scheme for reconstruction. 'ddim' uses "
                        "the paper's DETERMINISTIC encode->guided-decode, which "
                        "reconstructs healthy tissue near-identically and yields a "
                        "much cleaner anomaly map (higher Dice). 'ddpm' is the "
                        "original stochastic path.")
    p.add_argument("--ddim_eta", type=float, default=0.0,
                   help="DDIM stochasticity (0 = fully deterministic, as in the paper).")
    p.add_argument("--brain_mask", action="store_true",
                   help="Zero the anomaly map outside the brain to kill skull/"
                        "background false positives (raises Dice).")
    p.add_argument("--brain_erode", type=int, default=0,
                   help="Erode the brain mask by N pixels to suppress brain-border "
                        "reconstruction artifacts (paper notes these dominate FPs).")
    p.add_argument("--map_smooth", type=int, default=0,
                   help="Median-filter window for the anomaly map (0 = off). "
                        "Removes single-pixel speckle that survives Otsu.")
    p.add_argument("--map_norm", choices=["minmax", "percentile"], default="minmax",
                   help="Anomaly-map normalisation. 'percentile' clips to --map_pct "
                        "inside the brain (robust to bright outliers).")
    p.add_argument("--map_pct", type=float, default=99.0,
                   help="Percentile for --map_norm percentile.")
    # --- evaluation split: tune on val, report on test exactly once ----------
    p.add_argument("--eval_split", choices=["val", "test"], default="test",
                   help="Held-out partition to evaluate on. Use 'val' for all "
                        "hyper-parameter tuning and 'test' ONLY for the final, "
                        "once-only number. Avoids test-set tuning.")
    # --- method #2: unconditional-reconstruction calibration -----------------
    p.add_argument("--calibrate", choices=["none", "residual", "recdiff"],
                   default="none",
                   help="Calibrate the anomaly map against the model's own "
                        "reconstruction error using a SECOND, UNGUIDED "
                        "reconstruction (cond_fn=None). "
                        "'residual': relu(|x-rec_guided| - |x-rec_unguided|) "
                        "subtracts the model's healthy-tissue error, isolating "
                        "the lesion-specific change (helps undertrained models). "
                        "'recdiff': |rec_unguided - rec_guided| measures only what "
                        "the guidance altered. 'none': |x-rec_guided| (original). "
                        "Doubles reconstruction cost per slice.")
    # --- method #1: multi-noise (size-adaptive) fusion -----------------------
    p.add_argument("--multi_noise", default="",
                   help="Comma-separated forward noise levels to fuse, e.g. "
                        "'250,500,750'. Each level produces an anomaly map "
                        "(small lesions favour low L, large lesions high L); the "
                        "maps are normalised and fused (--multi_noise_fuse). "
                        "Empty = single --noise_level (original). Cost scales "
                        "with the number of levels.")
    p.add_argument("--multi_noise_fuse", choices=["max", "mean"], default="max",
                   help="Per-pixel fusion of the multi-noise maps. 'max' keeps "
                        "the strongest evidence across scales (size-robust); "
                        "'mean' averages them.")
    # --- size-stratified reporting (SARCD headline analysis) -----------------
    p.add_argument("--size_bins", type=int, nargs=2, default=[200, 1000],
                   metavar=("SMALL_MAX", "MEDIUM_MAX"),
                   help="Lesion-area (GT px) thresholds for size-stratified Dice: "
                        "small < SMALL_MAX <= medium < MEDIUM_MAX <= large. "
                        "Default 200 1000.")
    # --- small-lesion-targeted sampling (go/no-go diagnostic) ----------------
    p.add_argument("--lesion_area_min", type=int, default=0,
                   help="Only evaluate slices with GT lesion area >= this (px).")
    p.add_argument("--lesion_area_max", type=int, default=0,
                   help="Only evaluate slices with GT lesion area <= this (px). "
                        "0 disables area filtering (use --eval_stride instead).")
    p.add_argument("--per_patient_cap", type=int, default=1,
                   help="When area-filtering, max in-range slices per patient "
                        "(smallest first), to keep patient-level stats balanced.")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip_diffusion", action="store_true")
    p.add_argument("--skip_classifier", action="store_true")
    p.add_argument("--skip_eval", action="store_true")
    return p


def main():
    args = build_argparser().parse_args()
    # macOS (M-series): storing activations at batch 8 is faster than
    # recomputing them, and a larger batch makes each step slower.
    args.use_checkpoint = platform.system() != "Darwin"

    if args.data_dir is None:
        args.data_dir = default_data_dir(args.dataset)
    args.data_dir = normalize_data_dir(args.dataset, args.data_dir)
    apply_dataset_benchmark_defaults(args)

    if dist_util.accelerator() == "cuda":
        # benchmark=False: avoids a multi-minute cuDNN algorithm search at the
        # first step of each new batch size (costly with gradient checkpointing).
        th.backends.cudnn.benchmark = False
        th.backends.cuda.matmul.allow_tf32 = True
        th.backends.cudnn.allow_tf32 = True
        # auto VRAM ceiling: keep peak under 82% of physical VRAM so we never
        # spill into shared system RAM (which silently kills throughput).
        if args.mem_ceiling_gb <= 0:
            total = dist_util.device_total_memory_gb()
            args.mem_ceiling_gb = round(0.82 * total, 2)

    dist_util.setup_dist()

    run_name = args.run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = os.path.join(PROJECT_ROOT, "results", run_name)
    os.makedirs(run_dir, exist_ok=True)

    log = setup_logging(run_dir)
    log.info("#" * 70)
    log.info("Spine anomaly-detection pipeline | dataset=%s | run=%s", args.dataset, run_name)
    log.info("#" * 70)

    env = capture_env(args)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(env, f, indent=2)
    log.info("Environment: %s", json.dumps({k: env[k] for k in env if k != "args"}))
    if platform.system() == "Darwin":
        log.info("macOS defaults: gradient checkpointing off, effective batch %d "
                 "(probe %s)", args.effective_batch, args.probe_batches)
    log.info("Run directory: %s", run_dir)

    pipeline_start = time.time()
    model = diffusion = classifier = None
    diff_cfg = None

    try:
        if not args.skip_diffusion:
            model, diffusion, diff_cfg = train_diffusion(args, run_dir, log)
            dist_util.empty_cache()
        elif not args.skip_eval:
            log.info("Skipping diffusion training (loading latest checkpoint for eval)")
            model, diffusion, diff_cfg = load_diffusion_for_eval(args, run_dir, log)

        classifier = None
        if not args.skip_classifier:
            classifier, _ = train_classifier(args, run_dir, log)
            dist_util.empty_cache()
        elif not args.skip_eval:
            clf_needed = (args.guidance_source in ("classifier", "both")
                          or getattr(args, "fuse_guidance", "none") != "none")
            if clf_needed:
                log.info("Loading classifier checkpoint for eval")
                classifier = load_classifier_for_eval(args, run_dir, log)
            else:
                log.info("Skipping classifier load (guidance_source=%s)", args.guidance_source)

        dino_guide = None
        if not args.skip_eval:
            dino_guide = build_dino_guidance(args, run_dir, log)
            dist_util.empty_cache()

        if not args.skip_eval:
            clf_needed = (args.guidance_source in ("classifier", "both")
                          or getattr(args, "fuse_guidance", "none") != "none")
            if model is not None and (classifier is not None or not clf_needed):
                evaluate(args, run_dir, model, diffusion, classifier, log,
                         dino_guide=dino_guide)
            else:
                log.warning("Eval skipped: missing %s%s",
                            "diffusion model " if model is None else "",
                            "classifier" if classifier is None and clf_needed else "")

    except KeyboardInterrupt:
        log.warning("Interrupted by user - checkpoints up to the last save are preserved.")
    except Exception as e:
        log.exception("Pipeline failed: %s", e)
        raise

    log.info("TOTAL pipeline time: %s", human_time(time.time() - pipeline_start))
    log.info("All artefacts under: %s", run_dir)


def load_diffusion_for_eval(args, run_dir, log):
    device = dist_util.dev()
    # num_classes must match the checkpoint: 3 for a CFG-trained model (healthy/
    # diseased/null), else legacy 2-class (None -> NUM_CLASSES).
    eval_num_classes = (args.diffusion_num_classes
                        if args.diffusion_num_classes and args.diffusion_num_classes > 2
                        else None)
    defaults = model_and_diffusion_defaults()
    defaults.update(
        image_size=args.image_size, num_channels=args.num_channels, num_res_blocks=2,
        learn_sigma=True, class_cond=True, use_checkpoint=args.use_checkpoint,
        attention_resolutions="16",
        diffusion_steps=1000, noise_schedule="linear", dataset=args.dataset,
        num_classes=eval_num_classes,
    )
    model, diffusion = create_model_and_diffusion(**defaults)
    ckpt_dir = os.path.join(run_dir, "diffusion", "ckpt")
    ema_path = os.path.join(ckpt_dir, "diffusion_ema_latest.pt")
    if os.path.exists(ema_path):
        model.load_state_dict(th.load(ema_path, map_location=device))
        log.info("Loaded diffusion EMA weights for eval")
    else:
        state = th.load(os.path.join(ckpt_dir, "diffusion_latest.pt"), map_location=device)
        model.load_state_dict(state["model"])
        log.info("Loaded diffusion checkpoint from step %d", state.get("step", -1))
    model.to(device)
    return model, diffusion, defaults


def load_classifier_for_eval(args, run_dir, log):
    device = dist_util.dev()
    defaults = classifier_and_diffusion_defaults()
    defaults.update(
        image_size=args.image_size, classifier_depth=4, classifier_width=32,
        classifier_attention_resolutions="32,16,8", classifier_use_scale_shift_norm=True,
        classifier_resblock_updown=True, classifier_pool="attention",
        classifier_dropout=args.classifier_dropout,
        learn_sigma=True, diffusion_steps=1000, noise_schedule="linear", dataset=args.dataset,
    )
    clf, _ = create_classifier_and_diffusion(**defaults)
    ckpt = os.path.join(run_dir, "classifier", "ckpt", "classifier_latest.pt")
    state = th.load(ckpt, map_location=device)
    clf.load_state_dict(state["model"])
    clf.to(device)
    log.info("Loaded classifier checkpoint from step %d", state.get("step", -1))
    return clf


if __name__ == "__main__":
    main()
