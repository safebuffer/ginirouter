"""Single source of truth for every number reported in the paper.

Reads the frozen expanded-N TEST-split per-image records straight out of the
per-arm ``metrics.json`` files, recomputes patient-level aggregates, paired
significance tests, bootstrap CIs, per-image oracle/regret analyses, lesion-size
stratification, validation hyper-parameter sweeps and inference cost, then emits

    outputs/analysis.json    machine-readable fact base
    outputs/tables/*.tex     LaTeX tables

Read-only with respect to the experiment artifacts.
"""
from __future__ import annotations

import json
import math
import os
from collections import OrderedDict, defaultdict

import numpy as np
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUTDIR = os.path.join(ROOT, "outputs")
TABDIR = os.path.join(OUTDIR, "tables")
os.makedirs(TABDIR, exist_ok=True)

RNG_SEED = 1234
N_BOOT = 10000

DATASETS = OrderedDict([
    ("brats", dict(label="BraTS", modality="Brain MRI", gt="real tumour mask",
                   run="records/brats/run_20260624_125855_TEST",
                   sweep_run="records/brats/run_20260624_125855",
                   guidance_sweep="classifier_scale")),
    ("spider", dict(label="SPIDER", modality="Spine MRI", gt="synthetic lesion",
                    run="records/spider/run_20260624_123440_TEST",
                    sweep_run="records/spider/run_20260624_123440",
                    guidance_sweep="cfg_scale")),
    ("chexpert", dict(label="CheXpert", modality="Chest X-ray", gt="synthetic lesion",
                      run="records/chexpert/run_chexpert_cfg_TEST",
                      sweep_run="records/chexpert/run_chexpert_cfg",
                      guidance_sweep="cfg_scale")),
    ("lidc", dict(label="LIDC-IDRI", modality="Lung CT", gt="real nodule mask",
                  run="records/lidc/run_20260711_132820_TEST",
                  sweep_run="records/lidc/run_20260711_132820",
                  guidance_sweep=None)),
])

# arm key -> (eval dir, display name)
ARMS = OrderedDict([
    ("CG", ("eval_baseline", r"CG")),
    ("CG_cal", ("eval_calibrated", r"CG\,+\,cal")),
    ("CFG", ("eval_cfg", r"CFG")),
    ("CFG_cal", ("eval_cfg_calibrated", r"CFG\,+\,cal")),
    ("Router", ("eval_fused_select_sig", r"\textsc{GiniRoute} (ours)")),
    ("AnoDDPM", ("eval_anoddpm", r"AnoDDPM")),
    ("AutoDDPM", ("eval_autoddpm", r"AutoDDPM")),
])

METRICS = ["dice", "best_dice", "auroc", "auprc"]
FIELD = {"dice": "dice", "best_dice": "best_dice",
         "auroc": "auroc_brain", "auprc": "auprc_brain"}


# --------------------------------------------------------------------------- io
def load_arm(ds: str, arm: str):
    """Return (per_sample list, summary dict) for one dataset/arm."""
    d = DATASETS[ds]
    path = os.path.join(ROOT, d["run"], ARMS[arm][0], "metrics.json")
    with open(path) as f:
        blob = json.load(f)
    return blob["per_sample"], blob["summary"]


def patient_means(per_sample, field):
    """Mean of `field` per patient (slice -> patient aggregation)."""
    acc = defaultdict(list)
    for r in per_sample:
        v = r.get(field)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        acc[r["patient"]].append(float(v))
    return {p: float(np.mean(v)) for p, v in acc.items()}


def image_values(per_sample, field):
    out = {}
    for r in per_sample:
        v = r.get(field)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        out[r["stem"]] = float(v)
    return out


# ------------------------------------------------------------------ statistics
def boot_ci(x, n_boot=N_BOOT, seed=RNG_SEED, alpha=0.05):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def paired_test(a, b, n_boot=N_BOOT, seed=RNG_SEED):
    """Paired two-sided Wilcoxon + bootstrap CI + Cohen's d_z on a-b."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = a - b
    n = len(d)
    if np.allclose(d, 0):
        return dict(n=n, mean_diff=0.0, median_diff=0.0, ci95=[0.0, 0.0],
                    p=1.0, stat=0.0, dz=0.0, identical=True)
    try:
        stat, p = stats.wilcoxon(a, b, zero_method="pratt", alternative="two-sided")
    except ValueError:
        stat, p = float("nan"), 1.0
    sd = d.std(ddof=1)
    return dict(n=n, mean_diff=float(d.mean()), median_diff=float(np.median(d)),
                ci95=list(boot_ci(d, n_boot, seed)), p=float(p), stat=float(stat),
                dz=float(d.mean() / sd) if sd > 0 else 0.0, identical=False,
                frac_a_gt_b=float((d > 0).mean()))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (order preserved)."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, float)
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * pvals[i]
        running = max(running, val)
        adj[i] = min(1.0, running)
    return adj.tolist()


# ------------------------------------------------------------------- main grid
def build_grid():
    grid = {}
    for ds in DATASETS:
        per_arm = {}
        summaries = {}
        for arm in ARMS:
            ps, sm = load_arm(ds, arm)
            per_arm[arm] = ps
            summaries[arm] = sm
        # patient-level vectors aligned on the common patient set
        common = None
        pat = {}
        for arm in ARMS:
            pm = patient_means(per_arm[arm], "dice")
            pat[arm] = pm
            common = set(pm) if common is None else (common & set(pm))
        common = sorted(common)

        arms_out = {}
        for arm in ARMS:
            entry = {"n_patients": len(common),
                     "n_images": len(per_arm[arm])}
            for m in METRICS:
                pm = patient_means(per_arm[arm], FIELD[m])
                v = np.array([pm[p] for p in common if p in pm], float)
                lo, hi = boot_ci(v)
                entry[m] = dict(mean=float(v.mean()), std=float(v.std(ddof=1)),
                                median=float(np.median(v)), ci95=[lo, hi], n=len(v))
            entry["eval_seconds"] = summaries[arm].get("eval_seconds")
            arms_out[arm] = entry

        grid[ds] = dict(patients=common, arms=arms_out,
                        per_arm_patient_dice={a: {p: pat[a][p] for p in common}
                                              for a in ARMS},
                        summaries={a: {k: summaries[a].get(k) for k in
                                       ("n_evaluated", "n_patients", "eval_split",
                                        "noise_level", "classifier_scale",
                                        "eval_seconds", "size_stratified")}
                                   for a in ARMS})
    return grid


def vec(grid, ds, arm, metric):
    ps, _ = load_arm(ds, arm)
    pm = patient_means(ps, FIELD[metric])
    return np.array([pm[p] for p in grid[ds]["patients"]], float)


def build_significance(grid):
    """Primary paired comparisons per dataset, per metric, Holm-corrected."""
    out = {}
    for ds in DATASETS:
        best_fixed = "CG" if (grid[ds]["arms"]["CG"]["dice"]["mean"] >=
                              grid[ds]["arms"]["CFG"]["dice"]["mean"]) else "CFG"
        worst_fixed = "CFG" if best_fixed == "CG" else "CG"
        pairs = OrderedDict([
            ("CG_vs_CFG", ("CG", "CFG")),
            ("router_vs_best_fixed", ("Router", best_fixed)),
            ("router_vs_worst_fixed", ("Router", worst_fixed)),
            ("router_vs_anoddpm", ("Router", "AnoDDPM")),
            ("router_vs_autoddpm", ("Router", "AutoDDPM")),
            ("cal_vs_CG", ("CG_cal", "CG")),
            ("cfgcal_vs_CFG", ("CFG_cal", "CFG")),
        ])
        per_metric = {}
        for m in METRICS:
            res = {}
            for name, (a, b) in pairs.items():
                res[name] = paired_test(vec(grid, ds, a, m), vec(grid, ds, b, m))
            keys = list(res)
            adj = holm([res[k]["p"] for k in keys])
            for k, q in zip(keys, adj):
                res[k]["p_holm"] = float(q)
            per_metric[m] = res
        out[ds] = dict(best_fixed=best_fixed, worst_fixed=worst_fixed,
                       n_patients=len(grid[ds]["patients"]), tests=per_metric)
    return out


# ------------------------------------------------- per-image oracle and regret
def build_oracle():
    """Per-image router-vs-oracle analysis; ties counted as correct picks."""
    out = {}
    pooled = dict(correct=0, n=0)
    for ds in DATASETS:
        cg_ps, _ = load_arm(ds, "CG")
        cfg_ps, _ = load_arm(ds, "CFG")
        r_ps, _ = load_arm(ds, "Router")
        cg = image_values(cg_ps, "dice")
        cfg = image_values(cfg_ps, "dice")
        rd = image_values(r_ps, "dice")
        pick = {r["stem"]: r.get("fuse_w_cg") for r in r_ps}
        stems = sorted(set(cg) & set(cfg) & set(rd))
        CG = np.array([cg[s] for s in stems])
        CFG = np.array([cfg[s] for s in stems])
        R = np.array([rd[s] for s in stems])
        PICK_CG = np.array([bool(pick[s] is not None and pick[s] >= 0.5) for s in stems])

        worst = np.minimum(CG, CFG)
        oracle = np.maximum(CG, CFG)
        random_sel = 0.5 * (CG + CFG)
        chosen = np.where(PICK_CG, CG, CFG)
        cg_better = CG >= CFG
        tie = np.isclose(CG, CFG)
        correct = tie | (PICK_CG == cg_better)
        gap = float(oracle.mean() - worst.mean())

        def regret(x):
            return float((oracle - x).mean())

        out[ds] = dict(
            n_images=len(stems),
            mean_CG=float(CG.mean()), mean_CFG=float(CFG.mean()),
            worst_fixed=float(worst.mean()), best_single=float(max(CG.mean(), CFG.mean())),
            random_selector=float(random_sel.mean()),
            router=float(chosen.mean()), router_reported=float(R.mean()),
            oracle=float(oracle.mean()), oracle_vs_worst_gap=gap,
            gap_recovery=(float((chosen.mean() - worst.mean()) / gap) if gap > 1e-9 else None),
            pick_accuracy=float(correct.mean()),
            pick_accuracy_where_differ=(float(correct[~tie].mean()) if (~tie).any() else None),
            frac_picked_CG=float(PICK_CG.mean()), frac_tied=float(tie.mean()),
            frac_cg_better=float(cg_better.mean()),
            router_regret_per_image=dict(
                frac_zero=float((oracle - chosen <= 1e-9).mean()),
                frac_le_005=float((oracle - chosen <= 0.05).mean()),
                p95=float(np.percentile(oracle - chosen, 95)),
                max=float((oracle - chosen).max())),
            regret=dict(CG=regret(CG), CFG=regret(CFG), worst=regret(worst),
                        random=regret(random_sel), router=regret(chosen), oracle=0.0),
            regret_normalised=dict(
                CG=(regret(CG) / gap if gap > 1e-9 else None),
                CFG=(regret(CFG) / gap if gap > 1e-9 else None),
                random=(regret(random_sel) / gap if gap > 1e-9 else None),
                router=(regret(chosen) / gap if gap > 1e-9 else None)),
        )
        if ds != "lidc":
            pooled["correct"] += float(correct.sum())
            pooled["n"] += len(stems)
    out["_pooled_real3"] = dict(n_images=pooled["n"],
                                pick_accuracy=pooled["correct"] / pooled["n"])
    # min-max (worst-case across datasets) normalised regret per policy
    pol = ["CG", "CFG", "random", "router"]
    worst_case = {}
    for p in pol:
        vals = [out[ds]["regret_normalised"][p] for ds in DATASETS
                if out[ds]["regret_normalised"][p] is not None]
        worst_case[p] = float(max(vals))
    out["_worst_case_normalised_regret"] = worst_case
    return out


# ---------------------------------------------------------- lesion-size strata
SIZE_BINS = [(0, 200, r"$\leq$200"), (200, 1000, r"200--1000"), (1000, 10 ** 9, r"$>$1000")]


def build_size_strata():
    out = {}
    for ds in DATASETS:
        area = {}
        cg_ps, _ = load_arm(ds, "CG")
        for r in cg_ps:
            area[r["stem"]] = float(r.get("anomaly_area_gt") or 0.0)
        per_arm = {}
        for arm in ARMS:
            ps, _ = load_arm(ds, arm)
            dv = image_values(ps, "dice")
            rows = {}
            for lo, hi, lab in SIZE_BINS:
                v = [dv[s] for s in dv if s in area and lo < area[s] <= hi]
                rows[lab] = dict(n=len(v), dice=(float(np.mean(v)) if v else None))
            per_arm[arm] = rows
        # oracle / router gap per bin
        out[ds] = dict(bins=[b[2] for b in SIZE_BINS], arms=per_arm,
                       area_quantiles=dict(
                           q25=float(np.percentile(list(area.values()), 25)),
                           median=float(np.median(list(area.values()))),
                           q75=float(np.percentile(list(area.values()), 75)),
                           mean=float(np.mean(list(area.values())))))
    return out


# ----------------------------------------------------------- val sweeps / cost
SWEEP_DIRS = {
    "brats": dict(guidance=[("eval_baseline_ks50p0", 50.0), ("eval_baseline_ks100p0", 100.0),
                            ("eval_baseline_ks150p0", 150.0), ("eval_baseline_ks200p0", 200.0)],
                  noise=[("eval_baseline_L250", 250), ("eval_baseline_L400", 400),
                         ("eval_baseline_L500", 500), ("eval_baseline_L600", 600),
                         ("eval_baseline_L750", 750)]),
    "spider": dict(guidance=[("eval_cfg_cs1p0", 1.0), ("eval_cfg_cs1p5", 1.5),
                             ("eval_cfg_cs2p0", 2.0), ("eval_cfg_cs2p5", 2.5),
                             ("eval_cfg_cs3p0", 3.0), ("eval_cfg_cs4p0", 4.0),
                             ("eval_cfg_cs5p0", 5.0), ("eval_cfg_cs7p0", 7.0)],
                   noise=[("eval_cfg_L250", 250), ("eval_cfg_L400", 400),
                          ("eval_cfg_L500", 500), ("eval_cfg_L600", 600),
                          ("eval_cfg_L750", 750)]),
    "chexpert": dict(guidance=[("eval_cfg_cs1p0", 1.0), ("eval_cfg_cs1p5", 1.5),
                               ("eval_cfg_cs2p0", 2.0), ("eval_cfg_cs2p5", 2.5),
                               ("eval_cfg_cs3p0", 3.0), ("eval_cfg_cs4p0", 4.0),
                               ("eval_cfg_cs5p0", 5.0), ("eval_cfg_cs7p0", 7.0)],
                     noise=[("eval_cfg_L250", 250), ("eval_cfg_L400", 400),
                            ("eval_cfg_L500", 500), ("eval_cfg_L600", 600),
                            ("eval_cfg_L750", 750)]),
}


def build_sweeps():
    out = {}
    for ds, cfg in SWEEP_DIRS.items():
        base = os.path.join(ROOT, DATASETS[ds]["sweep_run"])
        res = {}
        for kind, entries in cfg.items():
            pts = []
            for sub, x in entries:
                p = os.path.join(base, sub, "metrics.json")
                if not os.path.exists(p):
                    continue
                with open(p) as f:
                    s = json.load(f)["summary"]
                pts.append(dict(x=x, dice=s.get("patient_dice_mean"),
                                auprc=s.get("patient_auprc_brain_mean"),
                                auroc=s.get("patient_auroc_brain_mean"),
                                split=s.get("eval_split"), n=s.get("n_patients")))
            res[kind] = pts
        out[ds] = res
    return out


def build_cost():
    out = {}
    for ds in DATASETS:
        row = {}
        for arm in ARMS:
            _, sm = load_arm(ds, arm)
            sec = sm.get("eval_seconds")
            n = sm.get("n_evaluated") or 0
            row[arm] = dict(eval_seconds=sec, n_images=n,
                            sec_per_image=(sec / n if sec and n else None))
        out[ds] = row
    return out


def build_cost_pooled(cost):
    """Cost per image averaged over datasets, and relative to a CFG pass.

    Mirrors exactly what tab_cost() prints, so the prose, the table and the
    QA harness read one number.
    """
    base = float(np.mean([cost[d]["CFG"]["sec_per_image"] for d in DATASETS]))
    out = {}
    for arm in ARMS:
        vals = [cost[d][arm]["sec_per_image"] for d in DATASETS]
        if any(v is None for v in vals):
            continue
        s = float(np.mean(vals))
        out[arm] = dict(seconds_per_image=round(s, 4),
                        relative_to_cfg=round(s / base, 4))
    return out


def build_gain_mismatch():
    """Residual-energy ratio between the two branches.

    The reconstruction MSE is a proxy for the overall magnitude (gain) of an
    anomaly map. A branch-dependent gain is exactly what makes non
    scale-invariant selection statistics incomparable across paradigms.
    """
    out = {}
    for ds in DATASETS:
        cg = image_values(load_arm(ds, "CG")[0], "recon_mse")
        cfg = image_values(load_arm(ds, "CFG")[0], "recon_mse")
        stems = sorted(set(cg) & set(cfg))
        a = np.array([cg[s] for s in stems])
        b = np.array([cfg[s] for s in stems])
        ratio = b / np.maximum(a, 1e-12)
        out[ds] = dict(n=len(stems), mean_mse_CG=float(a.mean()),
                       mean_mse_CFG=float(b.mean()),
                       ratio_mean=float(ratio.mean()),
                       ratio_median=float(np.median(ratio)),
                       ratio_iqr=[float(np.percentile(ratio, 25)),
                                  float(np.percentile(ratio, 75))])
    return out


def build_detection():
    p = os.path.join(ROOT, "records/chexpert/run_chexpert_cfg/eval_detection/metrics.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        s = json.load(f)["summary"]
    return dict(image_detection_auroc=s.get("image_detection_auroc"),
                n_patients=s.get("n_patients"), split=s.get("eval_split"))


# ------------------------------------------------------------- LaTeX emission
def fmt(x, nd=3, dash="--"):
    if x is None or (isinstance(float(x) if isinstance(x, (int, float)) else 0, float)
                     and isinstance(x, float) and math.isnan(x)):
        return dash
    return f"{x:.{nd}f}"


def pfmt(p):
    if p is None:
        return "--"
    if p >= 0.05:
        return f"{p:.2f}"
    if p >= 1e-4:
        return f"{p:.1e}".replace("e-0", r"{\times}10^{-").replace("e-", r"{\times}10^{-") + "}"
    m, e = f"{p:.0e}".split("e")
    return f"${m}{{\\times}}10^{{{int(e)}}}$"


def sci(p):
    """LaTeX math for a p-value."""
    if p is None:
        return "--"
    if p >= 0.05:
        return f"${p:.2f}$"
    if p >= 0.001:
        return f"${p:.3f}$"
    m, e = f"{p:.0e}".split("e")
    return f"$_{{}}{m}\\!\\times\\!10^{{{int(e)}}}$".replace("_{}", "")


def write(name, text):
    path = os.path.join(TABDIR, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print("  wrote", os.path.relpath(path, ROOT))


def bold_max(values, fmt_fn=None, mode="max"):
    """Format a row/column of numbers with the extremum in bold.

    Bold marks the best *value*, never the proposed method: a reader who reads
    bold as "winner" must not be misled on cells where a baseline wins.
    """
    fmt_fn = fmt_fn or fmt
    finite = [v for v in values if v is not None]
    if not finite:
        return ["--" for _ in values]
    target = max(finite) if mode == "max" else min(finite)
    out = []
    for v in values:
        if v is None:
            out.append("--")
        elif abs(v - target) < 5e-4:      # equal at the printed precision
            out.append(r"\textbf{%s}" % fmt_fn(v))
        else:
            out.append(fmt_fn(v))
    return out


def tab_main(grid, sig):
    """Main results table: all arms x 4 datasets, Dice with 95% CI."""
    rows = ("AnoDDPM", "AutoDDPM", "CG", "CG_cal", "CFG", "CFG_cal", "Router")
    # Column maxima over every arm, so bold means "best Dice in this column".
    colmax = {d: max(grid[d]["arms"][a]["dice"]["mean"] for a in rows)
              for d in DATASETS}

    def cell(d, arm):
        e = grid[d]["arms"][arm]["dice"]
        val = fmt(e["mean"])
        if abs(e["mean"] - colmax[d]) < 5e-4:
            val = r"\textbf{%s}" % val
        s = r"%s \tiny{[%s, %s]}" % (val, fmt(e["ci95"][0]), fmt(e["ci95"][1]))
        # Underline the better of the two *uncalibrated* fixed paradigms.
        if arm in ("CG", "CFG") and arm == sig[d]["best_fixed"]:
            s = r"\underline{%s}" % s
        return s

    L = [r"\begin{tabular}{l" + "c" * len(DATASETS) + "}", r"\toprule",
         "Method & " + " & ".join(DATASETS[d]["label"] for d in DATASETS) + r" \\",
         " & " + " & ".join(f"($N{{=}}{grid[d]['arms']['CG']['n_patients']}$)"
                            for d in DATASETS) + r" \\",
         r"\midrule",
         r"\multicolumn{%d}{l}{\emph{External reconstruction baselines}} \\"
         % (len(DATASETS) + 1)]
    for arm in ("AnoDDPM", "AutoDDPM"):
        L.append(f"{ARMS[arm][1]} & " +
                 " & ".join(cell(d, arm) for d in DATASETS) + r" \\")
    L.append(r"\midrule")
    L.append(r"\multicolumn{%d}{l}{\emph{Fixed guidance paradigm}} \\"
             % (len(DATASETS) + 1))
    for arm in ("CG", "CG_cal", "CFG", "CFG_cal"):
        L.append(f"{ARMS[arm][1]} & " +
                 " & ".join(cell(d, arm) for d in DATASETS) + r" \\")
    L.append(r"\midrule")
    L.append(f"{ARMS['Router'][1]} & " +
             " & ".join(cell(d, "Router") for d in DATASETS) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_main.tex", "\n".join(L) + "\n")


def tab_flip(grid, sig):
    L = [r"\begin{tabular}{llccccc}", r"\toprule",
         (r"Dataset & Modality & CG & CFG & $\Delta$(CG$-$CFG) & $d_z$ & "
          r"$p_{\mathrm{Holm}}$ \\"),
         r"\midrule"]
    for d in DATASETS:
        t = sig[d]["tests"]["dice"]["CG_vs_CFG"]
        cg = grid[d]["arms"]["CG"]["dice"]["mean"]
        cfg = grid[d]["arms"]["CFG"]["dice"]["mean"]
        cgs = r"\textbf{%s}" % fmt(cg) if cg > cfg else fmt(cg)
        cfgs = r"\textbf{%s}" % fmt(cfg) if cfg > cg else fmt(cfg)
        L.append("%s ($N{=}%d$) & %s & %s & %s & $%+.3f$ & $%+.2f$ & %s \\\\" % (
            DATASETS[d]["label"], sig[d]["n_patients"], DATASETS[d]["modality"],
            cgs, cfgs, t["mean_diff"], t["dz"], sci(t["p_holm"])))
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_flip.tex", "\n".join(L) + "\n")


def tab_router_sig(sig):
    L = [r"\begin{tabular}{llrrrl}", r"\toprule",
         (r"Dataset & Comparison & $\Delta$Dice & 95\% CI & $d_z$ & "
          r"$p_{\mathrm{Holm}}$ \\"), r"\midrule"]
    pretty = OrderedDict([
        ("router_vs_best_fixed", r"vs.\ best fixed paradigm"),
        ("router_vs_worst_fixed", r"vs.\ worst fixed paradigm"),
        ("router_vs_anoddpm", r"vs.\ AnoDDPM"),
        ("router_vs_autoddpm", r"vs.\ AutoDDPM"),
    ])
    for d in DATASETS:
        first = True
        for k, lab in pretty.items():
            t = sig[d]["tests"]["dice"][k]
            name = DATASETS[d]["label"] if first else ""
            first = False
            L.append("%s & %s & $%+.3f$ & $[%+.3f, %+.3f]$ & $%+.2f$ & %s \\\\" % (
                name, lab, t["mean_diff"], t["ci95"][0], t["ci95"][1], t["dz"],
                sci(t["p_holm"])))
        if d != list(DATASETS)[-1]:
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_router_sig.tex", "\n".join(L) + "\n")


def tab_oracle(oracle):
    L = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
         (r"Dataset & $M$ & worst & random & \textsc{GiniRoute} & best-fixed & "
          r"oracle & $\rho$ & acc. \\"), r"\midrule"]
    for d in DATASETS:
        o = oracle[d]
        # Bold the best *realisable* policy; the oracle is an upper bound, not
        # a competitor, so it is excluded from the comparison.
        realisable = bold_max([o["worst_fixed"], o["random_selector"],
                               o["router"], o["best_single"]])
        L.append("%s & %d & %s & %s & %s & %s & %s & %s & %s \\\\" % (
            DATASETS[d]["label"], o["n_images"], realisable[0], realisable[1],
            realisable[2], realisable[3], fmt(o["oracle"]),
            (r"%.0f\%%" % (100 * o["gap_recovery"])) if o["gap_recovery"] else "--",
            r"%.0f\%%" % (100 * o["pick_accuracy"])))
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_oracle.tex", "\n".join(L) + "\n")


def tab_regret(oracle):
    L = [r"\begin{tabular}{@{}l" + "r" * len(DATASETS) + r"r@{}}", r"\toprule",
         ("Policy & " + " & ".join(DATASETS[d]["label"] for d in DATASETS) +
          r" & \textbf{worst} \\"), r"\midrule"]
    rows = [("Always CG", "CG"), ("Always CFG", "CFG"),
            ("Random pick", "random"), (r"\textsc{GiniRoute}", "router")]
    wc = oracle["_worst_case_normalised_regret"]
    # Regret is a loss: bold the column minimum among the realisable policies.
    colmin = {d: min(oracle[d]["regret_normalised"][k] for _, k in rows
                     if oracle[d]["regret_normalised"][k] is not None)
              for d in DATASETS}
    wcmin = min(wc[k] for _, k in rows)
    for lab, key in rows:
        cells = []
        for d in DATASETS:
            v = oracle[d]["regret_normalised"][key]
            if v is None:
                cells.append("--")
            else:
                cells.append(r"\textbf{%.2f}" % v if abs(v - colmin[d]) < 5e-3
                             else r"%.2f" % v)
        w = (r"\textbf{%.2f}" % wc[key] if abs(wc[key] - wcmin) < 5e-3
             else r"%.2f" % wc[key])
        L.append(f"{lab} & " + " & ".join(cells) + f" & {w} " + r"\\")
    L += [r"\midrule", r"Oracle (bound) & " +
          " & ".join(["0.00"] * len(DATASETS)) + r" & 0.00 \\",
          r"\bottomrule", r"\end{tabular}"]
    write("tab_regret.tex", "\n".join(L) + "\n")


def tab_signal_ablation():
    with open(os.path.join(ROOT, "records", "benchmark.json")) as f:
        ab = json.load(f)["expanded_n_grid"]["selector_signal_ablation"]
    order = ["neg_entropy", "top1pct_mass", "gini", "kurtosis", "variance", "max"]
    pretty = {"gini": r"\textbf{Gini} (ours)", "neg_entropy": "Negative entropy",
              "top1pct_mass": r"Top-1\% mass", "kurtosis": "Kurtosis",
              "variance": "Variance", "max": "Maximum response"}
    fam = {"gini": "concentration", "neg_entropy": "concentration",
           "top1pct_mass": "concentration", "kurtosis": "concentration",
           "variance": "spread", "max": "magnitude"}
    dss = ["brats", "spider", "chexpert", "lidc"]
    L = [r"\begin{tabular}{llcccccc}", r"\toprule",
         (r"\multirow{2}{*}{Selection signal} & \multirow{2}{*}{Family} & "
          r"\multicolumn{4}{c}{Gap recovery $\rho$ per dataset} & "
          r"\multicolumn{2}{c}{Pooled} \\"),
         r"\cmidrule(lr){3-6}\cmidrule(lr){7-8}",
         (r" & & " + " & ".join(DATASETS[d]["label"] for d in dss) +
          r" & $\rho$ & acc. \\"), r"\midrule"]
    for s in order:
        cells = []
        for d in dss:
            r = ab["per_dataset"][d]["signals"][s]["recovery_frac_of_gap"]
            cells.append(r"%.2f" % r)
        po = ab["pooled"]["signals"][s]
        row = "%s & %s & %s & %.2f & %.0f\\%% \\\\" % (
            pretty[s], fam[s], " & ".join(cells), po["recovery_frac_of_gap"],
            100 * po["pick_accuracy_vs_oracle"])
        L.append(row)
        if s == "kurtosis":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_signal_ablation.tex", "\n".join(L) + "\n")


def tab_secondary(grid):
    """AUROC / AUPRC table (pixel-level, patient-averaged)."""
    L = [r"\begin{tabular}{l" + "cc" * len(DATASETS) + "}", r"\toprule",
         (r"\multirow{2}{*}{Method} & " + " & ".join(
             r"\multicolumn{2}{c}{%s}" % DATASETS[d]["label"] for d in DATASETS) + r" \\")]
    L.append("".join(r"\cmidrule(lr){%d-%d}" % (2 + 2 * i, 3 + 2 * i)
                     for i in range(len(DATASETS))))
    L.append(" & " + " & ".join(["AUROC & AUPRC"] * len(DATASETS)) + r" \\")
    L.append(r"\midrule")
    rows = ("AnoDDPM", "AutoDDPM", "CG", "CG_cal", "CFG", "CFG_cal", "Router")
    # Bold marks the best value in each column, not the proposed method.
    colmax = {(d, m): max(grid[d]["arms"][a][m]["mean"] for a in rows)
              for d in DATASETS for m in ("auroc", "auprc")}
    for arm in rows:
        cells = []
        for d in DATASETS:
            for m in ("auroc", "auprc"):
                v = grid[d]["arms"][arm][m]["mean"]
                s = fmt(v)
                cells.append(r"\textbf{%s}" % s
                             if abs(v - colmax[(d, m)]) < 5e-4 else s)
        L.append(f"{ARMS[arm][1]} & " + " & ".join(cells) + r" \\")
        if arm == "AutoDDPM":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_secondary.tex", "\n".join(L) + "\n")


def tab_size(size):
    L = [r"\begin{tabular}{ll" + "r" * 3 + "}", r"\toprule",
         r"Dataset & Method & \multicolumn{3}{c}{Dice by GT lesion area (px)} \\",
         r"\cmidrule(lr){3-5}",
         r" & & $\leq$200 & 200--1000 & $>$1000 \\", r"\midrule"]
    for d in DATASETS:
        counts = [size[d]["arms"]["CG"][b]["n"] for b in size[d]["bins"]]
        L.append(r"\multicolumn{2}{l}{\emph{%s} \tiny{($M$ = %s)}} \\" % (
            DATASETS[d]["label"], ", ".join(str(c) for c in counts)))
        for arm in ("CG", "CFG", "Router", "AnoDDPM", "AutoDDPM"):
            cells = []
            for b in size[d]["bins"]:
                cells.append(fmt(size[d]["arms"][arm][b]["dice"]))
            name = ARMS[arm][1]
            L.append(f" & {name} & " + " & ".join(cells) + r" \\")
        if d != list(DATASETS)[-1]:
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_size.tex", "\n".join(L) + "\n")


def tab_protocol(grid):
    with open(os.path.join(ROOT, "records", "benchmark.json")) as f:
        bm = json.load(f)
    L = [r"\begin{tabular}{@{}llcrr@{}}", r"\toprule",
         (r"Dataset & Modality & Lesion & Patients & Slices \\"),
         (r" & & masks & & \\"), r"\midrule"]
    short = {"real tumour mask": "real", "real nodule mask": "real",
             "synthetic lesion": "synthetic"}
    for d in DATASETS:
        gt = DATASETS[d]["gt"]
        L.append("%s & %s & %s & %d & %d \\\\" % (
            DATASETS[d]["label"], DATASETS[d]["modality"], short.get(gt, gt),
            grid[d]["arms"]["CG"]["n_patients"], grid[d]["arms"]["CG"]["n_images"]))
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_protocol.tex", "\n".join(L) + "\n")


def tab_cost(cost, grid, oracle):
    """Wall-clock cost per image and the worst-case Dice each policy guarantees."""
    order = ["AnoDDPM", "AutoDDPM", "CG", "CFG", "Router"]
    passes = {"AnoDDPM": r"$1{\times}$", "AutoDDPM": r"$2{\times}$",
              "CG": r"$1{\times}{+}\nabla\!\log p_\phi$", "CFG": r"$2{\times}$",
              "Router": r"$3{\times}{+}\nabla\!\log p_\phi$"}
    L = [r"\begin{tabular}{@{}lccrr@{}}", r"\toprule",
         (r"Method & U-Net & Wall clock & Rel. & "
          r"Worst-case \\"),
         (r" & evals/step & (s\,/\,image) & cost & $\tilde{R}$ \\"), r"\midrule"]
    base = float(np.mean([cost[d]["CFG"]["sec_per_image"] for d in DATASETS]))
    wc = oracle["_worst_case_normalised_regret"]
    wcmap = {"CG": wc["CG"], "CFG": wc["CFG"], "Router": wc["router"]}
    for arm in order:
        s = float(np.mean([cost[d][arm]["sec_per_image"] for d in DATASETS]))
        w = wcmap.get(arm)
        wtxt = ("--" if w is None else
                (r"\textbf{%.2f}" % w if arm == "Router" else "%.2f" % w))
        L.append("%s & %s & %.1f & $%.2f{\\times}$ & %s \\\\" % (
            ARMS[arm][1], passes[arm], s, s / base, wtxt))
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_cost.tex", "\n".join(L) + "\n")


# ---------------------------------------------------------------------- driver
def emit_tables(grid, sig, oracle, size, cost):
    print("Emitting LaTeX tables ...")
    tab_protocol(grid)
    tab_main(grid, sig)
    tab_flip(grid, sig)
    tab_router_sig(sig)
    tab_oracle(oracle)
    tab_regret(oracle)
    tab_signal_ablation()
    tab_secondary(grid)
    tab_size(size)
    tab_cost(cost, grid, oracle)


def tables_from_json():
    """Re-emit every table from the frozen analysis.json fact base.

    The raw per-image records live on the compute nodes; analysis.json is the
    archived record they were reduced to. Regenerating tables from it keeps the
    tables machine-generated when the raw artifacts are not mounted.
    """
    path = os.path.join(OUTDIR, "analysis.json")
    with open(path) as f:
        a = json.load(f)
    print("loaded", os.path.relpath(path, ROOT))
    emit_tables(a["grid"], a["significance"], a["oracle"],
                a["size_strata"], a["cost"])


def main():
    print("Building grid ...")
    grid = build_grid()
    print("Significance ...")
    sig = build_significance(grid)
    print("Oracle / regret ...")
    oracle = build_oracle()
    print("Size strata ...")
    size = build_size_strata()
    print("Sweeps ...")
    sweeps = build_sweeps()
    cost = build_cost()
    cost_pooled = build_cost_pooled(cost)
    det = build_detection()
    gain = build_gain_mismatch()

    analysis = dict(
        protocol=dict(eval_split="test", sampler="DDIM", ddim_eta=0.0,
                      noise_level=500, cfg_scale=3.0, classifier_scale=100.0,
                      n_bootstrap=N_BOOT, seed=RNG_SEED,
                      wilcoxon_zero_method="pratt",
                      multiplicity="Holm-Bonferroni within dataset x metric"),
        datasets={d: {k: v for k, v in DATASETS[d].items()} for d in DATASETS},
        arms={a: ARMS[a][1] for a in ARMS},
        grid={d: dict(arms=grid[d]["arms"], n_patients=len(grid[d]["patients"]))
              for d in grid},
        patient_dice={d: grid[d]["per_arm_patient_dice"] for d in grid},
        significance=sig, oracle=oracle, size_strata=size, sweeps=sweeps,
        cost=cost, cost_pooled=cost_pooled, detection=det, gain_mismatch=gain,
    )
    out = os.path.join(OUTDIR, "analysis.json")
    with open(out, "w") as f:
        json.dump(analysis, f, indent=2)
    print("wrote", os.path.relpath(out, ROOT))

    emit_tables(grid, sig, oracle, size, cost)

    # console summary for eyeballing
    print("\n=== Dice (patient level) ===")
    hdr = f"{'arm':26s}" + "".join(f"{DATASETS[d]['label']:>12s}" for d in DATASETS)
    print(hdr)
    for arm in ARMS:
        print(f"{arm:26s}" + "".join(
            f"{grid[d]['arms'][arm]['dice']['mean']:12.4f}" for d in DATASETS))
    print("\n=== oracle / router ===")
    for d in DATASETS:
        o = oracle[d]
        print(f"{d:10s} M={o['n_images']:4d} worst={o['worst_fixed']:.3f} "
              f"router={o['router']:.3f} best1={o['best_single']:.3f} "
              f"oracle={o['oracle']:.3f} rho={o['gap_recovery']} "
              f"acc={o['pick_accuracy']:.3f} pickCG={o['frac_picked_CG']:.2f}")
    print("pooled real-3 pick acc:", oracle["_pooled_real3"])
    print("worst-case normalised regret:", oracle["_worst_case_normalised_regret"])
    print("\n=== CG vs CFG (dice) ===")
    for d in DATASETS:
        t = sig[d]["tests"]["dice"]["CG_vs_CFG"]
        print(f"{d:10s} diff={t['mean_diff']:+.4f} dz={t['dz']:+.2f} p={t['p']:.3g} "
              f"holm={t['p_holm']:.3g}")
    print("\n=== router vs best/worst (dice) ===")
    for d in DATASETS:
        tb = sig[d]["tests"]["dice"]["router_vs_best_fixed"]
        tw = sig[d]["tests"]["dice"]["router_vs_worst_fixed"]
        print(f"{d:10s} vs best {tb['mean_diff']:+.4f} p={tb['p']:.3g} | "
              f"vs worst {tw['mean_diff']:+.4f} p={tw['p']:.3g} dz={tw['dz']:.2f}")
    print("\ndetection:", det)
    print("\n=== residual-gain mismatch (CFG/CG reconstruction MSE) ===")
    for d in DATASETS:
        g = gain[d]
        print(f"{d:10s} median ratio={g['ratio_median']:.2f} "
              f"IQR=[{g['ratio_iqr'][0]:.2f}, {g['ratio_iqr'][1]:.2f}] "
              f"mse CG={g['mean_mse_CG']:.2e} CFG={g['mean_mse_CFG']:.2e}")


if __name__ == "__main__":
    import sys
    if "--from-json" in sys.argv:
        tables_from_json()
    else:
        main()
