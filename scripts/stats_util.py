"""Patient-clustered resampling statistics shared by the paper analyses.

Every per-image quantity in the paper comes from images nested in patients, so
intervals resample *patients* and keep all of a patient's images together.

    cluster_boot(X, groups, f)   percentile + BCa interval of f(column means)
    sign_flip(d)                 paired two-sided sign-flip permutation p-value

`X` is an (n_images, k) array of per-image columns. A bootstrap draw resamples
clusters with replacement; the column means of the drawn images are passed to
`f`, which maps a (..., k) array of means to a (...) array of statistics. So one
helper covers a plain mean, a difference of two policies, or a ratio such as
gap recovery. With `weight="patient"` each patient counts once (the mean of its
images first), which is the patient-weighted version of the same statistic.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

N_BOOT = 10000
RNG_SEED = 1234


def _cluster_sums(X, groups, weight):
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    _, g = np.unique(np.asarray(groups), return_inverse=True)
    C = g.max() + 1
    sums = np.zeros((C, X.shape[1]))
    np.add.at(sums, g, X)
    cnt = np.bincount(g, minlength=C).astype(float)
    if weight == "patient":
        sums = sums / cnt[:, None]
        cnt = np.ones(C)
    return sums, cnt


def cluster_boot(X, groups, f=None, n_boot=N_BOOT, seed=RNG_SEED, alpha=0.05,
                 weight="image", return_boot=False):
    """Point estimate, percentile CI and BCa CI of f(mean of X columns).

    weight="image": images weighted equally (the paper's per-image numbers).
    weight="patient": patients weighted equally.
    return_boot=True also returns the raw draws (unfiltered, length n_boot), so
    callers can combine independent datasets draw by draw (macro averages).
    """
    if f is None:
        f = lambda m: m[..., 0]  # noqa: E731
    sums, cnt = _cluster_sums(X, groups, weight)
    C = len(cnt)
    theta = float(f(sums.sum(0) / cnt.sum()))

    rng = np.random.default_rng(seed)
    w = rng.multinomial(C, np.full(C, 1.0 / C), size=n_boot).astype(float)
    raw = f((w @ sums) / (w @ cnt)[:, None])
    boot = raw[np.isfinite(raw)]
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])

    # BCa: bias from the bootstrap distribution, acceleration from the
    # leave-one-cluster-out jackknife.
    jk = f((sums.sum(0) - sums) / (cnt.sum() - cnt)[:, None])
    prop = (np.sum(boot < theta) + 0.5 * np.sum(boot == theta)) / len(boot)
    z0 = stats.norm.ppf(np.clip(prop, 1e-6, 1 - 1e-6))
    dj = jk.mean() - jk
    den = 6.0 * (np.sum(dj ** 2) ** 1.5)
    a = float(np.sum(dj ** 3) / den) if den > 0 else 0.0
    z = stats.norm.ppf([alpha / 2, 1 - alpha / 2])
    adj = stats.norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))
    blo, bhi = np.percentile(boot, 100 * adj)
    out = dict(est=theta, ci95=[float(lo), float(hi)], bca95=[float(blo), float(bhi)],
               n_clusters=int(C), n_images=int(np.asarray(groups).shape[0]),
               weight=weight)
    if return_boot:
        return out, raw
    return out


def interval(draws, est, alpha=0.05):
    """Percentile interval for draws combined across datasets (no BCa)."""
    draws = np.asarray(draws, float)
    draws = draws[np.isfinite(draws)]
    lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return dict(est=float(est), ci95=[float(lo), float(hi)])


def sign_flip(d, n_perm=N_BOOT, seed=RNG_SEED):
    """Two-sided paired sign-flip permutation p-value for mean(d) != 0.

    `d` holds one paired difference per independent unit (per patient).
    """
    d = np.asarray(d, float)
    obs = abs(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return float((np.sum(null >= obs - 1e-12) + 1) / (n_perm + 1))


def patient_diffs(a, b, groups):
    """Per-patient mean of a - b (patients sorted by id)."""
    sums, cnt = _cluster_sums(np.asarray(a, float) - np.asarray(b, float),
                              groups, "image")
    return sums[:, 0] / cnt
