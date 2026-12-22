"""
Shared classifier / self-supervised guidance for the anomaly-detection sampler.

This module centralises the ``cond_fn`` used by both
``scripts/classifier_sample_known.py`` and the eval phase of
``scripts/train_pipeline.py`` so they cannot drift apart, and adds two
enhancements on top of the vanilla Wolleb et al. (2022) classifier guidance:

  * Uncertainty-weighted guidance (Monte-Carlo Dropout)
      Run the classifier ``mc_samples`` times with dropout *active* at inference.
      The averaged gradient denoises the guidance direction, while the predictive
      entropy of the mean soft-max is used to *shrink* the guidance scale where
      the healthy/diseased prediction is uncertain (conservative reconstruction).

  * DINO-v2 self-supervised guidance (see ``dino_guidance.DinoGuidance``)
      A frozen DINO-v2 backbone + a light linear probe provides an additional
      ``grad log p(healthy)`` signal computed on the clean x0 estimate.

The returned ``cond_fn`` obeys the contract expected by
``GaussianDiffusion.condition_mean`` / ``condition_score2``:

    cond_fn(x, t, y=None, pred_xstart=None, **kwargs) -> (raw_grad, scaled_grad)

``raw_grad`` is the (unscaled) gradient kept for saliency visualisation;
``scaled_grad`` is what the diffusion math actually uses.
"""

import math

import torch as th
import torch.nn.functional as F


def enable_mc_dropout(module):
    """Put only Dropout layers into train() mode, leave the rest in eval().

    This is the standard MC-Dropout trick: BatchNorm/attention stay
    deterministic while dropout keeps sampling at inference time.
    """
    n = 0
    for m in module.modules():
        if m.__class__.__name__.startswith("Dropout"):
            m.train()
            n += 1
    return n


def _classifier_grad(classifier, x_in, t, y):
    """grad_x log p(y | x_t) for a single forward pass."""
    logits = classifier(x_in, t)
    log_probs = F.log_softmax(logits, dim=-1)
    selected = log_probs[range(len(logits)), y.view(-1)]
    grad = th.autograd.grad(selected.sum(), x_in, retain_graph=False)[0]
    return grad, logits


def _mc_dropout_grad(classifier, x_in, t, y, mc_samples, scale_min, scale_max):
    """Averaged guidance gradient + per-sample uncertainty weight in [scale_min, scale_max].

    The weight is high (-> scale_max) when the classifier is confident and low
    (-> scale_min) when its prediction is uncertain (high predictive entropy).
    """
    grads = []
    probs = []
    for _ in range(mc_samples):
        g, logits = _classifier_grad(classifier, x_in, t, y)
        grads.append(g)
        probs.append(F.softmax(logits, dim=-1).detach())
    grad = th.stack(grads, dim=0).mean(dim=0)

    # mean predictive distribution over the MC samples -> entropy (nats)
    p_mean = th.stack(probs, dim=0).mean(dim=0).clamp_min(1e-8)   # [N, 2]
    entropy = -(p_mean * p_mean.log()).sum(dim=-1)               # [N]
    h_norm = (entropy / math.log(p_mean.shape[-1])).clamp(0.0, 1.0)  # [0,1]
    weight = scale_max - (scale_max - scale_min) * h_norm        # [N]
    weight = weight.view(-1, *([1] * (grad.dim() - 1)))          # broadcast
    return grad, weight


def make_guidance_fn(
    classifier=None,
    classifier_scale=100.0,
    *,
    uncertainty_guidance=False,
    mc_samples=1,
    guidance_scale_min=0.25,
    guidance_scale_max=1.0,
    guidance_source="classifier",
    dino_guide=None,
    dino_scale=None,
):
    """Build a ``cond_fn`` for classifier / DINO / combined guidance.

    Args:
        classifier: noised EncoderUNetModel (binary healthy/diseased logits).
        classifier_scale: base guidance strength s in ``s * grad``.
        uncertainty_guidance: enable MC-Dropout uncertainty weighting.
        mc_samples: number of stochastic forward passes (>=2 to be meaningful).
        guidance_scale_min/max: fraction of classifier_scale used at maximum /
            minimum predictive uncertainty.
        guidance_source: 'classifier' | 'dino' | 'both'.
        dino_guide: a ``DinoGuidance`` instance (required for 'dino'/'both').
        dino_scale: guidance strength for the DINO term (defaults to
            classifier_scale when None).
    """
    if guidance_source in ("dino", "both") and dino_guide is None:
        raise ValueError(f"guidance_source={guidance_source!r} requires a dino_guide instance")
    if guidance_source in ("classifier", "both") and classifier is None:
        raise ValueError(f"guidance_source={guidance_source!r} requires a classifier")
    if dino_scale is None:
        dino_scale = classifier_scale

    use_clf = guidance_source in ("classifier", "both")
    use_dino = guidance_source in ("dino", "both")

    if uncertainty_guidance and classifier is not None and mc_samples > 1:
        enable_mc_dropout(classifier)

    def cond_fn(x, t, y=None, pred_xstart=None, **kwargs):
        assert y is not None, "guidance requires the target class y (0=healthy)"
        with th.enable_grad():
            total = th.zeros_like(x)
            raw = th.zeros_like(x)

            if use_clf:
                x_in = x.detach().requires_grad_(True)
                if uncertainty_guidance and mc_samples > 1:
                    g, weight = _mc_dropout_grad(
                        classifier, x_in, t, y, mc_samples,
                        guidance_scale_min, guidance_scale_max,
                    )
                    raw = raw + g
                    total = total + classifier_scale * weight * g
                else:
                    g, _ = _classifier_grad(classifier, x_in, t, y)
                    raw = raw + g
                    total = total + classifier_scale * g

            if use_dino:
                # Guide on the clean x0 estimate when available (DINO expects
                # natural-looking images, not the noisy x_t).
                g_dino = dino_guide.grad(x, t, y, pred_xstart=pred_xstart)
                raw = raw + g_dino
                total = total + dino_scale * g_dino

            return raw, total

    return cond_fn


def make_classifier_cond_fn(classifier, classifier_scale):
    """Backward-compatible vanilla classifier guidance (no MC / DINO)."""
    return make_guidance_fn(classifier=classifier, classifier_scale=classifier_scale)
