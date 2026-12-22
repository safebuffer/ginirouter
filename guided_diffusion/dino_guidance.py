"""
DINO-v2 self-supervised guidance for medical anomaly detection.

Instead of (or in addition to) the noised CNN classifier, we obtain the
``grad log p(healthy | x)`` guidance signal from a *frozen* DINO-v2 vision
transformer plus a tiny linear probe trained on its features. DINO-v2 provides
rich, label-free structural priors, so the probe needs only the weak slice-level
healthy/diseased labels already available in the loaders.

Key design choices (kept deliberately simple / cheap):
  * The DINO backbone is frozen; only a ``nn.Linear(feat_dim, 2)`` probe is trained.
  * BraTS has 4 MR modalities; we project them to a 3-channel DINO input with a
    fixed mapping ([FLAIR, T1ce, T2] -> RGB by default) or a learnable 1x1 conv.
  * During sampling we guide on the diffusion model's predicted x0 (``pred_xstart``)
    rather than the noisy ``x_t`` because DINO expects clean images. When
    ``pred_xstart`` is unavailable we fall back to clamping ``x_t`` to [-1, 1].

Requires internet on first use to fetch the backbone via ``torch.hub``
(``facebookresearch/dinov2``). If the hub download fails, construction raises a
clear error so the caller can fall back to classifier-only guidance.
"""

import os

import torch as th
import torch.nn as nn
import torch.nn.functional as F

from . import dist_util

# ImageNet statistics DINO-v2 was trained with.
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

# BraTS channel order produced by the loader: [t1, t1ce, t2, flair].
# FLAIR + T1ce + T2 are the most tumour-informative -> map to (R, G, B).
_BRATS_RGB_INDICES = (3, 1, 2)


def _load_dinov2(model_name):
    try:
        backbone = th.hub.load("facebookresearch/dinov2", model_name, trust_repo=True)
    except Exception as e:  # pragma: no cover - network/availability dependent
        raise RuntimeError(
            f"Failed to load DINO-v2 backbone '{model_name}' via torch.hub. "
            "Ensure the box has internet access on first run, or disable DINO "
            "guidance (--guidance_source classifier). Original error: " + repr(e)
        )
    return backbone


class DinoGuidance(nn.Module):
    """Frozen DINO-v2 backbone + linear healthy/diseased probe used as guidance."""

    def __init__(
        self,
        in_channels,
        dataset="brats",
        model_name="dinov2_vits14",
        image_size=224,
        learnable_adapter=False,
        device=None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.dataset = dataset
        self.image_size = image_size  # must be a multiple of 14 for DINO-v2
        self.device = device if device is not None else dist_util.dev()

        self.backbone = _load_dinov2(model_name).to(self.device)
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.feat_dim = int(getattr(self.backbone, "embed_dim", 384))

        # Channel adapter: BraTS (4ch) or grayscale (1ch) -> 3ch DINO input.
        self.learnable_adapter = learnable_adapter
        if learnable_adapter:
            self.adapter = nn.Conv2d(in_channels, 3, kernel_size=1, bias=True).to(self.device)
        else:
            self.adapter = None

        self.probe = nn.Linear(self.feat_dim, 2).to(self.device)

        mean = th.tensor(_IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        std = th.tensor(_IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        self.register_buffer("img_mean", mean)
        self.register_buffer("img_std", std)

    # ------------------------------------------------------------------ #
    # input adaptation
    # ------------------------------------------------------------------ #
    def _to_rgb(self, x):
        """Map an image in [-1, 1] with `in_channels` to a normalized 3ch tensor."""
        x01 = (x + 1.0) / 2.0  # -> [0, 1]
        if self.learnable_adapter:
            rgb = self.adapter(x01)
        elif self.in_channels == 1:
            rgb = x01.repeat(1, 3, 1, 1)
        elif self.in_channels >= 3:
            idx = list(_BRATS_RGB_INDICES) if self.dataset == "brats" else [0, 1, 2]
            rgb = x01[:, idx, :, :]
        else:  # 2 channels -> pad
            rgb = th.cat([x01, x01[:, :1]], dim=1)
        rgb = F.interpolate(rgb, size=(self.image_size, self.image_size),
                            mode="bilinear", align_corners=False)
        rgb = (rgb - self.img_mean) / self.img_std
        return rgb

    def _features(self, x):
        rgb = self._to_rgb(x)
        feats = self.backbone(rgb)  # DINO-v2 returns the CLS embedding [N, feat_dim]
        return feats

    # ------------------------------------------------------------------ #
    # probe training (frozen backbone)
    # ------------------------------------------------------------------ #
    def fit_probe(self, loader, *, steps, lr=1e-3, log=None, log_interval=50):
        """Train the linear probe on frozen DINO features with weak labels."""
        self.probe.train()
        params = list(self.probe.parameters())
        if self.learnable_adapter:
            self.adapter.train()
            params += list(self.adapter.parameters())
        opt = th.optim.AdamW(params, lr=lr, weight_decay=1e-4)

        step = 0
        data_iter = iter(loader)
        running_acc, running_loss = 0.0, 0.0
        while step < steps:
            try:
                images, cond, weak, _label, _stem = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                images, cond, weak, _label, _stem = next(data_iter)
            images = images.to(self.device)
            y = th.as_tensor(weak, device=self.device).long().view(-1)

            with th.no_grad():
                feats = self._features(images)  # backbone frozen -> no grad needed
            logits = self.probe(feats)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            step += 1
            running_loss += loss.item()
            running_acc += (logits.argmax(-1) == y).float().mean().item()
            if log is not None and (step % log_interval == 0 or step == steps):
                log.info("[dino-probe %d/%d] loss=%.4f acc=%.3f", step, steps,
                         running_loss / log_interval, running_acc / log_interval)
                running_loss, running_acc = 0.0, 0.0
        self.probe.eval()
        if self.learnable_adapter:
            self.adapter.eval()

    def save(self, path):
        state = {"probe": self.probe.state_dict(),
                 "feat_dim": self.feat_dim,
                 "in_channels": self.in_channels,
                 "dataset": self.dataset,
                 "image_size": self.image_size,
                 "learnable_adapter": self.learnable_adapter}
        if self.learnable_adapter:
            state["adapter"] = self.adapter.state_dict()
        th.save(state, path)

    def load(self, path, map_location=None):
        state = th.load(path, map_location=map_location or self.device)
        self.probe.load_state_dict(state["probe"])
        if self.learnable_adapter and "adapter" in state:
            self.adapter.load_state_dict(state["adapter"])

    # ------------------------------------------------------------------ #
    # guidance gradient
    # ------------------------------------------------------------------ #
    def grad(self, x, t, y, pred_xstart=None):
        """grad log p(y | image) w.r.t. the guided image.

        Guides on ``pred_xstart`` (clean x0 estimate) when provided, else on a
        clamped copy of ``x_t``. Returns a tensor shaped like ``x``.
        """
        base = pred_xstart if pred_xstart is not None else x
        base = base.detach().clamp(-1.0, 1.0)
        with th.enable_grad():
            img = base.requires_grad_(True)
            feats = self._features(img)
            logits = self.probe(feats)
            log_probs = F.log_softmax(logits, dim=-1)
            selected = log_probs[range(len(logits)), y.view(-1)]
            g = th.autograd.grad(selected.sum(), img, retain_graph=False)[0]
        # If we differentiated through pred_xstart (shape matches x), use directly.
        return g.detach()
