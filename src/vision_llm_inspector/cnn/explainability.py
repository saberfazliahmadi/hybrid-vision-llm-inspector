"""Visual explanations: CBAM spatial attention and Grad-CAM overlays."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from numpy.typing import NDArray
from torch import Tensor, nn


def _normalize(heat: NDArray[np.float64]) -> NDArray[np.float64]:
    rng = float(heat.max() - heat.min())
    return (heat - heat.min()) / rng if rng > 1e-12 else np.zeros_like(heat)


class GradCAM:
    """Grad-CAM: ``ReLU(sum_k alpha_k A^k)`` with ``alpha_k = mean(dy_c / dA^k)``.

    Args:
        model: Classifier.
        target_layer: Module whose output activations ``A`` are explained.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._acts: Tensor | None = None
        self._grads: Tensor | None = None

    def _fwd_hook(self, _m: nn.Module, _i: tuple[Tensor, ...], out: Tensor) -> None:
        self._acts = out
        out.register_hook(self._save_grad)

    def _save_grad(self, grad: Tensor) -> None:
        self._grads = grad

    def __call__(self, x: Tensor, class_idx: int | None = None) -> tuple[NDArray[np.float64], int]:
        """Return a heatmap in ``[0, 1]`` at input resolution and the explained class."""
        handle = self.target_layer.register_forward_hook(self._fwd_hook)
        was_training = self.model.training
        self.model.eval()
        try:
            x = x.clone().requires_grad_(True)
            logits = self.model(x)
            idx = int(logits.argmax(1)[0]) if class_idx is None else int(class_idx)
            self.model.zero_grad(set_to_none=True)
            logits[0, idx].backward()
        finally:
            handle.remove()
            self.model.train(was_training)
        assert self._acts is not None and self._grads is not None
        weights = self._grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self._acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return _normalize(cam[0, 0].detach().cpu().numpy().astype(np.float64)), idx


@torch.no_grad()
def cbam_attention_map(model: nn.Module, x: Tensor) -> NDArray[np.float64] | None:
    """Run the model and return the last CBAM spatial attention upsampled to input size."""
    model.eval()
    model(x)
    attn = getattr(model, "last_spatial_attention", None)
    if attn is None:
        return None
    up = F.interpolate(attn, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return _normalize(up[0, 0].cpu().numpy().astype(np.float64))


def overlay_heatmap(
    image: NDArray[np.uint8], heatmap: NDArray[np.float64], alpha: float = 0.45, cmap: str = "jet"
) -> NDArray[np.uint8]:
    """Alpha-blend a ``[0, 1]`` heatmap (resized to the image) over an RGB image."""
    import cv2

    img = np.asarray(image)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    h, w = img.shape[:2]
    heat = cv2.resize(heatmap.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    colored = colormaps[cmap](np.clip(heat, 0, 1))[..., :3] * 255.0
    out = (1.0 - alpha) * img.astype(np.float64) + alpha * colored
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def attention_peak(
    heatmap: NDArray[np.float64], quantile: float = 0.9
) -> tuple[tuple[int, int], tuple[int, int, int, int]]:
    """Return the ``(x, y)`` peak and the bounding box of the top-``(1-q)`` attention region."""
    y, x = np.unravel_index(int(np.argmax(heatmap)), heatmap.shape)
    mask = heatmap >= np.quantile(heatmap, quantile)
    ys, xs = np.nonzero(mask)
    return (int(x), int(y)), (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
