"""Deterministic CPU training / evaluation loop for the defect classifiers."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.metrics import confusion_matrix, f1_score
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from vision_llm_inspector.cnn.architectures import GAPClassifier, build_model

NORM_MEAN = 0.5
NORM_STD = 0.25


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch for reproducible CPU runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def images_to_tensor(images: NDArray[np.uint8], size: int | None = None) -> Tensor:
    """Convert ``(N, H, W, 3)`` or ``(H, W, 3)`` ``uint8`` images to normalised NCHW float32."""
    arr = np.asarray(images)
    if arr.ndim == 3:
        arr = arr[None]
    if size is not None and arr.shape[1] != size:
        import cv2

        arr = np.stack([cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA) for a in arr])
    t = torch.from_numpy(arr.astype(np.float32) / 255.0).permute(0, 3, 1, 2).contiguous()
    return (t - NORM_MEAN) / NORM_STD


@dataclass
class TrainConfig:
    """Training hyper-parameters."""

    epochs: int = 12
    batch_size: int = 32
    lr: float = 3e-3
    weight_decay: float = 1e-4
    optimizer: Literal["adamw", "sgd"] = "adamw"
    momentum: float = 0.9
    scheduler: Literal["cosine", "step"] = "cosine"
    step_size: int = 5
    gamma: float = 0.3
    label_smoothing: float = 0.05
    seed: int = 7
    num_threads: int | None = None


@dataclass
class TrainHistory:
    """Per-epoch metrics and best checkpoint information."""

    train_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)
    best_val_acc: float = 0.0
    best_epoch: int = -1
    train_time_s: float = 0.0


@dataclass
class EvalResult:
    """Classification metrics on a held-out set."""

    accuracy: float
    macro_f1: float
    confusion: list[list[int]]
    predictions: list[int]


def _make_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=cfg.lr,
            momentum=cfg.momentum,
            weight_decay=cfg.weight_decay,
            nesterov=True,
        )
    return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)


def _make_scheduler(
    opt: torch.optim.Optimizer, cfg: TrainConfig, steps_per_epoch: int
) -> torch.optim.lr_scheduler.LRScheduler:
    if cfg.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(
            opt, step_size=cfg.step_size * steps_per_epoch, gamma=cfg.gamma
        )
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, cfg.epochs * steps_per_epoch)
    )


@torch.no_grad()
def recalibrate_batchnorm(
    model: nn.Module, x: Tensor, batch_size: int = 64, max_samples: int = 512
) -> None:
    """Precise-BN: recompute BatchNorm running statistics with the current weights.

    Running averages with momentum lag behind the rapidly changing weights early in
    training, which makes eval-mode predictions collapse. Re-estimating the exact
    population statistics on a training subset fixes this at negligible cost.
    """
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return
    momenta = [bn.momentum for bn in bns]
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None  # cumulative moving average = exact mean over batches
    was_training = model.training
    model.train()
    subset = x[:max_samples]
    for i in range(0, len(subset), batch_size):
        model(subset[i : i + batch_size])
    for bn, mom in zip(bns, momenta, strict=True):
        bn.momentum = mom
    model.train(was_training)


@torch.no_grad()
def predict_proba(model: nn.Module, x: Tensor, batch_size: int = 128) -> Tensor:
    """Softmax probabilities for a batch of normalised images."""
    model.eval()
    outs = [
        torch.softmax(model(x[i : i + batch_size]), dim=1) for i in range(0, len(x), batch_size)
    ]
    return torch.cat(outs) if outs else torch.zeros(0)


def evaluate(model: nn.Module, x: Tensor, y: NDArray[np.int64] | Tensor) -> EvalResult:
    """Accuracy, macro F1 and confusion matrix."""
    y_np = y.numpy() if isinstance(y, Tensor) else np.asarray(y)
    preds = predict_proba(model, x).argmax(1).numpy()
    return EvalResult(
        accuracy=float((preds == y_np).mean()),
        macro_f1=float(f1_score(y_np, preds, average="macro")),
        confusion=confusion_matrix(y_np, preds, labels=list(range(4))).tolist(),
        predictions=preds.tolist(),
    )


def train_model(
    model: nn.Module,
    x_train: Tensor,
    y_train: Tensor,
    x_val: Tensor,
    y_val: Tensor,
    cfg: TrainConfig | None = None,
    checkpoint_path: Path | None = None,
    verbose: bool = True,
) -> TrainHistory:
    """Train with CrossEntropyLoss and keep the best-validation checkpoint.

    Args:
        model: Network to train (modified in place; best weights restored at the end).
        x_train: Normalised training images ``(N, 3, H, W)``.
        y_train: Integer labels.
        x_val: Validation images.
        y_val: Validation labels.
        cfg: Hyper-parameters.
        checkpoint_path: Where to save the best ``state_dict`` (optional).
        verbose: Print one line per epoch.

    Returns:
        :class:`TrainHistory`.
    """
    cfg = cfg or TrainConfig()
    set_seed(cfg.seed)
    if cfg.num_threads:
        torch.set_num_threads(cfg.num_threads)
    gen = torch.Generator().manual_seed(cfg.seed)
    loader = DataLoader(
        TensorDataset(x_train, y_train), batch_size=cfg.batch_size, shuffle=True, generator=gen
    )
    opt = _make_optimizer(model, cfg)
    sched = _make_scheduler(opt, cfg, len(loader))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    hist = TrainHistory()
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    t0 = time.perf_counter()
    for epoch in range(cfg.epochs):
        model.train()
        total_loss, correct, seen = 0.0, 0, 0
        for xb, yb in loader:
            # Cheap label-preserving augmentation: random horizontal/vertical flips.
            if torch.rand(1, generator=gen).item() < 0.5:
                xb = xb.flip(3)
            if torch.rand(1, generator=gen).item() < 0.5:
                xb = xb.flip(2)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            sched.step()
            total_loss += loss.item() * len(yb)
            correct += int((logits.argmax(1) == yb).sum())
            seen += len(yb)
        perm = torch.randperm(len(x_train), generator=gen)[:512]
        recalibrate_batchnorm(model, x_train[perm])
        val = evaluate(model, x_val, y_val)
        hist.train_loss.append(total_loss / seen)
        hist.train_acc.append(correct / seen)
        hist.val_acc.append(val.accuracy)
        if val.accuracy > hist.best_val_acc or hist.best_epoch < 0:
            hist.best_val_acc, hist.best_epoch = val.accuracy, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if verbose:
            print(
                f"  epoch {epoch + 1:2d}/{cfg.epochs} loss={hist.train_loss[-1]:.4f} "
                f"train_acc={hist.train_acc[-1]:.3f} val_acc={val.accuracy:.3f}",
                flush=True,
            )
    hist.train_time_s = time.perf_counter() - t0
    model.load_state_dict(best_state)
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, checkpoint_path)
        checkpoint_path.with_suffix(".json").write_text(json.dumps(asdict(hist), indent=2))
    return hist


def load_model(name: str, checkpoint_path: Path) -> GAPClassifier:
    """Build an architecture and load weights from a checkpoint."""
    model = build_model(name)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def get_or_train_model(
    name: str,
    checkpoint_dir: Path,
    image_size: int = 128,
    quick_epochs: int = 4,
    n_per_class: int = 60,
    seed: int = 7,
    verbose: bool = False,
) -> tuple[GAPClassifier, bool]:
    """Load ``checkpoint_dir/<name>.pt`` or train a quick fallback model and cache it.

    Returns:
        ``(model, trained_now)``.
    """
    from vision_llm_inspector.data.industrial_generator import IndustrialPartGenerator

    path = Path(checkpoint_dir) / f"{name}.pt"
    if path.exists():
        return load_model(name, path), False
    gen = IndustrialPartGenerator(size=image_size, seed=seed)
    # The orchestrator feeds the CNN *gated* images (denoised + registered), so the
    # quick fallback trains on aligned, noise-free parts with illumination drift only.
    kwargs = {"p_misalign": 0.0, "p_noise": 0.0, "p_drift": 0.5}
    x_tr, y_tr = gen.generate_dataset(n_per_class, offset=0, **kwargs)
    x_va, y_va = gen.generate_dataset(max(8, n_per_class // 4), offset=50_000, **kwargs)
    model = build_model(name)
    train_model(
        model,
        images_to_tensor(x_tr),
        torch.from_numpy(y_tr),
        images_to_tensor(x_va),
        torch.from_numpy(y_va),
        TrainConfig(epochs=quick_epochs, seed=seed),
        checkpoint_path=path,
        verbose=verbose,
    )
    model.eval()
    return model, True
