"""Generate the diagnostic figures embedded in README.md (saved to ``docs/assets/``).

Requires the checkpoints and metrics written by ``run_cv_vs_cnn_ablation.py``.

Figures:
    pipeline_inspection_walkthrough.png  two parts through all six pipeline stages
    segmentation_comparison.png          Otsu / K-Means / SLIC / watershed / FH comparison
    ablation_benchmarks.png              accuracy vs. latency and cost charts
    cnn_attention_gallery.png            CBAM attention and Grad-CAM per class
    cnn_blocks_diagram.png               schematic of the implemented CNN building blocks

Use ``--only cnn_blocks`` to regenerate just the schematic (no model inference).
"""

from __future__ import annotations

import argparse
import json
import textwrap
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from skimage.color import label2rgb
from skimage.segmentation import mark_boundaries

from vision_llm_inspector.cnn.explainability import GradCAM, cbam_attention_map, overlay_heatmap
from vision_llm_inspector.cnn.trainer import images_to_tensor, load_model
from vision_llm_inspector.config import PROJECT_ROOT, Settings
from vision_llm_inspector.data.industrial_generator import CLASS_NAMES, IndustrialPartGenerator
from vision_llm_inspector.llm_integration.orchestrator import HybridInspectionOrchestrator
from vision_llm_inspector.segmentation.superpixels_graph import (
    count_segments,
    felzenszwalb_fast,
    felzenszwalb_segmentation,
    kmeans_segmentation,
    marker_watershed,
    raw_watershed,
    slic_superpixels,
)
from vision_llm_inspector.segmentation.thresholding_region import otsu_threshold

ASSETS = PROJECT_ROOT / "docs" / "assets"
# Hand-placed scatter label offsets (points, horizontal alignment) to avoid overlaps.
LABEL_OFFSETS: dict[str, tuple[int, int, str]] = {
    "MiniVGGNet": (-12, 14, "right"),
    "MobileNetSE": (-10, -14, "right"),
    "ResNetCBAM": (8, 12, "left"),
    "MiniInceptionNet": (8, -14, "left"),
    "Histogram 1-NN (2 bins)": (-4, -30, "left"),
    "Histogram 1-NN (51 bins)": (8, 22, "left"),
    "Histogram 1-NN (51 bins, raw / no gate)": (14, -40, "left"),
    "Histogram 1-NN (255 bins)": (8, 16, "left"),
}
DPI = 150
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold"})


def _find_sample(
    gen: IndustrialPartGenerator, cls: str, prefix: str | None, **kw: object
) -> object:
    for i in range(300):
        s = gen.generate(cls, i, **kw)
        if prefix is None or s.defect_subtype.startswith(prefix):
            return s
    raise RuntimeError(f"no sample for {cls}/{prefix}")


def _clean_axis(ax: plt.Axes) -> None:
    ax.set_xticks([])
    ax.set_yticks([])


# ----------------------------------------------------------------------------- walkthrough
def pipeline_walkthrough(orch: HybridInspectionOrchestrator, out: Path) -> None:
    """Six-stage visual proof for a corrosion part and a missing-hole part."""
    gen = orch.toolbox.generator
    cases = [
        (
            "Pit corrosion (2% salt-and-pepper, misaligned)",
            _find_sample(
                gen,
                "pit_corrosion",
                None,
                misalign=(11.0, 14.0, -10.0),
                noise=0.02,
                drift=(1.12, 8.0),
            ),
        ),
        (
            "Missing mounting hole (misaligned, drift)",
            _find_sample(
                gen,
                "geometric_defect",
                "missing_hole",
                misalign=(-9.0, -12.0, 9.0),
                noise=0.0,
                drift=(0.85, -10.0),
            ),
        ),
    ]
    fig, axes = plt.subplots(2, 6, figsize=(26, 9.6), constrained_layout=True)
    for row, (title, sample) in enumerate(cases):
        report, sess = orch.inspect(sample.image, part_id=title)
        ax = axes[row]
        g, geo, roi, cnn = report.classical_gate, report.geometry, report.roi, report.cnn

        ax[0].imshow(sess.image)
        ax[0].set_title("1 | Raw factory input")
        ax[0].set_xlabel(
            f"L1 drift {g.l1_histogram_drift:.2f} | impulse noise {g.salt_pepper_fraction:.2%}"
        )
        ax[0].set_ylabel(title, fontsize=11, fontweight="bold")

        ax[1].imshow(sess.working_image)
        ax[1].set_title("2 | Median + SIFT/RANSAC aligned")
        ax[1].set_xlabel(
            f"rot {geo.rotation_deg:+.1f} deg | inliers {geo.n_ransac_inliers}/{geo.n_sift_matches}"
        )

        edges_rgb = np.dstack([sess.edges * 255] * 3).astype(np.uint8)
        ax[2].imshow(np.maximum(sess.working_image // 2, edges_rgb))
        for h in geo.holes:
            color = "lime" if h.present else "red"
            ax[2].add_patch(
                Circle(
                    h.expected_xy,
                    orch.toolbox.generator.hole_radius * 1.25,
                    fill=False,
                    lw=2.2,
                    color=color,
                )
            )
        ax[2].set_title("3 | Canny + Hough hole check")
        ax[2].set_xlabel(
            f"holes {geo.holes_detected}/4 | border support min {min(geo.border_side_support):.2f}"
        )

        overlay = sess.working_image.copy()
        assert sess.roi_result is not None
        lbl = sess.roi_result.labels
        if lbl.max() > 0:
            overlay = (label2rgb(lbl, image=overlay, bg_label=0, alpha=0.45) * 255).astype(np.uint8)
        ax[3].imshow(overlay)
        for b in roi.anomalies:
            x0, y0, x1, y1 = b.bbox_xyxy
            ax[3].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=2, color="yellow"))
        ax[3].set_title("4 | Marker-watershed ROI")
        ax[3].set_xlabel(
            f"{len(roi.anomalies)} crop(s) | image tokens -{roi.token_savings_estimate_pct:.1f}%"
        )

        assert sess.heatmap is not None
        ax[4].imshow(overlay_heatmap(sess.working_image, sess.heatmap, alpha=0.45))
        ax[4].set_title("5 | ResNet-CBAM spatial attention")
        ax[4].set_xlabel(f"{cnn.predicted_class} ({cnn.confidence:.1%}) | {cnn.latency_ms:.1f} ms")

        ax[5].axis("off")
        color = {"PASS": "#1b7f3b"}.get(
            report.verdict.value,
            "#b00020" if report.verdict.value.startswith("FAIL") else "#b26a00",
        )
        ax[5].text(0.02, 0.97, "6 | Grounded verdict", fontsize=12, fontweight="bold", va="top")
        ax[5].text(
            0.02, 0.86, report.verdict.value, fontsize=20, fontweight="bold", color=color, va="top"
        )
        lines = [
            f"confidence {report.confidence:.2f} (LLM proposed: {report.llm_proposed_verdict.value if report.llm_proposed_verdict else '-'})"
        ]
        lines += [f"- [{e.tool}] {e.claim}" for e in report.evidence[:4]]
        if report.guardrail_overrides:
            lines.append("guardrail: " + report.guardrail_overrides[0])
        lines.append(f"end-to-end {report.telemetry.total_latency_ms:.0f} ms (CPU, mock LLM)")
        wrapped = "\n".join(textwrap.fill(line, 48, subsequent_indent="  ") for line in lines)
        ax[5].text(0.02, 0.72, wrapped, fontsize=9.2, va="top", family="monospace")
        for a in ax[:5]:
            _clean_axis(a)
    fig.suptitle(
        "Hybrid inspection walkthrough: deterministic CV gate -> ROI segmentation -> attention CNN -> grounded report",
        fontsize=15,
        fontweight="bold",
    )
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


# ----------------------------------------------------------------------------- segmentation
def segmentation_comparison(orch: HybridInspectionOrchestrator, out: Path) -> None:
    """Side-by-side segmentation methods on an aligned corrosion part."""
    gen = orch.toolbox.generator
    sample = _find_sample(gen, "pit_corrosion", None, misalign=(6.0, 5.0, -4.0))
    sess = orch.run_tools(sample.image, "seg")
    img = sess.working_image
    gray = img.astype(np.float64).mean(axis=2)
    assert sess.roi_result is not None
    small = img[::2, ::2]

    def timed(fn):  # type: ignore[no-untyped-def]
        t0 = time.perf_counter()
        lab = fn()
        return lab, (time.perf_counter() - t0) * 1e3

    panels = []
    otsu, t = timed(lambda: (gray > otsu_threshold(gray)).astype(np.int64))
    panels.append(
        (
            "Otsu global threshold",
            label2rgb(otsu, image=img, alpha=0.4, bg_label=-1),
            f"T = {otsu_threshold(gray):.0f} | {t:.0f} ms",
        )
    )
    km, t = timed(lambda: kmeans_segmentation(small, k=4, spatial=True, spatial_weight=0.6))
    panels.append(
        (
            "K-Means (R,G,B,x,y), k=4",
            label2rgb(km, image=small, alpha=0.45, bg_label=-1),
            f"{count_segments(km)} clusters | {t:.0f} ms",
        )
    )
    sl, t = timed(lambda: slic_superpixels(img, n_segments=200, compactness=12))
    panels.append(
        (
            "SLIC superpixels",
            mark_boundaries(img, sl, color=(1, 1, 0)),
            f"{count_segments(sl)} superpixels | {t:.0f} ms",
        )
    )
    rw, t = timed(lambda: raw_watershed(img))
    panels.append(
        (
            "Raw gradient watershed",
            mark_boundaries(img, rw, color=(1, 0.2, 0.2)),
            f"{count_segments(rw)} basins (over-segmented) | {t:.0f} ms",
        )
    )
    mw, t = timed(lambda: marker_watershed(img, foreground=sess.roi_result.mask))
    panels.append(
        (
            "Marker watershed (anomaly markers)",
            label2rgb(mw, image=img, alpha=0.5, bg_label=0),
            f"{count_segments(mw, ignore_background=True)} defect blobs | {t:.0f} ms",
        )
    )
    fh, t = timed(lambda: felzenszwalb_segmentation(small, k=400, sigma=0.8, min_size=25))
    panels.append(
        (
            "Felzenszwalb (from scratch, 128 px)",
            mark_boundaries(small, fh, color=(0, 1, 1)),
            f"{count_segments(fh)} segments | {t:.0f} ms",
        )
    )
    ff, t = timed(lambda: felzenszwalb_fast(img, scale=400, sigma=0.8, min_size=50))
    panels.append(
        (
            "Felzenszwalb (skimage, 256 px)",
            mark_boundaries(img, ff, color=(0, 1, 1)),
            f"{count_segments(ff)} segments | {t:.0f} ms",
        )
    )

    fig, axes = plt.subplots(2, 4, figsize=(20, 10.5), constrained_layout=True)
    axes[0, 0].imshow(img)
    axes[0, 0].set_title("Aligned input (pit corrosion)")
    axes[0, 0].set_xlabel("after median + SIFT/RANSAC gate")
    for ax, (title, im, info) in zip(axes.ravel()[1:], panels, strict=True):
        ax.imshow(im)
        ax.set_title(title)
        ax.set_xlabel(info)
    for ax in axes.ravel():
        _clean_axis(ax)
    fig.suptitle(
        "Segmentation comparison: classical, clustering, watershed and graph-based methods",
        fontsize=15,
        fontweight="bold",
    )
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


# ----------------------------------------------------------------------------- benchmarks
def ablation_chart(results: dict, out: Path) -> None:
    """Accuracy/latency/cost charts from the verified metrics JSON."""
    rows = results["classification"]
    colors = {"classical": "#4c72b0", "cnn": "#dd8452", "ablation": "#8c8c8c"}
    fig, axes = plt.subplots(2, 2, figsize=(18, 12), constrained_layout=True)

    ax = axes[0, 0]
    for r in rows:
        ax.scatter(
            r["latency_ms"],
            r["accuracy_pct"],
            s=110,
            color=colors[r["family"]],
            edgecolor="black",
            zorder=3,
        )
        dx, dy, ha = LABEL_OFFSETS.get(r["model"], (7, 4, "left"))
        ax.annotate(
            r["model"].replace(" (dense SIFT + K-Means + TF-IDF + LinearSVC)", ""),
            (r["latency_ms"], r["accuracy_pct"]),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            fontsize=8.5,
            arrowprops={"arrowstyle": "-", "color": "0.5", "lw": 0.6},
        )
    ax.set_xscale("log")
    ax.set_xlabel("CPU inference latency per image (ms, log scale)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Accuracy vs. latency")
    ax.grid(alpha=0.3, which="both")
    for fam, c in colors.items():
        ax.scatter([], [], color=c, label=fam, edgecolor="black")
    ax.set_ylim(20, 106)
    ax.legend(loc="center right")

    ax = axes[0, 1]
    names = [r["model"].replace(" (dense SIFT + K-Means + TF-IDF + LinearSVC)", "") for r in rows]
    y = np.arange(len(rows))
    ax.barh(
        y,
        [r["accuracy_pct"] for r in rows],
        color=[colors[r["family"]] for r in rows],
        edgecolor="black",
    )
    ax.barh(
        y,
        [100 * r["macro_f1"] for r in rows],
        height=0.3,
        color="white",
        alpha=0.6,
        edgecolor="black",
        label="Macro F1 x 100",
    )
    ax.set_yticks(y, names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 125)
    ax.set_xlabel("Test accuracy (%)  |  inner bar: macro F1 x 100")
    ax.set_title("Classification accuracy (4 classes)")
    ax.legend(loc="upper right")
    ax.grid(axis="x", alpha=0.3)

    ax = axes[1, 0]
    cnn = [r for r in rows if r["family"] == "cnn"]
    x = np.arange(len(cnn))
    ax.bar(
        x - 0.2,
        [r["params"] / 1e3 for r in cnn],
        0.4,
        label="Parameters (k)",
        color="#55a868",
        edgecolor="black",
    )
    ax2 = ax.twinx()
    ax2.bar(
        x + 0.2,
        [r["flops_m"] for r in cnn],
        0.4,
        label="FLOPs (M)",
        color="#c44e52",
        edgecolor="black",
    )
    ax.set_xticks(x, [r["model"] for r in cnn])
    ax.set_ylabel("Parameters (thousands)")
    ax2.set_ylabel("FLOPs per 128x128 image (millions)")
    ax.set_title("CNN cost: parameters vs. FLOPs")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center")

    ax = axes[1, 1]
    ret = results["retrieval_precision_at_3"]
    ax.bar(
        range(len(ret)),
        list(ret.values()),
        color=["#4c72b0", "#dd8452", "#e1a46c"][: len(ret)],
        edgecolor="black",
    )
    ax.set_xticks(range(len(ret)), [textwrap.fill(k, 22) for k in ret], fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Precision@3")
    ax.set_title("Visual RAG retrieval quality")
    for i, v in enumerate(ret.values()):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    m = results["meta"]
    fig.suptitle(
        f"Classical CV vs. CNN ablation (verified run: {m['n_train']} train / {m['n_test']} test images, seed {m['seed']}, CPU)",
        fontsize=15,
        fontweight="bold",
    )
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def attention_gallery(settings: Settings, out: Path) -> None:
    """CBAM attention and Grad-CAM for one aligned sample per class."""
    model = load_model("resnet_cbam", settings.checkpoints_dir / "resnet_cbam.pt")
    gen = IndustrialPartGenerator(settings.cnn_input_size, seed=settings.seed)
    fig, axes = plt.subplots(3, 4, figsize=(16, 12.5), constrained_layout=True)
    for col, cls in enumerate(CLASS_NAMES):
        img = gen.generate(cls, 777).image
        x = images_to_tensor(img)
        attn = cbam_attention_map(model, x)
        cam, idx = GradCAM(model, model.gradcam_layer)(x)
        with torch.no_grad():
            prob = float(model(x).softmax(1)[0, idx])
        axes[0, col].imshow(img)
        axes[0, col].set_title(cls)
        axes[1, col].imshow(overlay_heatmap(img, attn))
        axes[1, col].set_title("CBAM spatial attention")
        axes[2, col].imshow(overlay_heatmap(img, cam))
        axes[2, col].set_title(f"Grad-CAM -> {CLASS_NAMES[idx]} ({prob:.0%})")
        for r in range(3):
            _clean_axis(axes[r, col])
    fig.suptitle(
        "ResNet-CBAM explainability on aligned parts (128 px)", fontsize=15, fontweight="bold"
    )
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


# ----------------------------------------------------------------------------- CNN schematic
_INK = "#1f2933"
_EDGE = "#455a64"
_FILL = {
    "io": "#eceff1",
    "conv": "#dbe9f6",
    "pool": "#fde7d6",
    "attn": "#e8def8",
    "head": "#d7f0e0",
    "note": "#fff8e1",
}


def _block(
    ax: plt.Axes, cx: float, cy: float, w: float, h: float, text: str, kind: str, fs: float = 10.5
) -> None:
    """Rounded, labelled block centred at ``(cx, cy)`` in panel data coordinates."""
    ax.add_patch(
        FancyBboxPatch(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.18",
            fc=_FILL[kind],
            ec=_EDGE,
            lw=1.3,
            zorder=2,
        )
    )
    ax.text(
        cx, cy, text, ha="center", va="center", fontsize=fs, color=_INK, zorder=3, linespacing=1.35
    )


def _arrow(
    ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], style: str = "-|>"
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=15,
            lw=1.4,
            color=_EDGE,
            shrinkA=0,
            shrinkB=0,
            zorder=1,
        )
    )


def _panel(ax: plt.Axes, title: str) -> None:
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.add_patch(
        FancyBboxPatch(
            (0.05, 0.05),
            9.9,
            9.9,
            boxstyle="round,pad=0,rounding_size=0.3",
            fc="#fbfcfd",
            ec="#cfd8dc",
            lw=1.2,
            zorder=0,
        )
    )
    ax.text(0.35, 9.45, title, ha="left", va="center", fontsize=14, fontweight="bold", color=_INK)


def _footer(ax: plt.Axes, text: str, y: float = 0.75) -> None:
    ax.text(
        5.0,
        y,
        text,
        ha="center",
        va="center",
        fontsize=10,
        color="#37474f",
        style="italic",
        linespacing=1.4,
    )


def _model_stats(results: dict, name: str) -> str:
    r = next(row for row in results["classification"] if row["model"] == name)
    return f"{name}: {r['params']:,} params · {r['flops_m']:.1f} MFLOPs · {r['latency_ms']:.1f} ms · {r['accuracy_pct']:.2f}% test"


def cnn_blocks_diagram(results: dict, out: Path) -> None:
    """Schematic of the five building blocks implemented in ``src/vision_llm_inspector/cnn``.

    All model statistics in the footers are read from the verified metrics JSON.
    """
    fig = plt.figure(figsize=(19.5, 12))
    grid = fig.add_gridspec(
        2, 6, hspace=0.12, wspace=0.12, left=0.015, right=0.985, top=0.925, bottom=0.015
    )
    ax_vgg, ax_inc, ax_res = (fig.add_subplot(grid[0, 2 * i : 2 * i + 2]) for i in range(3))
    ax_dw, ax_att = fig.add_subplot(grid[1, 0:3]), fig.add_subplot(grid[1, 3:6])

    # 1 | VGG stacked 3x3 ---------------------------------------------------------
    _panel(ax_vgg, "1 | VGG: stacked 3×3 convolutions")
    cx = 2.9
    for y, txt, kind in [
        (8.0, "Input  C × H × W", "io"),
        (6.45, "Conv 3×3 → BN → ReLU", "conv"),
        (4.9, "Conv 3×3 → BN → ReLU", "conv"),
        (3.35, "MaxPool 2×2  →  H/2 × W/2", "pool"),
    ]:
        _block(ax_vgg, cx, y, 4.6, 0.95, txt, kind)
    for y0, y1 in [(7.52, 6.93), (5.97, 5.38), (4.42, 3.83)]:
        _arrow(ax_vgg, (cx, y0), (cx, y1))
    ax_vgg.text(
        5.65,
        6.9,
        "Receptive field = 1 + n·(k − 1)\n   2 × (3×3)  →  5×5\n   3 × (3×3)  →  7×7\n\n"
        "Weights for C → C channels\n   2 × (3×3) = 18·C²\n   1 × (5×5) = 25·C²\n\n"
        "+ one extra ReLU per layer",
        ha="left",
        va="top",
        fontsize=10.5,
        color=_INK,
        linespacing=1.35,
        bbox={"boxstyle": "round,pad=0.5", "fc": _FILL["note"], "ec": "#e0c97a"},
    )
    _footer(
        ax_vgg,
        "MiniVGGNet = 4 blocks (16 → 32 → 64 → 96 channels)\n"
        + _model_stats(results, "MiniVGGNet"),
        1.35,
    )

    # 2 | Inception 1x1 bottleneck ---------------------------------------------------
    _panel(ax_inc, "2 | Inception: 1×1 bottlenecks")
    _block(ax_inc, 5.0, 8.15, 5.4, 0.85, "Input feature map (C_in channels)", "io")
    xs = [1.4, 3.8, 6.2, 8.6]
    row1 = [
        ("1×1", "conv"),
        ("1×1\nreduce", "conv"),
        ("1×1\nreduce", "conv"),
        ("MaxPool\n3×3", "pool"),
    ]
    row2 = [None, ("3×3", "conv"), ("5×5", "conv"), ("1×1\nproject", "conv")]
    for x, (txt, kind) in zip(xs, row1, strict=True):
        _block(ax_inc, x, 6.35, 2.0, 1.1, txt, kind)
        _arrow(ax_inc, (5.0 + (x - 5.0) * 0.55, 7.72), (x, 6.9))
    for x, item in zip(xs, row2, strict=True):
        if item is None:
            _arrow(ax_inc, (x, 5.8), (x, 3.42))
            continue
        _block(ax_inc, x, 4.55, 2.0, 1.1, item[0], item[1])
        _arrow(ax_inc, (x, 5.8), (x, 5.1))
        _arrow(ax_inc, (x, 4.0), (x, 3.42))
    _block(ax_inc, 5.0, 3.0, 8.6, 0.8, "Channel concat  →  C₁ + C₃ + C₅ + C_pool", "head")
    _footer(
        ax_inc,
        "1×1 convs shrink depth before the costly 3×3 / 5×5 kernels\n"
        + _model_stats(results, "MiniInceptionNet"),
        1.35,
    )

    # 3 | ResNet residual -------------------------------------------------------------
    _panel(ax_res, "3 | ResNet: residual block")
    cx, w = 3.9, 4.6
    _block(ax_res, cx, 8.15, 2.2, 0.8, "x", "io", fs=12)
    _block(ax_res, cx, 6.6, w, 0.95, "Conv 3×3 → BN → ReLU", "conv")
    _block(ax_res, cx, 5.05, w, 0.95, "Conv 3×3 → BN", "conv")
    ax_res.add_patch(Circle((cx, 3.75), 0.38, fc="white", ec=_EDGE, lw=1.4, zorder=2))
    ax_res.text(cx, 3.75, "+", ha="center", va="center", fontsize=17, color=_INK, zorder=3)
    _block(ax_res, cx, 2.55, 2.6, 0.75, "ReLU  →  y", "head")
    for y0, y1 in [(7.75, 7.08), (6.12, 5.53), (4.57, 4.13), (3.37, 2.93)]:
        _arrow(ax_res, (cx, y0), (cx, y1))
    skip_x = 7.2
    ax_res.plot([cx + 1.1, skip_x, skip_x], [8.15, 8.15, 3.75], color=_EDGE, lw=1.4, zorder=1)
    _arrow(ax_res, (skip_x, 3.75), (cx + 0.38, 3.75))
    ax_res.text(
        skip_x + 0.25,
        5.95,
        "identity skip\n(1×1 conv when\nshape changes)",
        ha="left",
        va="center",
        fontsize=10,
        color=_INK,
    )
    ax_res.text(
        5.0,
        1.55,
        "y = ReLU( F(x) + x )  →  gradients bypass F via the skip",
        ha="center",
        fontsize=10.5,
        color=_INK,
    )
    _footer(ax_res, _model_stats(results, "ResNetCBAM"), 0.75)

    # 4 | Depthwise separable ---------------------------------------------------------
    _panel(ax_dw, "4 | MobileNet: depthwise-separable convolution")
    _block(ax_dw, 1.25, 6.9, 1.9, 1.3, "Input\nM channels", "io")
    _block(
        ax_dw,
        4.35,
        6.9,
        3.6,
        1.3,
        "Depthwise 3×3 → BN → ReLU\ngroups = M  (spatial, per channel)",
        "conv",
    )
    _block(ax_dw, 8.0, 6.9, 3.2, 1.3, "Pointwise 1×1 → BN → ReLU\nM → N  (channel mixing)", "conv")
    _arrow(ax_dw, (2.2, 6.9), (2.55, 6.9))
    _arrow(ax_dw, (6.15, 6.9), (6.4, 6.9))
    ax_dw.text(
        5.0,
        4.15,
        "Cost vs. a standard D_K × D_K conv:\n"
        "(M·D_K²·H·W  +  M·N·H·W) / (M·N·D_K²·H·W)  =  1/N + 1/D_K²\n"
        "N = 128, D_K = 3  →  0.119  ≈  8.4× fewer MACs  (profile_macs matches theory exactly)",
        ha="center",
        va="center",
        fontsize=11,
        color=_INK,
        linespacing=1.5,
        bbox={"boxstyle": "round,pad=0.6", "fc": _FILL["note"], "ec": "#e0c97a"},
    )
    _footer(ax_dw, _model_stats(results, "MobileNetSE"), 1.3)

    # 5 | Attention + GAP head --------------------------------------------------------
    _panel(ax_att, "5 | Attention (SE / CBAM) + GAP + BNNeck head")
    row = [
        (0.95, 1.5, "Feature map\nC × h × w", "io"),
        (3.0, 2.2, "Channel attention\nGAP + GMP → MLP → σ\n× channel weights", "attn"),
        (5.45, 2.3, "Spatial attention\n[avg ; max] → 7×7 → σ\n× spatial map", "attn"),
        (7.45, 1.3, "GAP\nC-dim", "pool"),
        (9.0, 1.4, "BNNeck\nBatchNorm1d", "head"),
    ]
    for x, w, txt, kind in row:
        _block(ax_att, x, 7.0, w, 1.55, txt, kind, fs=10)
    for (x0, w0, *_), (x1, w1, *_) in zip(row[:-1], row[1:], strict=True):
        _arrow(ax_att, (x0 + w0 / 2, 7.0), (x1 - w1 / 2, 7.0))
    ax_att.plot([1.9, 1.9, 6.6, 6.6], [8.05, 8.25, 8.25, 8.05], color="#7e57c2", lw=1.3)
    ax_att.text(
        4.25,
        8.55,
        "CBAM in ResNetCBAM  ·  SE = GAP-only channel branch (MobileNetSE)",
        ha="center",
        fontsize=10,
        color="#4527a0",
    )
    _block(ax_att, 6.4, 4.35, 2.4, 1.15, "Linear → 4 logits\n(cross-entropy)", "head", fs=10)
    _block(ax_att, 8.85, 4.35, 2.0, 1.15, "L2-normalise →\nRAG embedding", "head", fs=10)
    _arrow(ax_att, (8.75, 6.22), (6.9, 4.93))
    _arrow(ax_att, (9.0, 6.22), (8.95, 4.93))
    ax_att.text(
        0.4,
        4.95,
        "• Attention weights lie in [0, 1] and rescale features\n"
        "• GAP replaces heavy FC layers: no spatial weights\n"
        "• BNNeck standardises tiny-defect GAP responses\n"
        "• CBAM keeps its last spatial map for overlays",
        ha="left",
        va="top",
        fontsize=10,
        color=_INK,
        linespacing=1.5,
    )
    p3 = results["retrieval_precision_at_3"]
    _footer(
        ax_att,
        "Visual RAG on GAP embeddings, Precision@3: "
        f"ResNetCBAM {p3['ResNetCBAM GAP embedding (cosine)']:.3f} · "
        f"MobileNetSE {p3['MobileNetSE GAP embedding (cosine)']:.3f} · "
        f"BoVW {p3['BoVW TF-IDF (inverted index)']:.3f}",
        1.3,
    )

    fig.suptitle(
        "CNN building blocks implemented from scratch in src/vision_llm_inspector/cnn/  (numbers from the verified benchmark run)",
        fontsize=16,
        fontweight="bold",
        color=_INK,
    )
    fig.savefig(out, dpi=DPI, facecolor="white")
    plt.close(fig)


def main() -> None:
    """Generate all figures (or only the CNN schematic with ``--only cnn_blocks``)."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--only", choices=["all", "cnn_blocks"], default="all")
    args = parser.parse_args()
    settings = Settings()
    ASSETS.mkdir(parents=True, exist_ok=True)
    metrics = settings.metrics_dir / "ablation_results.json"
    if not metrics.exists():
        raise SystemExit("run benchmarks/run_cv_vs_cnn_ablation.py first")
    results = json.loads(metrics.read_text(encoding="utf-8"))
    cnn_blocks_diagram(results, ASSETS / "cnn_blocks_diagram.png")
    if args.only == "all":
        orch = HybridInspectionOrchestrator(settings, model_name="resnet_cbam", provider="mock")
        pipeline_walkthrough(orch, ASSETS / "pipeline_inspection_walkthrough.png")
        segmentation_comparison(orch, ASSETS / "segmentation_comparison.png")
        ablation_chart(results, ASSETS / "ablation_benchmarks.png")
        attention_gallery(settings, ASSETS / "cnn_attention_gallery.png")
    for p in sorted(ASSETS.glob("*.png")):
        print(f"wrote {p.relative_to(PROJECT_ROOT)} ({p.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
