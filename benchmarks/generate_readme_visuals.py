"""Generate the diagnostic figures embedded in README.md (saved to ``docs/assets/``).

Requires the checkpoints and metrics written by ``run_cv_vs_cnn_ablation.py``.

Figures:
    pipeline_inspection_walkthrough.png  two parts through all six pipeline stages
    segmentation_comparison.png          Otsu / K-Means / SLIC / watershed / FH comparison
    ablation_benchmarks.png              accuracy vs. latency and cost charts
    cnn_attention_gallery.png            CBAM attention and Grad-CAM per class
"""

from __future__ import annotations

import json
import textwrap
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle, Rectangle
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


def main() -> None:
    """Generate all figures."""
    settings = Settings()
    ASSETS.mkdir(parents=True, exist_ok=True)
    metrics = settings.metrics_dir / "ablation_results.json"
    if not metrics.exists():
        raise SystemExit("run benchmarks/run_cv_vs_cnn_ablation.py first")
    orch = HybridInspectionOrchestrator(settings, model_name="resnet_cbam", provider="mock")
    pipeline_walkthrough(orch, ASSETS / "pipeline_inspection_walkthrough.png")
    segmentation_comparison(orch, ASSETS / "segmentation_comparison.png")
    ablation_chart(
        json.loads(metrics.read_text(encoding="utf-8")), ASSETS / "ablation_benchmarks.png"
    )
    attention_gallery(settings, ASSETS / "cnn_attention_gallery.png")
    for p in sorted(ASSETS.glob("*.png")):
        print(f"wrote {p.relative_to(PROJECT_ROOT)} ({p.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
