"""Interactive Streamlit demo of the hybrid inspection pipeline.

Run::

    streamlit run app/streamlit_demo.py
"""

from __future__ import annotations

import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from skimage.color import label2rgb
from skimage.segmentation import mark_boundaries

from vision_llm_inspector.classical_cv.features_sift import (
    SiftFeatureExtractor,
    match_descriptors_ratio,
)
from vision_llm_inspector.classical_cv.filters_edges import canny
from vision_llm_inspector.classical_cv.histograms_saliency import (
    fixed_bin_edges,
    l1_distance,
    normalized_histogram,
    surround_center_saliency,
)
from vision_llm_inspector.classical_cv.model_fitting import (
    ransac_failure_probability,
    ransac_min_iterations,
)
from vision_llm_inspector.cnn.architectures import MODEL_DISPLAY_NAMES, MODEL_REGISTRY, build_model
from vision_llm_inspector.cnn.complexity import (
    count_parameters,
    depthwise_separable_cost_ratio,
    profile_macs,
)
from vision_llm_inspector.cnn.explainability import overlay_heatmap
from vision_llm_inspector.config import PROJECT_ROOT, get_settings
from vision_llm_inspector.data.industrial_generator import CLASS_NAMES, IndustrialPartGenerator
from vision_llm_inspector.llm_integration.orchestrator import HybridInspectionOrchestrator
from vision_llm_inspector.segmentation.superpixels_graph import (
    count_segments,
    felzenszwalb_fast,
    kmeans_segmentation,
    marker_watershed,
    raw_watershed,
    slic_superpixels,
)
from vision_llm_inspector.segmentation.thresholding_region import otsu_threshold

st.set_page_config(page_title="Hybrid Vision-LLM Inspector", layout="wide")
SETTINGS = get_settings()


@st.cache_resource(show_spinner="Loading CNN checkpoint and building visual RAG store ...")
def get_orchestrator(model_name: str) -> HybridInspectionOrchestrator:
    return HybridInspectionOrchestrator(SETTINGS, model_name=model_name)


@st.cache_data
def make_sample(cls: str, idx: int, misalign: bool, noise: float, drift: bool) -> np.ndarray:
    gen = IndustrialPartGenerator(SETTINGS.inspection_size, seed=SETTINGS.seed)
    return gen.generate(cls, idx, misalign=misalign, noise=noise, drift=drift).image


def sidebar_image() -> tuple[np.ndarray, str]:
    st.sidebar.header("Part under inspection")
    upload = st.sidebar.file_uploader("Upload a part image", type=["png", "jpg", "jpeg", "bmp"])
    if upload is not None:
        data = np.frombuffer(upload.read(), np.uint8)
        img = cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        return img, upload.name
    cls = st.sidebar.selectbox("Synthetic class", CLASS_NAMES, index=2)
    idx = st.sidebar.number_input("Sample index", 0, 9999, 3)
    misalign = st.sidebar.checkbox("Pose misalignment (+-15 deg, +-24 px)", True)
    noise = st.sidebar.slider("Salt-and-pepper noise", 0.0, 0.05, 0.02, 0.005)
    drift = st.sidebar.checkbox("Illumination drift", True)
    return make_sample(cls, int(idx), misalign, float(noise), drift), f"{cls}-{idx}"


image, part_id = sidebar_image()
model_name = st.sidebar.selectbox(
    "CNN model",
    list(MODEL_REGISTRY),
    index=list(MODEL_REGISTRY).index(SETTINGS.default_cnn_model),
    format_func=MODEL_DISPLAY_NAMES.get,
)
provider = st.sidebar.selectbox(
    "LLM provider",
    ["mock", "ollama", "openai", "gemini"],
    help="mock is deterministic and offline; others fall back to mock if unavailable.",
)

st.title("Hybrid Vision-LLM Inspector")
st.caption(
    "Deterministic classical CV gate -> ROI segmentation -> attention CNN -> visual RAG -> grounded LLM report"
)
tab1, tab2, tab3, tab4 = st.tabs(
    ["End-to-End Inspection", "Classical CV Lab", "Segmentation Comparator", "CNN & Benchmarks"]
)

# ----------------------------------------------------------------------------- tab 1
with tab1:
    if st.button("Run hybrid inspection", type="primary"):
        orch = get_orchestrator(model_name)
        report, sess = orch.inspect(image, part_id=part_id, provider=provider)
        st.session_state["inspection"] = (report, sess)
    if "inspection" in st.session_state:
        report, sess = st.session_state["inspection"]
        cols = st.columns(6)
        cols[0].image(sess.image, caption="Original", width="stretch")
        cols[1].image(
            sess.working_image,
            caption=f"Denoised + aligned (rot {report.geometry.rotation_deg:+.1f} deg)",
            width="stretch",
        )
        hough = sess.working_image.copy()
        for h in report.geometry.holes:
            cv2.circle(
                hough,
                tuple(int(v) for v in h.expected_xy),
                int(sess.toolbox.generator.hole_radius * 1.25),
                (0, 255, 0) if h.present else (255, 0, 0),
                2,
            )
        cols[2].image(
            hough,
            caption=f"Hough holes {report.geometry.holes_detected}/4",
            width="stretch",
        )
        roi_vis = sess.working_image.copy()
        if sess.roi_result is not None and sess.roi_result.labels.max() > 0:
            roi_vis = (
                label2rgb(sess.roi_result.labels, image=roi_vis, bg_label=0, alpha=0.45) * 255
            ).astype(np.uint8)
        for a in report.roi.anomalies:
            x0, y0, x1, y1 = a.bbox_xyxy
            cv2.rectangle(roi_vis, (x0, y0), (x1, y1), (255, 255, 0), 2)
        cols[3].image(
            roi_vis,
            caption=f"ROI mask (-{report.roi.token_savings_estimate_pct:.0f}% tokens)",
            width="stretch",
        )
        cols[4].image(
            overlay_heatmap(sess.working_image, sess.heatmap),
            caption=f"{report.cnn.attention_source}",
            width="stretch",
        )
        verdict_color = (
            "green"
            if report.verdict.value == "PASS"
            else ("red" if report.verdict.value.startswith("FAIL") else "orange")
        )
        cols[5].markdown(
            f"### :{verdict_color}[{report.verdict.value}]\nconfidence **{report.confidence:.2f}**\n\n{report.summary}"
        )
        st.subheader("Visual RAG: similar historical cases")
        st.dataframe(
            pd.DataFrame([c.model_dump() for c in report.retrieved_cases]), width="stretch"
        )
        st.subheader("Grounded evidence")
        st.dataframe(pd.DataFrame([e.model_dump() for e in report.evidence]), width="stretch")
        if report.guardrail_overrides:
            st.warning("Guardrails / fallbacks:\n\n- " + "\n- ".join(report.guardrail_overrides))
        st.info(f"Recommended action: {report.recommended_action}")
        with st.expander("Full structured report (Pydantic v2 JSON)"):
            st.json(json.loads(report.model_dump_json()))
    else:
        st.image(image, caption=part_id, width=320)
        st.write("Press **Run hybrid inspection** to execute all stages.")

# ----------------------------------------------------------------------------- tab 2
with tab2:
    gen = IndustrialPartGenerator(SETTINGS.inspection_size, seed=SETTINGS.seed)
    ref = gen.golden_reference()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Fixed-bin histogram drift")
        bins = st.slider("Histogram bins", 2, 255, 51)
        edges = fixed_bin_edges(bins)
        h_img, h_ref = normalized_histogram(image, edges), normalized_histogram(ref, edges)
        fig, ax = plt.subplots(figsize=(6, 3))
        centers = 0.5 * (edges[:-1] + edges[1:])
        ax.plot(centers, h_ref, label="golden reference")
        ax.plot(centers, h_img, label="inspected part")
        ax.set_xlabel("Gray level")
        ax.set_ylabel("p(x)")
        ax.set_title(f"L1 drift = {l1_distance(h_img, h_ref):.3f}")
        ax.legend()
        st.pyplot(fig)
        st.subheader("Integral-image surround-centre saliency")
        center = st.slider("Centre window", 3, 31, 11, 2)
        surround = st.slider("Surround window", 7, 61, 21, 2)
        if surround <= center:
            st.error("Surround window must be larger than the centre window.")
        else:
            sal = surround_center_saliency(image, [(center, surround)])
            st.image(overlay_heatmap(image, sal, alpha=0.5), caption="|s - c| saliency", width=360)
    with c2:
        st.subheader("Custom Canny")
        sigma = st.slider("Gaussian sigma", 0.5, 3.0, 1.2, 0.1)
        low, high = st.slider(
            "Hysteresis thresholds (fraction of max)", 0.01, 0.6, (0.08, 0.2), 0.01
        )
        res = canny(image, sigma=sigma, low=low, high=high)
        st.image(
            res.edges.astype(np.uint8) * 255,
            caption=f"{int(res.edges.sum())} edge pixels",
            width=360,
        )
        st.subheader("RANSAC iteration calculator")
        eps = st.slider("Inlier ratio eps", 0.05, 1.0, 0.5, 0.05)
        m = st.slider("Sample size m", 2, 8, 4)
        alpha = st.select_slider(
            "Failure probability alpha", [0.1, 0.05, 0.01, 0.001, 0.0001], 0.01
        )
        k = ransac_min_iterations(eps, m, alpha)
        st.latex(r"k = \left\lceil \frac{\ln \alpha}{\ln(1-\epsilon^m)} \right\rceil = " + str(k))
        st.write(
            f"Residual failure probability (1 - eps^m)^k = {ransac_failure_probability(eps, m, k):.2e}"
        )
    st.subheader("SIFT matches to the golden reference (Lowe ratio test)")
    ratio = st.slider("Ratio threshold", 0.5, 0.95, 0.8, 0.05)
    ext = SiftFeatureExtractor()
    kp1, d1 = ext.detect_and_compute(image)
    kp2, d2 = ext.detect_and_compute(ref)
    matches = match_descriptors_ratio(d1, d2, ratio)
    dm = [cv2.DMatch(q, t, d) for q, t, d in matches]
    vis = cv2.drawMatches(
        image, kp1, ref, kp2, dm, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    st.image(
        vis,
        caption=f"{len(matches)} ratio-test matches ({len(kp1)} / {len(kp2)} keypoints)",
        width="stretch",
    )

# ----------------------------------------------------------------------------- tab 3
with tab3:
    st.subheader("Segmentation comparator")
    small = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA)
    gray = image.astype(np.float64).mean(axis=2)
    k_clusters = st.slider("K-Means clusters", 2, 8, 4)
    n_sp = st.slider("SLIC superpixels", 50, 400, 150, 25)
    fh_scale = st.slider("Felzenszwalb k (scale)", 50, 1500, 400, 50)
    otsu = gray > otsu_threshold(gray)
    km = kmeans_segmentation(small, k=k_clusters, spatial=True, spatial_weight=0.6)
    sp = slic_superpixels(image, n_segments=n_sp)
    rw = raw_watershed(image)
    mw = marker_watershed(image)
    fh = felzenszwalb_fast(image, scale=fh_scale, min_size=40)
    panels = [
        ("Otsu", label2rgb(otsu.astype(int), image=image, alpha=0.4, bg_label=-1), 2),
        (
            "K-Means (RGBxy)",
            label2rgb(km, image=small, alpha=0.45, bg_label=-1),
            count_segments(km),
        ),
        ("SLIC", mark_boundaries(image, sp), count_segments(sp)),
        ("Raw watershed", mark_boundaries(image, rw, color=(1, 0, 0)), count_segments(rw)),
        (
            "Marker watershed",
            label2rgb(mw, image=image, alpha=0.5, bg_label=0),
            count_segments(mw, ignore_background=True),
        ),
        ("Felzenszwalb", mark_boundaries(image, fh, color=(0, 1, 1)), count_segments(fh)),
    ]
    cols = st.columns(3)
    for i, (name, vis_img, n) in enumerate(panels):
        cols[i % 3].image(
            np.clip(vis_img, 0, 1) if vis_img.dtype != np.uint8 else vis_img,
            caption=f"{name}: {n} segments",
            width="stretch",
        )

# ----------------------------------------------------------------------------- tab 4
with tab4:
    st.subheader("Live architecture comparison (128 x 128 input)")
    rows = []
    for name in MODEL_REGISTRY:
        model = build_model(name)
        macs = profile_macs(model, (3, 128, 128))
        rows.append(
            {
                "model": MODEL_DISPLAY_NAMES[name],
                "params": count_parameters(model),
                "MACs (M)": round(macs / 1e6, 1),
                "FLOPs (M)": round(2 * macs / 1e6, 1),
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch")
    n_out = st.slider("Depthwise-separable: output channels N", 8, 512, 128)
    d_k = st.slider("Kernel size D_K", 3, 7, 3, 2)
    st.latex(
        r"\frac{\text{DW-sep cost}}{\text{standard cost}} = \frac{1}{N} + \frac{1}{D_K^2} = "
        + f"{depthwise_separable_cost_ratio(n_out, d_k):.4f}"
    )
    st.write(
        f"Theoretical speed-up: **{1 / depthwise_separable_cost_ratio(n_out, d_k):.1f}x**; receptive field of n stacked 3x3 convs = 1 + 2n (n=3 -> {1 + 2 * 3})."
    )
    st.subheader("Verified benchmark results")
    metrics = SETTINGS.metrics_dir / "ablation_results.json"
    if metrics.exists():
        res = json.loads(metrics.read_text(encoding="utf-8"))
        st.dataframe(pd.DataFrame(res["classification"]), width="stretch")
        st.json(res["retrieval_precision_at_3"])
        st.json(res["end_to_end"])
    else:
        st.info("Run `python benchmarks/run_cv_vs_cnn_ablation.py` to produce verified metrics.")
    chart = PROJECT_ROOT / "docs" / "assets" / "ablation_benchmarks.png"
    if chart.exists():
        st.image(str(chart), width="stretch")
