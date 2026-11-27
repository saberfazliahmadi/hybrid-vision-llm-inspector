"""Reproducible Classical-CV vs. CNN ablation on the synthetic industrial dataset.

Steps
-----
1. Generate a balanced dataset at 256 px with factory conditions (pose
   misalignment, salt-and-pepper noise, illumination drift).
2. Apply the deterministic classical gate exactly as in production (impulse-noise
   detection -> 3x3 median, SIFT + RANSAC registration to the golden reference) and
   downsample to the 128 px CNN input. Raw (ungated) copies are kept for ablation.
3. Evaluate: grayscale histogram 1-NN (2/10/51/255 bins), BoVW (dense SIFT +
   MiniBatchKMeans + TF-IDF, linear SVM), MiniVGGNet, MiniInceptionNet, MobileNetSE,
   ResNetCBAM, plus MobileNetSE trained on raw images (gate ablation).
4. Retrieval Precision@3 (BoVW TF-IDF vs. CNN GAP embeddings).
5. End-to-end orchestrator run (mock LLM) for verdict accuracy, guardrails and ROI
   token reduction.

Outputs: ``artifacts/metrics/ablation_results.json``, ``benchmarks/results_summary.md``
and the benchmark block of ``README.md``; checkpoints in ``artifacts/checkpoints``.

Usage::

    python benchmarks/run_cv_vs_cnn_ablation.py            # full run (~25-35 min CPU)
    python benchmarks/run_cv_vs_cnn_ablation.py --quick    # smoke run (~3 min)
    python benchmarks/run_cv_vs_cnn_ablation.py --e2e-only # re-run orchestrator stage only
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC

from vision_llm_inspector.classical_cv.filters_edges import (
    denoise_rgb_median,
    estimate_salt_pepper_fraction,
)
from vision_llm_inspector.classical_cv.model_fitting import ReferenceAligner
from vision_llm_inspector.cnn.architectures import MODEL_DISPLAY_NAMES, build_model
from vision_llm_inspector.cnn.complexity import count_parameters, measure_latency_ms, profile_macs
from vision_llm_inspector.cnn.trainer import (
    TrainConfig,
    evaluate,
    images_to_tensor,
    set_seed,
    train_model,
)
from vision_llm_inspector.config import PROJECT_ROOT, Settings
from vision_llm_inspector.data.industrial_generator import CLASS_NAMES, IndustrialPartGenerator
from vision_llm_inspector.retrieval.bovw_index import (
    BoVWIndex,
    HistogramNNClassifier,
    precision_at_k,
)
from vision_llm_inspector.retrieval.cnn_vector_store import CNNVectorStore, l2_normalize

INSPECTION_SIZE = 256
CNN_SIZE = 128
SEED = 7
_ALIGNER: ReferenceAligner | None = None
_GEN: IndustrialPartGenerator | None = None


# ----------------------------------------------------------------------------- data
def _init_worker() -> None:
    global _ALIGNER, _GEN
    cv2.setNumThreads(1)
    _GEN = IndustrialPartGenerator(INSPECTION_SIZE, seed=SEED)
    _ALIGNER = ReferenceAligner(_GEN.golden_reference())


def _make_sample(task: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, int, bool, bool]:
    """Generate one augmented sample and its gated version (runs in a worker)."""
    assert _GEN is not None and _ALIGNER is not None
    label, idx = task
    aug = np.random.default_rng(np.random.SeedSequence([SEED, label, idx, 2]))
    kwargs = {
        "misalign": bool(aug.random() < 0.6),
        "noise": float(aug.uniform(0.01, 0.03)) if aug.random() < 0.3 else 0.0,
        "drift": bool(aug.random() < 0.5),
    }
    img = _GEN.generate(label, idx, **kwargs).image
    denoised = img
    noisy = estimate_salt_pepper_fraction(img) > Settings().salt_pepper_threshold
    if noisy:
        denoised = denoise_rgb_median(img)
    al = _ALIGNER.align(denoised)
    gated = al.aligned if al.success else denoised
    raw128 = cv2.resize(img, (CNN_SIZE, CNN_SIZE), interpolation=cv2.INTER_AREA)
    gated128 = cv2.resize(gated, (CNN_SIZE, CNN_SIZE), interpolation=cv2.INTER_AREA)
    return raw128, gated128, label, al.success, noisy


def build_split(n_per_class: int, offset: int, workers: int) -> dict[str, np.ndarray]:
    """Generate a balanced split (raw + gated) in parallel."""
    tasks = [(lbl, offset + i) for lbl in range(len(CLASS_NAMES)) for i in range(n_per_class)]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        out = list(ex.map(_make_sample, tasks, chunksize=8))
    return {
        "raw": np.stack([o[0] for o in out]),
        "gated": np.stack([o[1] for o in out]),
        "y": np.array([o[2] for o in out], dtype=np.int64),
        "aligned": np.array([o[3] for o in out]),
        "denoised": np.array([o[4] for o in out]),
    }


# ----------------------------------------------------------------------------- helpers
def _timed_predict(fn: Any, x: Any) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    pred = fn(x)
    return np.asarray(pred), (time.perf_counter() - t0) * 1e3 / len(x)


def _metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy_pct": round(100.0 * float((pred == y).mean()), 2),
        "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
    }


def run(quick: bool) -> dict[str, Any]:
    """Execute the full benchmark and return the results dictionary."""
    settings = Settings()
    set_seed(SEED)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    workers = max(1, min(8, (os.cpu_count() or 2) - 1))
    n_train, n_val, n_test = (40, 12, 20) if quick else (200, 40, 75)
    epochs = 4 if quick else 15

    t0 = time.perf_counter()
    print(
        f"[data] generating {4 * (n_train + n_val + n_test)} samples at {INSPECTION_SIZE}px ...",
        flush=True,
    )
    train = build_split(n_train, 0, workers)
    val = build_split(n_val, 50_000, workers)
    test = build_split(n_test, 100_000, workers)
    gate_stats = {
        "alignment_success_pct": round(
            100.0
            * float(np.concatenate([train["aligned"], val["aligned"], test["aligned"]]).mean()),
            2,
        ),
        "denoised_pct": round(
            100.0
            * float(np.concatenate([train["denoised"], val["denoised"], test["denoised"]]).mean()),
            2,
        ),
        "generation_and_gating_s": round(time.perf_counter() - t0, 1),
    }
    print(f"[data] done: {gate_stats}", flush=True)

    rows: list[dict[str, Any]] = []
    y_tr, y_te = train["y"], test["y"]

    # --- Classical: histogram nearest neighbour ------------------------------------
    for bins in (2, 10, 51, 255):
        clf = HistogramNNClassifier(bins).fit(train["gated"], y_tr)
        pred, lat = _timed_predict(clf.predict, test["gated"])
        rows.append(
            {
                "model": f"Histogram 1-NN ({bins} bins)",
                "family": "classical",
                "params": clf.stored_values,
                "flops_m": None,
                "latency_ms": round(lat, 3),
                **_metrics(y_te, pred),
            }
        )
        print(f"[hist] {bins:3d} bins -> {rows[-1]['accuracy_pct']}%", flush=True)
    clf_raw = HistogramNNClassifier(51).fit(train["raw"], y_tr)
    pred, lat = _timed_predict(clf_raw.predict, test["raw"])
    rows.append(
        {
            "model": "Histogram 1-NN (51 bins, raw / no gate)",
            "family": "ablation",
            "params": clf_raw.stored_values,
            "flops_m": None,
            "latency_ms": round(lat, 3),
            **_metrics(y_te, pred),
        }
    )

    # --- Classical: BoVW ---------------------------------------------------------
    t_b = time.perf_counter()
    bovw = BoVWIndex(n_words=64 if quick else 128, seed=SEED).fit(train["gated"], y_tr)
    feats_tr = bovw.doc_vectors
    svm = LinearSVC(C=1.0, random_state=SEED, max_iter=5000).fit(feats_tr, y_tr)

    def bovw_predict(images: np.ndarray) -> np.ndarray:
        return svm.predict(bovw.transform(images))

    pred, lat = _timed_predict(bovw_predict, test["gated"])
    rows.append(
        {
            "model": "BoVW (dense SIFT + K-Means + TF-IDF + LinearSVC)",
            "family": "classical",
            "params": int(bovw.n_words * 128 + svm.coef_.size),
            "flops_m": None,
            "latency_ms": round(lat, 3),
            **_metrics(y_te, pred),
        }
    )
    print(
        f"[bovw] -> {rows[-1]['accuracy_pct']}% (fit {time.perf_counter() - t_b:.1f}s)", flush=True
    )
    test_tfidf = bovw.transform(test["gated"])
    bovw_hits = [[h.label for h in bovw.query_vector(v, 3)] for v in test_tfidf]
    retrieval = {"BoVW TF-IDF (inverted index)": round(precision_at_k(bovw_hits, y_te, 3), 4)}

    # --- CNNs ---------------------------------------------------------------------
    ckpt_dir = settings.checkpoints_dir
    x_tr, x_va, x_te = (images_to_tensor(d["gated"]) for d in (train, val, test))
    t_tr, t_va = torch.from_numpy(y_tr), torch.from_numpy(val["y"])
    cnn_models: dict[str, torch.nn.Module] = {}
    histories: dict[str, Any] = {}
    for name in ("mini_vgg", "mini_inception", "mobilenet_se", "resnet_cbam"):
        print(f"[cnn] training {name} ({epochs} epochs) ...", flush=True)
        model = build_model(name)
        hist = train_model(
            model,
            x_tr,
            t_tr,
            x_va,
            t_va,
            TrainConfig(epochs=epochs, seed=SEED),
            checkpoint_path=ckpt_dir / f"{name}.pt",
        )
        ev = evaluate(model, x_te, y_te)
        macs = profile_macs(model, (3, CNN_SIZE, CNN_SIZE))
        rows.append(
            {
                "model": MODEL_DISPLAY_NAMES[name],
                "family": "cnn",
                "params": count_parameters(model),
                "flops_m": round(2 * macs / 1e6, 2),
                "latency_ms": round(
                    measure_latency_ms(model, (3, CNN_SIZE, CNN_SIZE), n_runs=50), 3
                ),
                "accuracy_pct": round(100 * ev.accuracy, 2),
                "macro_f1": round(ev.macro_f1, 4),
            }
        )
        histories[name] = {
            "best_val_acc": hist.best_val_acc,
            "best_epoch": hist.best_epoch,
            "train_time_s": round(hist.train_time_s, 1),
            "val_acc": hist.val_acc,
            "confusion_test": ev.confusion,
        }
        cnn_models[name] = model
        print(
            f"[cnn] {name} -> test {rows[-1]['accuracy_pct']}% (train {hist.train_time_s:.0f}s)",
            flush=True,
        )

    print("[cnn] gate ablation: mobilenet_se on raw images ...", flush=True)
    raw_model = build_model("mobilenet_se")
    hist = train_model(
        raw_model,
        images_to_tensor(train["raw"]),
        t_tr,
        images_to_tensor(val["raw"]),
        t_va,
        TrainConfig(epochs=epochs, seed=SEED),
        verbose=False,
    )
    ev = evaluate(raw_model, images_to_tensor(test["raw"]), y_te)
    rows.append(
        {
            "model": "MobileNetSE (raw / no gate)",
            "family": "ablation",
            "params": count_parameters(raw_model),
            "flops_m": next(r["flops_m"] for r in rows if r["model"] == "MobileNetSE"),
            "latency_ms": next(r["latency_ms"] for r in rows if r["model"] == "MobileNetSE"),
            "accuracy_pct": round(100 * ev.accuracy, 2),
            "macro_f1": round(ev.macro_f1, 4),
        }
    )
    print(f"[cnn] raw mobilenet_se -> {rows[-1]['accuracy_pct']}%", flush=True)

    for name in ("resnet_cbam", "mobilenet_se"):
        store = CNNVectorStore(cnn_models[name], CNN_SIZE)
        emb_tr, emb_te = store.embed(train["gated"]), store.embed(test["gated"])
        sims = l2_normalize(emb_te) @ l2_normalize(emb_tr).T
        top = np.argsort(-sims, axis=1, kind="stable")[:, :3]
        retrieval[f"{MODEL_DISPLAY_NAMES[name]} GAP embedding (cosine)"] = round(
            precision_at_k(y_tr[top].tolist(), y_te, 3), 4
        )
    print(f"[retrieval] P@3 {retrieval}", flush=True)

    # --- End-to-end orchestrator ------------------------------------------------
    e2e = run_end_to_end(settings, n_per_class=8 if quick else 40)

    return {
        "meta": {
            "quick": quick,
            "seed": SEED,
            "inspection_size": INSPECTION_SIZE,
            "cnn_input_size": CNN_SIZE,
            "n_train": int(len(y_tr)),
            "n_val": int(len(val["y"])),
            "n_test": int(len(y_te)),
            "epochs": epochs,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "cpu_threads": torch.get_num_threads(),
            "processor": platform.processor(),
            "total_runtime_s": round(time.perf_counter() - t0, 1),
        },
        "classical_gate": gate_stats,
        "classification": rows,
        "retrieval_precision_at_3": retrieval,
        "training": histories,
        "end_to_end": e2e,
    }


def run_end_to_end(settings: Settings, n_per_class: int) -> dict[str, Any]:
    """Run the full orchestrator (mock LLM) on fresh factory-condition samples."""
    from vision_llm_inspector.llm_integration.orchestrator import HybridInspectionOrchestrator
    from vision_llm_inspector.llm_integration.schemas import CLASS_TO_VERDICT, InspectionVerdict

    print(f"[e2e] orchestrator on {4 * n_per_class} parts ...", flush=True)
    orch = HybridInspectionOrchestrator(settings, model_name="resnet_cbam", provider="mock")
    gen = IndustrialPartGenerator(INSPECTION_SIZE, seed=SEED)
    correct = manual = wrong = 0
    overrides = 0
    hole_ok = 0
    savings_defect: list[float] = []
    false_roi_pass = 0
    latencies: list[float] = []
    per_class: dict[str, dict[str, int]] = {
        c: {"correct": 0, "manual_review": 0, "wrong": 0} for c in CLASS_NAMES
    }
    for label, cname in enumerate(CLASS_NAMES):
        for i in range(n_per_class):
            idx = 200_000 + i
            aug = np.random.default_rng(np.random.SeedSequence([SEED, label, idx, 3]))
            sample = gen.generate(
                label,
                idx,
                misalign=True,
                noise=float(aug.uniform(0.01, 0.03)) if aug.random() < 0.3 else 0.0,
                drift=bool(aug.random() < 0.5),
            )
            report, _ = orch.inspect(sample.image, part_id=f"{cname}-{i}")
            latencies.append(report.telemetry.total_latency_ms)
            expected = CLASS_TO_VERDICT[cname]
            if report.verdict == expected:
                correct += 1
                per_class[cname]["correct"] += 1
            elif report.verdict == InspectionVerdict.MANUAL_REVIEW:
                manual += 1
                per_class[cname]["manual_review"] += 1
            else:
                wrong += 1
                per_class[cname]["wrong"] += 1
            overrides += bool(report.guardrail_overrides)
            subtype = sample.defect_subtype
            holes_should_fail = subtype.startswith(("missing_hole", "deformed_hole"))
            hole_ok += (len(report.geometry.missing_hole_indices) > 0) == holes_should_fail
            if cname == "pass_ok":
                false_roi_pass += bool(report.roi.anomalies)
            else:
                savings_defect.append(report.roi.token_savings_estimate_pct)
    n = 4 * n_per_class
    res = {
        "n_parts": n,
        "verdict_accuracy_pct": round(100 * correct / n, 2),
        "manual_review_pct": round(100 * manual / n, 2),
        "wrong_automatic_verdict_pct": round(100 * wrong / n, 2),
        "accuracy_on_automatic_decisions_pct": round(100 * correct / max(1, correct + wrong), 2),
        "guardrail_override_pct": round(100 * overrides / n, 2),
        "hole_check_agreement_pct": round(100 * hole_ok / n, 2),
        "roi_token_savings_defect_parts_pct": round(float(np.mean(savings_defect)), 2),
        "false_roi_rate_pass_parts_pct": round(100 * false_roi_pass / n_per_class, 2),
        "median_latency_ms": round(float(np.median(latencies)), 1),
        "per_class": per_class,
    }
    print(f"[e2e] {res}", flush=True)
    return res


# ----------------------------------------------------------------------------- reporting
def _fmt(v: Any, digits: int = 2) -> str:
    if v is None:
        return "-"
    if isinstance(v, int):
        return f"{v:,}"
    return f"{v:.{digits}f}"


def render_markdown(res: dict[str, Any]) -> str:
    """Render the verified results as Markdown tables."""
    m, g, e = res["meta"], res["classical_gate"], res["end_to_end"]
    lines = [
        f"_Auto-generated by `benchmarks/run_cv_vs_cnn_ablation.py` (seed {m['seed']}, "
        f"{m['n_train']} train / {m['n_val']} val / {m['n_test']} test images, {m['epochs']} epochs, "
        f"CPU: {m['cpu_threads']} torch threads, Python {m['python']}, torch {m['torch']})._",
        "",
        f"Classical gate on the generated factory-condition data: SIFT+RANSAC registration success "
        f"**{g['alignment_success_pct']:.2f}%**, impulse-noise denoising triggered on {g['denoised_pct']:.2f}% of images.",
        "",
        "| Model | Family | Test Acc. (%) | Macro F1 | Params / stored values | FLOPs (M) | CPU latency (ms/img) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in res["classification"]:
        lines.append(
            f"| {r['model']} | {r['family']} | {_fmt(r['accuracy_pct'])} | {_fmt(r['macro_f1'], 3)} | "
            f"{_fmt(r['params'])} | {_fmt(r['flops_m'])} | {_fmt(r['latency_ms'], 3)} |"
        )
    lines += ["", "| Retrieval (test queries vs. train index) | Precision@3 |", "|---|---:|"]
    for k, v in res["retrieval_precision_at_3"].items():
        lines.append(f"| {k} | {v:.3f} |")
    lines += [
        "",
        f"**End-to-end orchestrator** (ResNetCBAM + mock LLM, {e['n_parts']} fresh parts, all misaligned, 30% noisy, 50% drifted):",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Correct final verdict | {e['verdict_accuracy_pct']:.2f}% |",
        f"| Routed to MANUAL_REVIEW | {e['manual_review_pct']:.2f}% |",
        f"| Wrong automatic verdict | {e['wrong_automatic_verdict_pct']:.2f}% |",
        f"| Accuracy on automatic decisions | {e['accuracy_on_automatic_decisions_pct']:.2f}% |",
        f"| Reports with a deterministic guardrail override | {e['guardrail_override_pct']:.2f}% |",
        f"| Hough hole-check agreement with ground truth | {e['hole_check_agreement_pct']:.2f}% |",
        f"| ROI image-token reduction on defective parts | {e['roi_token_savings_defect_parts_pct']:.2f}% |",
        f"| Clean parts with a (false) ROI proposal | {e['false_roi_rate_pass_parts_pct']:.2f}% |",
        f"| Median end-to-end latency (CPU) | {e['median_latency_ms']:.1f} ms |",
    ]
    return "\n".join(lines)


def inject_readme(markdown: str, readme: Path) -> None:
    """Replace the block between the benchmark markers in README.md."""
    start, end = "<!-- BENCHMARK:START -->", "<!-- BENCHMARK:END -->"
    if not readme.exists():
        return
    text = readme.read_text(encoding="utf-8")
    if start in text and end in text:
        head, rest = text.split(start, 1)
        _, tail = rest.split(end, 1)
        readme.write_text(f"{head}{start}\n{markdown}\n{end}{tail}", encoding="utf-8")


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--quick", action="store_true", help="small smoke-test configuration")
    parser.add_argument(
        "--e2e-only",
        action="store_true",
        help="reuse trained checkpoints and existing metrics; re-run only the orchestrator stage",
    )
    args = parser.parse_args()
    settings = Settings()
    if args.e2e_only:
        res = json.loads(
            (settings.metrics_dir / "ablation_results.json").read_text(encoding="utf-8")
        )
        t0 = time.perf_counter()
        res["end_to_end"] = run_end_to_end(settings, n_per_class=res["end_to_end"]["n_parts"] // 4)
        res["meta"]["end_to_end_rerun_s"] = round(time.perf_counter() - t0, 1)
    else:
        res = run(args.quick)
    settings.metrics_dir.mkdir(parents=True, exist_ok=True)
    name = (
        "ablation_results_quick.json"
        if args.quick and not args.e2e_only
        else "ablation_results.json"
    )
    (settings.metrics_dir / name).write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = render_markdown(res)
    if not args.quick or args.e2e_only:
        summary = PROJECT_ROOT / "benchmarks" / "results_summary.md"
        summary.write_text("# Benchmark Results (verified)\n\n" + md + "\n", encoding="utf-8")
        inject_readme(md, PROJECT_ROOT / "README.md")
    print("\n" + md)


if __name__ == "__main__":
    main()
