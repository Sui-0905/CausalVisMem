"""Multi-Model Publication Asset Compiler for CausalVisMem (v2.1 — SIGIR 2027 Resources Track).

Automatically discovers & merges ALL completed Frozen Test evaluation runs per backbone model
(`gpt-4.1-mini`, `gpt-5.4-mini`, `gpt-5.4`, `gemini-3.1-flash-lite`, `gemini-3.5-flash-lite`,
and any BUPT GPU open-weight VLMs such as `Qwen3-VL-8B-Instruct`, `InternVL3-8B`):
  - Cleanly replaces the shortcut static-summary Mem0 rows with 100% Fair LLM-Consolidated
    `Mem0-Text (LLM)` & `Mem0-Pixels (LLM)` (`fair_mem0_*`) that respect `turn_overrides` and
    measure genuine write-time consolidation tokens & latency!
  - Exact micro-weighted paired counterfactual metrics (CVC, Image-Swap CVC, EVI-CF MPFR, VSR)
  - 6 vector PDF + 300-DPI PNG publication figures:
      Fig 1: Multi-Model 5-Arm Causal Disentanglement & Counterfactual Consistency
      Fig 2: Architecture Comparison (Correlational MCQ Acc vs Paired CVC vs EVI-CF MPFR)
      Fig 3: VisStateMem v3 Three-Module Ablation & Token Efficiency Pareto Frontier
      Fig 4: Cognitive Psychology Diagnostics (WMS/CVLT Recognition-Recall Gap + Dual-Judge)
      Fig 5: Seven-Stage Lifecycle Failure Attribution Breakdown Across Architectures
      Fig 6: Long-Horizon Retention Curve (Early S1-6 / Mid S7-13 / Late S14-20)
  - 4 clean `booktabs` LaTeX tables:
      Tab 1: Main Cross-Model 5-Arm & Architecture Benchmark Table
      Tab 2: VisStateMem v3 Controlled 3-Module Ablation (gpt-4.1-mini + gpt-5.4-mini)
      Tab 3: Open-Ended Free Recall RRG & Cross-Family Dual-Judge Diagnostics
      Tab 4: Dense Neural Retrieval & No-Session-Hint IR Stress Test (Recall@4, Acc, CVC, MPFR)
  - Master JSON (`results/paper_assets/master_metrics.json`) for zero-drift paper authoring!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval_harness import mcnemar_pvalue  # noqa: E402

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    }
)


def micro_cf_stats(cflist: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute exact micro-weighted CVC, VSR, Image-Swap CVC, and EVI-CF MPFR across all scenarios."""
    tot_n = sum(c["n_pairs"] for c in cflist)
    tot_both = sum(round(c["paired_consistency"] * c["n_pairs"]) for c in cflist)
    tot_stub = sum(round(c["stubbornness_rate"] * c["n_pairs"]) for c in cflist)
    sn = sum(c["by_intervention"]["image_swap"]["n_pairs"] for c in cflist)
    sb = sum(round(c["by_intervention"]["image_swap"]["paired_consistency"] * c["by_intervention"]["image_swap"]["n_pairs"]) for c in cflist)
    fn = sum(c["by_intervention"]["feedback_flip_mpfr"]["n_pairs"] for c in cflist)
    fb = sum(round(c["by_intervention"]["feedback_flip_mpfr"]["paired_consistency"] * c["by_intervention"]["feedback_flip_mpfr"]["n_pairs"]) for c in cflist)
    return {
        "n_pairs": tot_n,
        "cvc": round(tot_both / max(1, tot_n), 4),
        "cvc_hits": tot_both,
        "vsr": round(tot_stub / max(1, tot_n), 4),
        "swap_n": sn,
        "swap_cvc": round(sb / max(1, sn), 4),
        "swap_hits": sb,
        "mpfr_n": fn,
        "mpfr": round(fb / max(1, fn), 4),
        "mpfr_hits": fb,
    }


def load_run(run_dir: Path) -> Dict[str, Any]:
    s_raw = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    recs = [json.loads(l) for l in (run_dir / "records.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cf_micro = {k: micro_cf_stats(v) for k, v in s_raw.get("counterfactual_metrics", {}).items()}
    return {"run_ids": [run_dir.name], "summary": dict(s_raw["summary"]), "cf_micro": cf_micro, "records": recs}


def merge_runs(base: Optional[Dict[str, Any]], extra: Dict[str, Any]) -> Dict[str, Any]:
    """Merge supplementary symmetry / external baseline runs into a model's master bundle."""
    if base is None:
        return extra
    merged_summary = dict(base["summary"])
    merged_summary.update(extra["summary"])
    merged_cf = dict(base["cf_micro"])
    merged_cf.update(extra["cf_micro"])
    # Deduplicate records by (system_name, arm, question_id) preferring newer `extra`
    rec_map: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for r in base["records"]:
        rec_map[(r["system_name"], r["arm"], r["question_id"])] = r
    for r in extra["records"]:
        rec_map[(r["system_name"], r["arm"], r["question_id"])] = r
    return {
        "run_ids": base["run_ids"] + extra["run_ids"],
        "summary": merged_summary,
        "cf_micro": merged_cf,
        "records": list(rec_map.values()),
    }


def load_evidence_sessions(release_dir: Path) -> Dict[str, set[int]]:
    ev_map: Dict[str, set[int]] = {}
    for sc_dir in sorted(p for p in release_dir.iterdir() if p.is_dir()):
        qp = sc_dir / "qa_verified.json"
        if qp.exists():
            for q in json.loads(qp.read_text(encoding="utf-8")):
                ev_map[q["question_id"]] = set(q.get("evidence_sessions", []))
    return ev_map


def compute_retrieval_recall(records: List[Dict[str, Any]], ev_map: Dict[str, set[int]]) -> Dict[str, float]:
    by_sys: Dict[str, List[bool]] = {}
    for r in records:
        if r["arm"] != "full":
            continue
        ev = ev_map.get(r["question_id"])
        if not ev:
            continue
        hit = ev.issubset(set(r.get("retrieved_sessions") or []))
        by_sys.setdefault(r["system_name"], []).append(hit)
    return {sn: round(sum(v) / max(1, len(v)), 4) for sn, v in by_sys.items()}


def compute_mcnemar_table(records: List[Dict[str, Any]], model: str) -> Dict[str, Dict[str, Any]]:
    by_key: Dict[str, Dict[str, bool]] = {}
    for r in records:
        if r["arm"] != "counterfactual_swap":
            by_key.setdefault(f"{r['system_name']}::{r['arm']}", {})[r["question_id"]] = bool(r["mcq_correct"])
    checks = [
        (f"full_context_{model}::full", f"full_context_{model}::text_blind", "visual_gain"),
        (f"full_context_{model}::full", f"full_context_{model}::caption_only", "pixel_gain"),
        (f"full_context_{model}::full", f"full_context_{model}::memory_blind", "memory_gain"),
        (f"rawpixel_delivery_{model}::full", f"caption_rag_{model}::full", "delivery_gain"),
        (f"visstatemem_{model}::full", f"full_context_{model}::full", "vsm_vs_full"),
        (f"visstatemem_{model}::full", f"caption_rag_{model}::full", "vsm_vs_caprag"),
        (f"visstatemem_{model}::full", f"fair_mem0_text_{model}::full", "vsm_vs_fair_mem0_text"),
        (f"visstatemem_{model}::full", f"fair_mem0_pixels_{model}::full", "vsm_vs_fair_mem0_pixels"),
        (f"visstatemem_{model}::full", f"visstatemem_u0b1e1_{model}::full", "vsm_vs_no_visual"),
        (f"dense_visstatemem_{model}::full", f"dense_visstatemem_nohint_{model}::full", "hint_vs_nohint_vsm"),
    ]
    out: Dict[str, Dict[str, Any]] = {}
    for ka, kb, name in checks:
        if ka in by_key and kb in by_key:
            qids = sorted(set(by_key[ka]) & set(by_key[kb]))
            if not qids:
                continue
            va = [by_key[ka][q] for q in qids]
            vb = [by_key[kb][q] for q in qids]
            out[name] = {
                "n": len(qids),
                "delta_pp": round((sum(va) - sum(vb)) / max(1, len(qids)) * 100.0, 2),
                "p_value": float(mcnemar_pvalue(va, vb)),
            }
    return out


MODEL_DISPLAY_ORDER = [
    "gpt-4.1-mini",
    "gpt-5.4-mini",
    "gpt-5.4",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "Qwen3-VL-8B-Instruct",
    "InternVL3-8B",
]


def ordered_models(runs: Dict[str, Dict[str, Any]]) -> List[str]:
    known = [m for m in MODEL_DISPLAY_ORDER if m in runs]
    extra = [m for m in sorted(runs) if m not in known]
    return known + extra


def plot_fig1_multimodel_disentanglement(runs: Dict[str, Dict[str, Any]], out_dir: Path) -> Path:
    models = ordered_models(runs)
    x = np.arange(len(models))
    w = 0.14
    fig, ax = plt.subplots(figsize=(max(7.4, 1.75 * len(models) + 1.4), 3.7))

    arms_cfg = [
        ("Memory-Blind", "memory_blind", "full_context", "#d9d9d9", "#555555"),
        ("Text-Blind", "text_blind", "full_context", "#a6a6a6", None),
        ("Caption-Only", "caption_only", "full_context", "#6baed6", None),
        ("FullContext (20 img)", "full", "full_context", "#2171b5", None),
        ("VisStateMem v3 (3.9 img)", "full", "visstatemem", "#e6550d", None),
        ("VisStateMem CVC", "cvc", "visstatemem", "#31a354", None),
    ]
    offsets = np.linspace(-2.5 * w, 2.5 * w, len(arms_cfg))

    for off, (lbl, arm_k, arch_k, col, ec) in zip(offsets, arms_cfg):
        vals = []
        for m in models:
            r = runs[m]
            if arm_k == "cvc":
                vals.append(r["cf_micro"].get(f"{arch_k}_{m}", {}).get("cvc", 0.0) * 100.0)
            else:
                vals.append(r["summary"].get(f"{arch_k}_{m}::{arm_k}", {}).get("mcq_acc", 0.0) * 100.0)
        bars = ax.bar(x + off, vals, w, label=lbl, color=col, edgecolor=ec or "none", linewidth=0.6)
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax.text(b.get_x() + b.get_width() / 2.0, h + 1.1, f"{h:.0f}", ha="center", va="bottom", fontsize=6.5)

    ax.axhline(25.0, linestyle="--", color="#666666", linewidth=0.9, label="Random Chance (25%)")
    ax.set_ylabel("Accuracy / Paired CVC (%)")
    ax.set_title("Five-Arm Causal Visual Memory Disentanglement Across Frontier MLLMs (Frozen Test, n=355)")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=10 if len(models) >= 5 else 0)
    ax.set_ylim(0, 108)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False)
    fig.tight_layout()
    p_pdf = out_dir / "fig1_multimodel_disentanglement.pdf"
    fig.savefig(p_pdf, bbox_inches="tight")
    fig.savefig(out_dir / "fig1_multimodel_disentanglement.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p_pdf


def plot_fig2_correlational_vs_counterfactual(run: Dict[str, Any], model: str, out_dir: Path) -> Path:
    """Compares Correlational MCQ Acc vs Paired CVC vs EVI-CF MPFR across fair memory architectures."""
    arch_order = [
        ("Mem0-Text\n(LLM)", f"fair_mem0_text_{model}", "full"),
        ("CaptionRAG", f"caption_rag_{model}", "full"),
        ("Mem0-Pixels\n(LLM)", f"fair_mem0_pixels_{model}", "full"),
        ("FullContext\n(20 img)", f"full_context_{model}", "full"),
        ("RawPixel\n(4.1 img)", f"rawpixel_delivery_{model}", "full"),
        ("VisStateMem v3\n(3.9 img)", f"visstatemem_{model}", "full"),
        ("Oracle\nCeiling", f"oracle_{model}", "oracle"),
    ]
    present = [(lbl, sn, arm) for lbl, sn, arm in arch_order if f"{sn}::{arm}" in run["summary"]]
    x = np.arange(len(present))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.0, 3.6))

    acc_v = [run["summary"][f"{sn}::{arm}"]["mcq_acc"] * 100.0 for _, sn, arm in present]
    cvc_v = [run["cf_micro"].get(sn, {}).get("cvc", 0.0) * 100.0 for _, sn, _ in present]
    mpfr_v = [run["cf_micro"].get(sn, {}).get("mpfr", 0.0) * 100.0 for _, sn, _ in present]

    b1 = ax.bar(x - w, acc_v, w, label="Correlational MCQ Acc (n=355)", color="#3182bd")
    b2 = ax.bar(x, cvc_v, w, label="Paired Counterfactual CVC (n=89)", color="#fd8d3c")
    b3 = ax.bar(x + w, mpfr_v, w, label="EVI-CF Feedback-Flip MPFR (n=37)", color="#31a354")

    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2.0, h + 1.1, f"{h:.1f}", ha="center", va="bottom", fontsize=6.4)

    ax.set_ylabel("Score (%)")
    ax.set_title(f"Correlational Accuracy vs. Paired Counterfactual Consistency ({model}, Frozen Test)")
    ax.set_xticks(x)
    ax.set_xticklabels([p[0] for p in present])
    ax.set_ylim(0, 110)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False, ncol=3)
    fig.tight_layout()
    p_pdf = out_dir / "fig2_correlational_vs_counterfactual.pdf"
    fig.savefig(p_pdf, bbox_inches="tight")
    fig.savefig(out_dir / "fig2_correlational_vs_counterfactual.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p_pdf


def plot_fig3_pareto_and_ablation(run: Dict[str, Any], model: str, out_dir: Path) -> Path:
    """Two-panel figure: (a) CVC vs Input Tokens Pareto Frontier; (b) VisStateMem v3 3-Module Ablation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

    pts = [
        ("Mem0-Text (LLM)", f"fair_mem0_text_{model}", "full", "#969696", "o"),
        ("CaptionRAG", f"caption_rag_{model}", "full", "#6baed6", "o"),
        ("Mem0-Pixels (LLM)", f"fair_mem0_pixels_{model}", "full", "#756bb1", "D"),
        ("FullContext (20 img)", f"full_context_{model}", "full", "#2171b5", "s"),
        ("RawPixel (4.1 img)", f"rawpixel_delivery_{model}", "full", "#41ab5d", "^"),
        ("VisStateMem v3 (3.9 img)", f"visstatemem_{model}", "full", "#e6550d", "*"),
        ("Oracle (1.6 img)", f"oracle_{model}", "oracle", "#238b45", "P"),
    ]
    offsets_map = {
        "Oracle (1.6 img)": (-10, -15),
        "VisStateMem v3 (3.9 img)": (10, 7),
        "RawPixel (4.1 img)": (10, -13),
        "FullContext (20 img)": (-82, 8),
        "CaptionRAG": (7, -11),
        "Mem0-Pixels (LLM)": (8, 4),
        "Mem0-Text (LLM)": (7, 4),
    }
    for lbl, sn, arm, col, mk in pts:
        key = f"{sn}::{arm}"
        if key not in run["summary"]:
            continue
        tok_k = run["summary"][key]["avg_input_tokens"] / 1000.0
        cvc = run["cf_micro"].get(sn, {}).get("cvc", 0.0) * 100.0
        sz = 165 if "VisStateMem" in lbl else 75
        ax1.scatter(tok_k, cvc, s=sz, color=col, marker=mk, zorder=4)
        dx, dy = offsets_map.get(lbl, (6, 4))
        ax1.annotate(lbl, (tok_k, cvc), xytext=(dx, dy), textcoords="offset points", fontsize=7.1)
    ax1.set_xlabel("Average Input Tokens per Query (K)")
    ax1.set_ylabel("Paired Counterfactual Consistency CVC (%)")
    ax1.set_title(f"(a) Counterfactual Consistency vs. Token Efficiency ({model})")
    ax1.set_ylim(20, 95)
    ax1.grid(True, linestyle=":", alpha=0.5)

    abl = [
        ("Full\nVisStateMem", f"visstatemem_{model}"),
        ("w/o\nVisual Units", f"visstatemem_u0b1e1_{model}"),
        ("w/o\nBi-Temporal", f"visstatemem_u1b0e1_{model}"),
        ("w/o\nContrastive EVI", f"visstatemem_u1b1e0_{model}"),
    ]
    pres = [(l, sn) for l, sn in abl if f"{sn}::full" in run["summary"]]
    xa = np.arange(len(pres))
    wa = 0.26
    a_acc = [run["summary"][f"{sn}::full"]["mcq_acc"] * 100.0 for _, sn in pres]
    a_cvc = [run["cf_micro"].get(sn, {}).get("cvc", 0.0) * 100.0 for _, sn in pres]
    a_mpf = [run["cf_micro"].get(sn, {}).get("mpfr", 0.0) * 100.0 for _, sn in pres]
    b1 = ax2.bar(xa - wa, a_acc, wa, label="MCQ Acc", color="#3182bd")
    b2 = ax2.bar(xa, a_cvc, wa, label="Paired CVC", color="#fd8d3c")
    b3 = ax2.bar(xa + wa, a_mpf, wa, label="EVI-CF MPFR", color="#31a354")
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2.0, h + 1.0, f"{h:.0f}", ha="center", va="bottom", fontsize=6.5)
    ax2.set_xticks(xa)
    ax2.set_xticklabels([p[0] for p in pres])
    ax2.set_ylim(40, 105)
    ax2.set_ylabel("Score (%)")
    ax2.set_title("(b) Controlled Module Ablation (Frozen Test)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7)

    fig.tight_layout()
    p_pdf = out_dir / "fig3_pareto_and_ablation.pdf"
    fig.savefig(p_pdf, bbox_inches="tight")
    fig.savefig(out_dir / "fig3_pareto_and_ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p_pdf


def plot_fig4_rrg_and_cognitive(open_run: Dict[str, Any], model: str, out_dir: Path) -> Path:
    order = [
        ("FullContext\n(20 img)", f"full_context_{model}", "full"),
        ("RawPixel\n(4.1 img)", f"rawpixel_delivery_{model}", "full"),
        ("VisStateMem v3\n(3.9 img)", f"visstatemem_{model}", "full"),
        ("Oracle\n(1.6 img)", f"oracle_{model}", "oracle"),
    ]
    recs = open_run["records"]
    x = np.arange(len(order))
    w = 0.25
    fig, ax = plt.subplots(figsize=(6.8, 3.4))

    mcq_v, j1_v, j2_v = [], [], []
    for _, sn, arm in order:
        sub = [r for r in recs if r["system_name"] == sn and r["arm"] == arm and r["open_judge_primary"] is not None]
        n = max(1, len(sub))
        mcq_v.append(sum(1 for r in sub if r["mcq_correct"]) / n * 100.0)
        j1_v.append(sum(1 for r in sub if r["open_judge_primary"]) / n * 100.0)
        j2_v.append(sum(1 for r in sub if r["open_judge_secondary"]) / n * 100.0)

    b1 = ax.bar(x - w, mcq_v, w, label="Recognition (MCQ)", color="#2171b5")
    b2 = ax.bar(x, j2_v, w, label="Free Recall (DeepSeek Judge)", color="#41ab5d")
    b3 = ax.bar(x + w, j1_v, w, label="Free Recall (Strict Nugget Judge)", color="#e6550d")
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2.0, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels([o[0] for o in order])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 108)
    ax.set_title(f"WMS/CVLT Recognition-Recall Gap (RRG) on CausalVisMem ({model}, n=355)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False)
    fig.tight_layout()
    p_pdf = out_dir / "fig4_recognition_recall_gap.pdf"
    fig.savefig(p_pdf, bbox_inches="tight")
    fig.savefig(out_dir / "fig4_recognition_recall_gap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p_pdf


def plot_fig5_failure_attribution(run: Dict[str, Any], model: str, out_dir: Path) -> Path:
    stages = [
        ("retrieval_miss", "Retrieval Miss", "#d62728"),
        ("delivery_drop", "Delivery Drop", "#ff7f0e"),
        ("stale_update_error", "Stale Update (DVU)", "#9467bd"),
        ("visual_encoding_loss", "Visual Encoding Loss", "#1f77b4"),
        ("experiential_reasoning_error", "Experiential (EVI-CF)", "#e377c2"),
        ("misinformation_sycophancy", "Loftus Sycophancy", "#8c564b"),
        ("abstention_error", "Confabulation (Abs)", "#17becf"),
    ]
    order = [
        ("Mem0-Text (LLM)", f"fair_mem0_text_{model}::full"),
        ("CaptionRAG", f"caption_rag_{model}::full"),
        ("Dense No-Hint VSM", f"dense_visstatemem_nohint_{model}::full"),
        ("Mem0-Pixels (LLM)", f"fair_mem0_pixels_{model}::full"),
        ("FullContext", f"full_context_{model}::full"),
        ("RawPixel", f"rawpixel_delivery_{model}::full"),
        ("VisStateMem v3", f"visstatemem_{model}::full"),
    ]
    pres = [(l, k) for l, k in order if k in run["summary"]]
    y = np.arange(len(pres))
    fig, ax = plt.subplots(figsize=(7.6, 3.7))
    left = np.zeros(len(pres))
    for st_k, st_l, col in stages:
        vals = []
        for _, k in pres:
            fd = run["summary"][k]["failure_distribution"]
            tot_err = sum(c for fk, c in fd.items() if fk != "correct")
            vals.append(100.0 * fd.get(st_k, 0) / max(1, tot_err))
        arr = np.array(vals)
        ax.barh(y, arr, left=left, label=st_l, color=col, height=0.58)
        left += arr
    ax.set_yticks(y)
    ax.set_yticklabels([p[0] for p in pres])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of Incorrect Predictions (%)")
    ax.set_title(f"Seven-Stage Lifecycle Failure Attribution ({model}, Frozen Test)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=4, frameon=False, fontsize=7.5)
    fig.tight_layout()
    p_pdf = out_dir / "fig5_failure_attribution.pdf"
    fig.savefig(p_pdf, bbox_inches="tight")
    fig.savefig(out_dir / "fig5_failure_attribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p_pdf


def plot_fig6_horizon_retention(run: Dict[str, Any], model: str, out_dir: Path) -> Path:
    """Long-Horizon Retention Curve across Early (S1-6), Mid (S7-13), Late (S14-20) sessions."""
    horizons = ["early", "mid", "late"]
    h_labels = ["Early\n(Sessions 1–6)", "Mid\n(Sessions 7–13)", "Late\n(Sessions 14–20)"]
    series = [
        ("VisStateMem v3", f"visstatemem_{model}::full", "#e6550d", "o", "-"),
        ("RawPixelDelivery", f"rawpixel_delivery_{model}::full", "#31a354", "^", "-"),
        ("FullContext (20 img)", f"full_context_{model}::full", "#2171b5", "s", "-"),
        ("Mem0-Pixels (LLM)", f"fair_mem0_pixels_{model}::full", "#756bb1", "D", "--"),
        ("CaptionRAG", f"caption_rag_{model}::full", "#6baed6", "v", "--"),
        ("Dense VSM (No-Hint)", f"dense_visstatemem_nohint_{model}::full", "#d62728", "x", ":"),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    x = np.arange(len(horizons))
    for lbl, key, col, mk, ls in series:
        if key not in run["summary"]:
            continue
        bh = run["summary"][key].get("by_horizon", {})
        ys = [bh.get(h, 0.0) * 100.0 for h in horizons]
        ax.plot(x, ys, marker=mk, linestyle=ls, color=col, linewidth=1.8, markersize=6, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(h_labels)
    ax.set_ylabel("MCQ Accuracy (%)")
    ax.set_ylim(45, 100)
    ax.set_title(f"Long-Horizon Memory Retention Across 20-Session Lifecycles ({model})")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, fontsize=7.5)
    fig.tight_layout()
    p_pdf = out_dir / "fig6_horizon_retention.pdf"
    fig.savefig(p_pdf, bbox_inches="tight")
    fig.savefig(out_dir / "fig6_horizon_retention.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p_pdf


def render_latex_tables(
    runs: Dict[str, Dict[str, Any]],
    open_runs: Dict[str, Dict[str, Any]],
    ev_map: Dict[str, set[int]],
    out_dir: Path,
) -> None:
    f1 = lambda v: f"{v*100:.1f}" if isinstance(v, (int, float)) else "--"

    # Table 1: Cross-Model Main Results Table (100% Fair Rows Only!)
    rows: List[str] = []
    for m in ordered_models(runs):
        r = runs[m]
        n_full = r["summary"].get(f"full_context_{m}::full", {}).get("n", 355)
        rows.append(f"\\multicolumn{{11}}{{l}}{{\\textit{{\\textbf{{Backbone: {m}}} ($n={n_full}$)}}}} \\\\")
        arch_rows = [
            ("Memory-Blind", f"full_context_{m}", "memory_blind"),
            ("Text-Blind", f"full_context_{m}", "text_blind"),
            ("Caption-Only", f"full_context_{m}", "caption_only"),
            ("Mem0-Text (LLM)", f"fair_mem0_text_{m}", "full"),
            ("CaptionRAG", f"caption_rag_{m}", "full"),
            ("Mem0-Pixels (LLM)", f"fair_mem0_pixels_{m}", "full"),
            ("FullContext (20 img)", f"full_context_{m}", "full"),
            ("RawPixelDelivery", f"rawpixel_delivery_{m}", "full"),
            ("\\textbf{VisStateMem v3 (Ours)}", f"visstatemem_{m}", "full"),
            ("Oracle Retrieval (Gold Sess.)", f"oracle_{m}", "oracle"),
        ]
        for lbl, sn, arm in arch_rows:
            key = f"{sn}::{arm}"
            if key not in r["summary"]:
                continue
            e = r["summary"][key]
            bt = e["by_task"]
            cf = r["cf_micro"].get(sn) if arm in ("full", "oracle") else None
            cvc_s = f"{cf['cvc']*100:.1f}" if cf else "--"
            mpf_s = f"{cf['mpfr']*100:.1f}" if cf else "--"
            ece_s = f"{e['metamemory_ece']:.3f}" if isinstance(e.get("metamemory_ece"), (int, float)) else "--"
            tok_s = f"{e['avg_input_tokens']/1000.0:.1f}K"
            rows.append(
                f"  {lbl} & {f1(bt.get('VER'))} & {f1(bt.get('ESB'))} & {f1(bt.get('DVU'))} & "
                f"{f1(bt.get('EVI-CF'))} & {f1(bt.get('CMC-ABS'))} & \\textbf{{{e['mcq_acc']*100:.1f}}} & "
                f"{cvc_s} & {mpf_s} & {ece_s} & {tok_s} \\\\"
            )
        rows.append(r"\midrule")

    tab1 = "\n".join([
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\caption{Main benchmark results on \textsc{CausalVisMem} Frozen Test ($n{=}355$ verified QA across 9 scenarios, $n{=}89$ paired counterfactuals: 37 \textsc{EVI-CF} feedback flips + 52 image swaps). All \textsc{Mem0 (LLM)} rows perform real write-time LLM consolidation over resolved session turns.}",
        r"\label{tab:main_results}",
        r"\begin{tabular}{lcccccccccc}",
        r"\toprule",
        r"\textbf{Architecture / Arm} & \textbf{VER} & \textbf{ESB} & \textbf{DVU} & \textbf{EVI-CF} & \textbf{CMC-ABS} & \textbf{Overall} & \textbf{CVC} & \textbf{MPFR} & \textbf{ECE$\downarrow$} & \textbf{Tok} \\",
        r"\midrule",
        *(rows[:-1] if rows else []),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]) + "\n"
    (out_dir / "table1_main_results.tex").write_text(tab1, encoding="utf-8")

    # Table 2: Controlled 3-Module Ablation across BOTH gpt-4.1-mini AND gpt-5.4-mini!
    abl_rows: List[str] = []
    for m in ("gpt-4.1-mini", "gpt-5.4-mini"):
        if m not in runs:
            continue
        r = runs[m]
        if f"visstatemem_u0b1e1_{m}::full" not in r["summary"]:
            continue
        abl_rows.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{\\textbf{{Backbone: {m}}}}}}} \\\\")
        for lbl, sn in [
            (r"\textbf{VisStateMem v3 (Full)}", f"visstatemem_{m}"),
            (r"\quad w/o Native Visual Units", f"visstatemem_u0b1e1_{m}"),
            (r"\quad w/o Bi-Temporal Tracking", f"visstatemem_u1b0e1_{m}"),
            (r"\quad w/o Contrastive EVI Delivery", f"visstatemem_u1b1e0_{m}"),
        ]:
            key = f"{sn}::full"
            if key not in r["summary"]:
                continue
            e = r["summary"][key]
            cf = r["cf_micro"].get(sn, {})
            bt = e["by_task"]
            abl_rows.append(
                f"  {lbl} & {e['mcq_acc']*100:.1f} & {bt['DVU']*100:.1f} & {bt['ESB']*100:.1f} & "
                f"{bt['EVI-CF']*100:.1f} & {cf.get('cvc',0)*100:.1f} & {cf.get('swap_cvc',0)*100:.1f} & "
                f"{cf.get('mpfr',0)*100:.1f} & {e['avg_input_tokens']/1000.0:.2f}K \\\\"
            )
        abl_rows.append(r"\midrule")
    if abl_rows:
        tab2 = "\n".join([
            r"\begin{table}[t]",
            r"\centering\small",
            r"\caption{Controlled 3-module ablation of \textsc{VisStateMem v3} across two backbones on Frozen Test ($n{=}355$, $n{=}89$ CFs).}",
            r"\label{tab:ablation}",
            r"\begin{tabular}{lcccccccc}",
            r"\toprule",
            r"\textbf{Variant} & \textbf{Acc} & \textbf{DVU} & \textbf{ESB} & \textbf{EVI} & \textbf{CVC} & \textbf{Swap} & \textbf{MPFR} & \textbf{Tok} \\",
            r"\midrule",
            *abl_rows[:-1],
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]) + "\n"
        (out_dir / "table2_ablation.tex").write_text(tab2, encoding="utf-8")

    # Table 3: Open-Ended Free Recall RRG + Cross-Family Dual-Judge
    rrg_rows: List[str] = []
    for m, orun in open_runs.items():
        recs = orun["records"]
        rrg_rows.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{\\textbf{{Backbone: {m}}}}}}} \\\\")
        for lbl, sn, arm in [
            ("FullContext (20 img)", f"full_context_{m}", "full"),
            ("RawPixelDelivery", f"rawpixel_delivery_{m}", "full"),
            (r"\textbf{VisStateMem v3 (Ours)}", f"visstatemem_{m}", "full"),
            ("Oracle Retrieval (Gold Sess.)", f"oracle_{m}", "oracle"),
        ]:
            sub = [r for r in recs if r["system_name"] == sn and r["arm"] == arm and r["open_judge_primary"] is not None]
            if not sub:
                continue
            n = len(sub)
            mcq = sum(1 for r in sub if r["mcq_correct"]) / n * 100.0
            j1 = sum(1 for r in sub if r["open_judge_primary"]) / n * 100.0
            j2 = sum(1 for r in sub if r["open_judge_secondary"]) / n * 100.0
            evi_sub = [r for r in sub if r["task_type"] == "EVI-CF"]
            evi_j2 = sum(1 for r in evi_sub if r["open_judge_secondary"]) / max(1, len(evi_sub)) * 100.0
            rrg_rows.append(
                f"  {lbl} & {mcq:.1f} & {j1:.1f} & {j2:.1f} & {mcq-j1:+.1f} & {mcq-j2:+.1f} & {evi_j2:.1f} \\\\"
            )
        rrg_rows.append(r"\midrule")
    if rrg_rows:
        tab3 = "\n".join([
            r"\begin{table}[t]",
            r"\centering\small",
            r"\caption{WMS/CVLT Recognition--Recall Gap (\textsc{RRG}) with cross-family dual judges (J1: strict nugget \texttt{gpt-4.1-mini}; J2: semantic \texttt{deepseek-chat}, $n{=}355$).}",
            r"\label{tab:open_rrg}",
            r"\begin{tabular}{lcccccc}",
            r"\toprule",
            r"\textbf{Architecture} & \textbf{MCQ} & \textbf{Open J1} & \textbf{Open J2} & \textbf{RRG$_1$} & \textbf{RRG$_2$} & \textbf{EVI J2} \\",
            r"\midrule",
            *rrg_rows[:-1],
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]) + "\n"
        (out_dir / "table3_open_rrg.tex").write_text(tab3, encoding="utf-8")

    # Table 4: Dense Neural Retrieval & No-Session-Hint IR Stress Test!
    dense_rows: List[str] = []
    for m in ordered_models(runs):
        r = runs[m]
        if f"dense_rawpixel_{m}::full" not in r["summary"] and f"dense_visstatemem_nohint_{m}::full" not in r["summary"]:
            continue
        recalls = compute_retrieval_recall(r["records"], ev_map)
        dense_rows.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{\\textbf{{Backbone: {m}}}}}}} \\\\")
        for lbl, sn in [
            ("BM25 Hybrid + RawPixel (Standard)", f"rawpixel_delivery_{m}"),
            ("BM25 Hybrid + VisStateMem v3 (Standard)", f"visstatemem_{m}"),
            ("Dense Embed + RawPixel (Standard)", f"dense_rawpixel_{m}"),
            ("Dense Embed + VisStateMem v3 (Standard)", f"dense_visstatemem_{m}"),
            ("Dense Embed + RawPixel (No-Session-Hint)", f"dense_rawpixel_nohint_{m}"),
            (r"\textbf{Dense Embed + VisStateMem v3 (No-Session-Hint)}", f"dense_visstatemem_nohint_{m}"),
        ]:
            key = f"{sn}::full"
            if key not in r["summary"]:
                continue
            e = r["summary"][key]
            cf = r["cf_micro"].get(sn, {})
            rk = recalls.get(sn)
            rk_s = f"{rk*100:.1f}" if rk is not None else "--"
            dense_rows.append(
                f"  {lbl} & {rk_s} & {e['mcq_acc']*100:.1f} & {f1(e['by_task'].get('VER'))} & "
                f"{f1(e['by_task'].get('DVU'))} & {cf.get('cvc',0)*100:.1f} & {cf.get('swap_cvc',0)*100:.1f} & {cf.get('mpfr',0)*100:.1f} \\\\"
            )
        dense_rows.append(r"\midrule")
    if dense_rows:
        tab4 = "\n".join([
            r"\begin{table*}[t]",
            r"\centering\small",
            r"\caption{Dense neural retrieval (\texttt{text-embedding-3-small}) and No-Session-Hint IR stress test ($n{=}355$, $n{=}89$ CFs). Blinding the retriever and router to explicit \texttt{Session k} cues exposes the uncaptioned visual-state retrieval bottleneck: text-only dense retrieval loses 41.9--50.1pp Recall@$k$ because ground-truth visual states are never verbalized in transcripts.}",
            r"\label{tab:dense_nohint}",
            r"\begin{tabular}{lccccccc}",
            r"\toprule",
            r"\textbf{Retriever + Memory Architecture} & \textbf{R@$k$} & \textbf{Overall} & \textbf{VER} & \textbf{DVU} & \textbf{CVC} & \textbf{Swap} & \textbf{MPFR} \\",
            r"\midrule",
            *dense_rows[:-1],
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
        ]) + "\n"
        (out_dir / "table4_dense_nohint.tex").write_text(tab4, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile multi-model SIGIR paper figures, LaTeX tables, and master JSON.")
    parser.add_argument("--results-root", default=str(ROOT / "results"))
    parser.add_argument("--out-dir", default=str(ROOT / "results" / "paper_assets"))
    args = parser.parse_args()

    res_root = Path(args.results_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ev_map = load_evidence_sessions(ROOT / "data" / "release")

    # Ordered merge list per model (earlier -> base, later -> supplementary symmetry/external overrides)
    model_run_lists: Dict[str, List[Path]] = {
        "gpt-4.1-mini": [
            res_root / "frozen_test_gpt41mini_full10",
            res_root / "frozen_test_gpt41mini_external6",
        ],
        "gpt-5.4-mini": [
            res_root / "frozen_test_gpt54mini_full6",
            res_root / "frozen_test_gpt54mini_symmetry",
            res_root / "frozen_test_gpt54mini_fair_mem0",
        ],
        "gpt-5.4": [
            res_root / "frozen_test_gpt54_frontier5",
            res_root / "frozen_test_gpt54_fair_mem0",
        ],
        "gemini-3.1-flash-lite": [
            res_root / "frozen_test_gemini31lite_8sc_cached",
            res_root / "frozen_test_gemini31lite_full9",
        ],
        "gemini-3.5-flash-lite": [
            res_root / "frozen_test_gemini35lite_full9",
        ],
        "Qwen3-VL-8B-Instruct": [
            res_root / "frozen_test_Qwen3-VL-8B-Instruct_full7",
            res_root / "frozen_test_Qwen3-VL-8B-Instruct_external",
        ],
        "InternVL3-8B": [
            res_root / "frozen_test_InternVL3-8B_full7",
            res_root / "frozen_test_InternVL3-8B_external",
        ],
    }

    runs: Dict[str, Dict[str, Any]] = {}
    for m, dirs in model_run_lists.items():
        merged: Optional[Dict[str, Any]] = None
        for d in dirs:
            if (d / "summary.json").exists():
                merged = merge_runs(merged, load_run(d))
        if merged is not None:
            runs[m] = merged

    open_runs: Dict[str, Dict[str, Any]] = {}
    for m, dn in [
        ("gpt-4.1-mini", "frozen_test_gpt41mini_open_rrg"),
        ("gpt-5.4", "frozen_test_gpt54_open_rrg"),
    ]:
        p = res_root / dn
        if (p / "summary.json").exists():
            open_runs[m] = load_run(p)

    if not runs:
        raise FileNotFoundError("No Frozen Test run directories found under results/")

    master: Dict[str, Any] = {"models": {}, "open_rrg": {}}
    for m, r in runs.items():
        master["models"][m] = {
            "run_ids": r["run_ids"],
            "summary": r["summary"],
            "cf_micro": r["cf_micro"],
            "retrieval_recall": compute_retrieval_recall(r["records"], ev_map),
            "mcnemar": compute_mcnemar_table(r["records"], m),
        }
    for m, orun in open_runs.items():
        master["open_rrg"][m] = orun["summary"]

    (out_dir / "master_metrics.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    plot_fig1_multimodel_disentanglement(runs, out_dir)
    primary_m = "gpt-4.1-mini" if "gpt-4.1-mini" in runs else next(iter(runs.keys()))
    plot_fig2_correlational_vs_counterfactual(runs[primary_m], primary_m, out_dir)
    plot_fig3_pareto_and_ablation(runs[primary_m], primary_m, out_dir)
    if "gpt-4.1-mini" in open_runs:
        plot_fig4_rrg_and_cognitive(open_runs["gpt-4.1-mini"], "gpt-4.1-mini", out_dir)
    plot_fig5_failure_attribution(runs[primary_m], primary_m, out_dir)
    plot_fig6_horizon_retention(runs[primary_m], primary_m, out_dir)
    render_latex_tables(runs, open_runs, ev_map, out_dir)
    print(f"Compiled v2.1 paper assets for {list(runs.keys())} into {out_dir}")


if __name__ == "__main__":
    main()
