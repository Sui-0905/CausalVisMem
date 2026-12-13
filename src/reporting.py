"""Publication-grade vector figure & LaTeX table generator for CausalVisMem (v2.0).

Generates vector PDF + 300-DPI PNG figures and clean `booktabs` LaTeX tables
from `summary.json` produced by `src/eval_harness.py`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    }
)

PALETTE = {
    "full": "#1f4e79",
    "caption_only": "#5b9bd5",
    "text_blind": "#a5a5a5",
    "memory_blind": "#d9d9d9",
    "counterfactual_swap": "#ed7d31",
    "oracle": "#2e7d32",
    "retrieval_miss": "#d62728",
    "delivery_drop": "#ff7f0e",
    "stale_update_error": "#9467bd",
    "visual_encoding_loss": "#1f77b4",
    "experiential_reasoning_error": "#e377c2",
    "misinformation_sycophancy": "#8c564b",
    "abstention_error": "#17becf",
}


def _short_label(sys_name: str) -> str:
    return (
        sys_name.replace("full_context_", "FullCtx-")
        .replace("caption_rag_", "CapRAG-")
        .replace("rawpixel_delivery_", "RawPix-")
        .replace("mem0_style_text_", "Mem0Txt-")
        .replace("mem0_style_pixels_", "Mem0Pix-")
        .replace("visstatemem_", "VisStateMem-")
        .replace("oracle_", "Oracle-")
    )


def plot_disentanglement(summary: Dict[str, Any], cf_metrics: Dict[str, Any], out_dir: Path) -> Path:
    """Figure 1: 5-Arm Causal Visual Disentanglement (Full vs Caption vs Text-Blind vs Memory-Blind + Paired CVC)."""
    sys_names = sorted({v["system_name"] for v in summary.values() if v["arm"] == "full"})
    if not sys_names:
        sys_names = sorted({v["system_name"] for v in summary.values()})

    labels = [_short_label(s) for s in sys_names]
    full_vals = [summary.get(f"{s}::full", {}).get("mcq_acc", 0.0) * 100.0 for s in sys_names]
    cap_vals = [summary.get(f"{s}::caption_only", {}).get("mcq_acc", 0.0) * 100.0 for s in sys_names]
    blind_vals = [summary.get(f"{s}::text_blind", {}).get("mcq_acc", 0.0) * 100.0 for s in sys_names]
    prior_vals = [summary.get(f"{s}::memory_blind", {}).get("mcq_acc", 0.0) * 100.0 for s in sys_names]

    cf_vals = []
    for s in sys_names:
        cflist = cf_metrics.get(s, [])
        if cflist:
            tot_n = sum(c.get("n_pairs", 0) for c in cflist)
            tot_hits = sum(round(c["paired_consistency"] * c.get("n_pairs", 0)) for c in cflist)
            avg_pc = (tot_hits / max(1, tot_n)) * 100.0
        else:
            avg_pc = summary.get(f"{s}::counterfactual_swap", {}).get("mcq_acc", 0.0) * 100.0
        cf_vals.append(avg_pc)

    x = np.arange(len(sys_names))
    w = 0.16
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    b1 = ax.bar(x - 2.0 * w, full_vals, w, label="Full (Raw Pixels)", color=PALETTE["full"])
    b2 = ax.bar(x - 1.0 * w, cap_vals, w, label="Caption-Only", color=PALETTE["caption_only"])
    b3 = ax.bar(x + 0.0 * w, blind_vals, w, label="Text-Blind", color=PALETTE["text_blind"])
    b4 = ax.bar(x + 1.0 * w, prior_vals, w, label="Memory-Blind (Prior)", color=PALETTE["memory_blind"], edgecolor="#666666", linewidth=0.5)
    b5 = ax.bar(x + 2.0 * w, cf_vals, w, label="Paired CF Consistency (CVC)", color=PALETTE["counterfactual_swap"])

    ax.axhline(25.0, linestyle="--", color="#555555", linewidth=0.9, label="Random Chance (25%)")
    ax.set_ylabel("Accuracy / Consistency (%)")
    ax.set_title("Five-Arm Causal Visual Memory Disentanglement & Counterfactual Consistency")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0, 108)
    ax.legend(ncol=3, loc="upper right", frameon=False, fontsize=7.5)
    for bars in (b1, b2, b3, b4, b5):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.2, f"{h:.0f}", ha="center", va="bottom", fontsize=6)

    fig.tight_layout()
    out_pdf = out_dir / "fig_disentanglement.pdf"
    fig.savefig(out_pdf)
    fig.savefig(out_dir / "fig_disentanglement.png", dpi=300)
    plt.close(fig)
    return out_pdf


def plot_forgetting_curve(summary: Dict[str, Any], out_dir: Path) -> Path:
    """Figure 2: Horizon Forgetting Curve across Early (S1-6), Mid (S7-13), Late (S14-20)."""
    horizons = ["early", "mid", "late"]
    h_labels = ["Early (S1–6)", "Mid (S7–13)", "Late (S14–20)"]
    fig, ax = plt.subplots(figsize=(5.6, 3.1))

    entries = [v for v in summary.values() if v["arm"] in ("full", "oracle")]
    for ent in sorted(entries, key=lambda e: e["system_name"]):
        ys = [(ent["by_horizon"].get(h) or 0.0) * 100.0 for h in horizons]
        style = "--" if ent["arm"] == "oracle" else "-"
        marker = "s" if ent["arm"] == "oracle" else "o"
        ax.plot(h_labels, ys, linestyle=style, marker=marker, linewidth=1.8, label=_short_label(ent["system_name"]))

    ax.set_ylabel("MCQ Accuracy (%)")
    ax.set_title("Long-Horizon Visual Memory Retention & Serial Position Effect")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="lower left", frameon=False, ncol=2)
    fig.tight_layout()
    out_pdf = out_dir / "fig_forgetting_curve.pdf"
    fig.savefig(out_pdf)
    fig.savefig(out_dir / "fig_forgetting_curve.png", dpi=300)
    plt.close(fig)
    return out_pdf


def plot_failure_attribution(summary: Dict[str, Any], out_dir: Path) -> Path:
    """Figure 3: Fine-Grained Failure Attribution Stacked Bar Chart (errors only, normalized to 100%)."""
    stages = [
        ("retrieval_miss", "Retrieval Miss"),
        ("delivery_drop", "Delivery Drop"),
        ("stale_update_error", "Stale Update (DVU)"),
        ("visual_encoding_loss", "Visual Encoding Loss"),
        ("experiential_reasoning_error", "Experiential (EVI-CF)"),
        ("misinformation_sycophancy", "Loftus Sycophancy"),
        ("abstention_error", "Confabulation (Abs)"),
    ]
    entries = [v for v in summary.values() if v["arm"] == "full"]
    labels = [_short_label(e["system_name"]) for e in entries]
    y_pos = np.arange(len(entries))

    fig, ax = plt.subplots(figsize=(6.8, max(2.8, 0.55 * len(entries) + 1.3)))
    left = np.zeros(len(entries))
    for st_key, st_label in stages:
        vals = []
        for e in entries:
            fd = e.get("failure_distribution", {})
            tot_err = sum(cnt for k, cnt in fd.items() if k != "correct")
            vals.append(100.0 * fd.get(st_key, 0) / float(max(1, tot_err)))
        arr = np.array(vals)
        ax.barh(y_pos, arr, left=left, label=st_label, color=PALETTE[st_key], height=0.55)
        left += arr

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Share of Incorrect Predictions (%)")
    ax.set_title("Lifecycle Failure Attribution Across Multimodal Memory Architectures")
    ax.set_xlim(0, 100)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False)
    fig.tight_layout()
    out_pdf = out_dir / "fig_failure_attribution.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_dir / "fig_failure_attribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_pdf


def plot_cost_pareto(summary: Dict[str, Any], out_dir: Path) -> Path:
    """Figure 4: Accuracy vs Average Input Tokens Pareto Frontier."""
    entries = [v for v in summary.values() if v["arm"] in ("full", "oracle")]
    fig, ax = plt.subplots(figsize=(5.4, 3.1))
    for e in entries:
        x = max(1.0, float(e.get("avg_input_tokens", 0.0))) / 1000.0
        y = float(e.get("mcq_acc", 0.0)) * 100.0
        color = PALETTE["oracle"] if e["arm"] == "oracle" else (
            "#d95f02" if "visstatemem" in e["system_name"] else PALETTE["full"]
        )
        ax.scatter(x, y, s=68, color=color, zorder=3)
        ax.annotate(_short_label(e["system_name"]), (x, y), xytext=(5, 4), textcoords="offset points", fontsize=7.5)
    ax.set_xlabel("Average Input Tokens per Query (K)")
    ax.set_ylabel("Overall MCQ Accuracy (%)")
    ax.set_title("Accuracy vs. Context Token Efficiency Pareto Frontier")
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    out_pdf = out_dir / "fig_cost_pareto.pdf"
    fig.savefig(out_pdf)
    fig.savefig(out_dir / "fig_cost_pareto.png", dpi=300)
    plt.close(fig)
    return out_pdf


def render_main_results_latex(summary: Dict[str, Any], cf_metrics: Dict[str, Any]) -> str:
    """Generate `booktabs` LaTeX Table 1 covering 5 tasks, Overall, CVC, ECE, and Avg Tokens."""
    rows: List[str] = []
    entries = [v for v in summary.values() if v["arm"] in ("full", "text_blind", "caption_only", "memory_blind", "oracle")]
    entries.sort(
        key=lambda e: (
            e["arm"] != "memory_blind",
            e["arm"] != "text_blind",
            e["arm"] != "caption_only",
            e["arm"] == "oracle",
            e["system_name"],
        )
    )

    for e in entries:
        sname = _short_label(e["system_name"]).replace("_", r"\_")
        arm_tag = e["arm"].replace("_", "-")
        bt = e["by_task"]

        def fmt(val: Any) -> str:
            return f"{val*100:.1f}" if isinstance(val, (int, float)) else "--"

        cflist = cf_metrics.get(e["system_name"], [])
        if cflist and e["arm"] == "full":
            tot_n = sum(c.get("n_pairs", 0) for c in cflist)
            tot_hits = sum(round(c["paired_consistency"] * c.get("n_pairs", 0)) for c in cflist)
            cf_str = f"{tot_hits * 100.0 / max(1, tot_n):.1f}"
        else:
            cf_str = "--"
        ece_str = f"{e['metamemory_ece']:.3f}" if isinstance(e.get("metamemory_ece"), (int, float)) else "--"
        tok_k = f"{e['avg_input_tokens']/1000.0:.1f}K"
        rows.append(
            f"{sname} ({arm_tag}) & {fmt(bt.get('VER'))} & {fmt(bt.get('ESB'))} & "
            f"{fmt(bt.get('DVU'))} & {fmt(bt.get('EVI-CF'))} & {fmt(bt.get('CMC-ABS'))} & "
            f"\\textbf{{{e['mcq_acc']*100:.1f}}} & {cf_str} & {ece_str} & {tok_k} \\\\"
        )

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Main benchmark results on \textsc{CausalVisMem} (MCQ Accuracy \%, Paired Counterfactual Consistency CVC \%, Metamemory ECE $\downarrow$, and Avg Input Tokens/Query).}",
        r"\label{tab:main_results}",
        r"\begin{tabular}{lccccccccc}",
        r"\toprule",
        r"\textbf{System (Arm)} & \textbf{VER} & \textbf{ESB} & \textbf{DVU} & \textbf{EVI-CF} & \textbf{CMC-ABS} & \textbf{Overall} & \textbf{CVC} & \textbf{ECE} & \textbf{Avg Tok} \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def generate_all_reports(summary_path: Path, out_dir: Path) -> Dict[str, str]:
    raw = json.loads(summary_path.read_text(encoding="utf-8"))
    summary = raw["summary"]
    cf_metrics = raw.get("counterfactual_metrics", {})
    out_dir.mkdir(parents=True, exist_ok=True)

    f1 = plot_disentanglement(summary, cf_metrics, out_dir)
    f2 = plot_forgetting_curve(summary, out_dir)
    f3 = plot_failure_attribution(summary, out_dir)
    f4 = plot_cost_pareto(summary, out_dir)
    t1 = out_dir / "table_main_results.tex"
    t1.write_text(render_main_results_latex(summary, cf_metrics), encoding="utf-8")

    return {
        "fig_disentanglement": str(f1),
        "fig_forgetting_curve": str(f2),
        "fig_failure_attribution": str(f3),
        "fig_cost_pareto": str(f4),
        "table_main_results": str(t1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate vector figures and LaTeX tables from summary.json.")
    parser.add_argument("--summary", required=True, help="Path to results/<run_id>/summary.json")
    parser.add_argument("--out-dir", default=None, help="Output directory for figures and tables")
    args = parser.parse_args()
    sp = Path(args.summary)
    od = Path(args.out_dir) if args.out_dir else sp.parent / "paper_assets"
    arts = generate_all_reports(sp, od)
    print("Generated paper assets:")
    for k, v in arts.items():
        print(f"  {k:22s}: {v}")


if __name__ == "__main__":
    main()
