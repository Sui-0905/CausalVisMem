"""Full Unfiltered Two-Part Adversarial Forensic Audit using Frontier `gpt-5.4`.

Unlike lightweight manuscript checks, this feeds `gpt-5.4`:
  Part 1: ACTUAL FULL SOURCE CODE (`src/leak_gates.py`, `src/memory_agents.py`, `src/external_baselines.py`, `src/eval_harness.py`)
          to hunt ruthlessly for hidden fairness bugs, data leakage, label shortcuts, or broken metrics!
  Part 2: FULL `paper/main.tex`, ALL 4 `table1..4.tex`, FULL `robustness_stats.json` (untruncated!),
          `zero_hallucination_audit.txt` to verify EVERY claim, number,
          and SIGIR 2027 Resources Track acceptance readiness!
"""
from __future__ import annotations

import asyncio
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.llm_router import LLMRouter  # noqa: E402


async def main() -> None:
    router = LLMRouter(
        providers_cfg_path=ROOT / "configs" / "providers.yaml",
        cache_db_path=ROOT / "data" / "cache" / "red_team_cache.sqlite",
        ledger_path=ROOT / "data" / "cache" / "red_team_ledger.jsonl",
        max_budget_usd=2.0,
    )

    # Part 1: Full Code Forensic Audit
    code_files = [
        "src/leak_gates.py",
        "src/memory_agents.py",
        "src/external_baselines.py",
        "src/eval_harness.py",
    ]
    code_blob = "\n\n".join(
        f"===== FILE: {rel} =====\n{(ROOT / rel).read_text(encoding='utf-8')}" for rel in code_files
    )
    p1 = (
        "You are a HOSTILE, hyper-skeptical peer reviewer & software forensic auditor inspecting a "
        "SIGIR 2027 multimodal agent memory benchmark + agent codebase.\n"
        "The student fears the AI coding assistant may have hallucinated, introduced unfair shortcuts "
        "favoring the proposed agent (`VisStateMemAgent`), leaked ground truth into prompts/retrievers, "
        "or introduced subtle counterfactual evaluation bugs (like the `StructuredUpdateMemoryAgent` "
        "static-summary bug that was recently caught and retired in favor of `LLMConsolidatedMem0Agent`).\n\n"
        "Inspect EVERY file below line-by-line and report:\n"
        "1. CRITICAL BUGS / UNFAIRNESS / LEAKAGE (if any! Be brutally honest — quote exact file & line/function).\n"
        "2. MODERATE METHODOLOGICAL CONCERNS (e.g., prompt engineering asymmetry, regex brittleness, judge bias, retrieval quirks).\n"
        "3. WHAT IS GENUINELY SOLID & SCIENTIFICALLY RIGOROUS (only state what the code actually proves).\n"
        "4. VERDICT ON CODE RIGOR (1-10) & whether anything here invalidates the paper's core claims.\n\n"
        + code_blob
    )

    res1 = await router.complete(
        [
            {"role": "system", "content": "Be ruthlessly skeptical, exact, and factual. Never flatter or sugarcoat."},
            {"role": "user", "content": p1},
        ],
        provider="openai_official",
        model="gpt-5.4",
        temperature=0.0,
        max_tokens=3200,
        tag="full_adversarial_audit_part1_code",
    )

    # Part 2: Full Manuscript + All 4 Tables + Untruncated Robustness Stats Audit
    tex = (ROOT / "paper/main.tex").read_text(encoding="utf-8")
    tables = "\n\n".join(
        f"===== {fn} =====\n{(ROOT / 'results/paper_assets' / fn).read_text(encoding='utf-8')}"
        for fn in ("table1_main_results.tex", "table2_ablation.tex", "table3_open_rrg.tex", "table4_dense_nohint.tex")
    )
    rob = (ROOT / "results/paper_assets/robustness_stats.json").read_text(encoding="utf-8")
    zh = (ROOT / "results/zero_hallucination_audit.txt").read_text(encoding="utf-8") if (ROOT / "results/zero_hallucination_audit.txt").exists() else ""

    p2 = (
        "You are a HOSTILE SIGIR 2027 Resources Track Senior Area Chair performing a COMPLETE, UNTRUNCATED "
        "adversarial audit of the manuscript (`paper/main.tex`), all 4 LaTeX tables, the full untruncated "
        "`robustness_stats.json` and the deterministic forensic audit log.\n\n"
        "Report brutally and honestly:\n"
        "1. NUMBER CONSISTENCY CHECK: Flag ANY remaining discrepancy (even 0.1pp!) across `main.tex`, `table1..4`, and `robustness_stats.json`.\n"
        "2. SCIENTIFIC RIGOR & OVERCLAIM AUDIT: Are the claims genuinely supported by the data? Where could a hostile reviewer still attack (e.g., prompt-instruction advantage of VisStateMem, ESB 3/30 Gate-1 fails, Loftus n=12, missing open-weight VLMs / human validation)?\n"
        "3. HONEST SIGIR 2027 RESOURCES TRACK ASSESSMENT: Scores (1-5) on Novelty, Rigor, IR Relevance, Reproducibility, Clarity; realistic decision TODAY vs AFTER adding BUPT GPU (open-weight VLMs + SigLIP2) + 100-item dual-human validation.\n"
        "4. CONCRETE ACTIONABLE FIX LIST prioritized P0 / P1 / P2.\n\n"
        f"===== zero_hallucination_audit.txt =====\n{zh}\n\n"
        f"===== paper/main.tex =====\n{tex}\n\n"
        f"{tables}\n\n"
        f"===== robustness_stats.json (FULL) =====\n{rob}\n\n"
    )

    res2 = await router.complete(
        [
            {"role": "system", "content": "Be ruthlessly honest, mathematically exact, and zero-flattery."},
            {"role": "user", "content": p2},
        ],
        provider="openai_official",
        model="gpt-5.4",
        temperature=0.0,
        max_tokens=3200,
        tag="full_adversarial_audit_part2_paper",
    )

    out = ROOT / "results/full_gpt54_adversarial_audit.md"
    full_md = (
        f"# Full Two-Part Adversarial Forensic Audit (`gpt-5.4`)\n\n"
        f"- Part 1 (Full Source Code Forensic Audit) cost: `${res1['cost_usd']:.4f}`\n"
        f"- Part 2 (Full Manuscript, Tables & Untruncated Robustness Stats Audit) cost: `${res2['cost_usd']:.4f}`\n\n"
        f"---\n\n# PART 1: FULL CODE & METHODOLOGY FORENSIC AUDIT\n\n{res1['text']}\n\n"
        f"---\n\n# PART 2: FULL MANUSCRIPT, NUMBERS & SIGIR READINESS AUDIT\n\n{res2['text']}\n"
    )
    out.write_text(full_md, encoding="utf-8")
    print(f"Saved FULL two-part gpt-5.4 adversarial audit -> {out} (total cost=${res1['cost_usd']+res2['cost_usd']:.4f})")
    router.cache.close()


if __name__ == "__main__":
    asyncio.run(main())
