"""Red-Team Gate 3: Final SIGIR 2027 Resources Track Manuscript & Numbers Consistency Audit.

Cross-checks `paper/main.tex`, all 4 auto-generated LaTeX tables (`table1..4`), and
`results/paper_assets/robustness_stats.json` via frontier `gpt-5.4` acting as a strict
SIGIR Senior Area Chair to catch ANY number drift, overclaiming, missing caveat, or fatal flaw!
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
        max_budget_usd=1.5,
    )

    tex = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    tables = []
    for fn in ("table1_main_results.tex", "table2_ablation.tex", "table3_open_rrg.tex", "table4_dense_nohint.tex"):
        p = ROOT / "results" / "paper_assets" / fn
        if p.exists():
            tables.append(f"=== {fn} ===\n{p.read_text(encoding='utf-8')}")
    rob = (ROOT / "results" / "paper_assets" / "robustness_stats.json").read_text(encoding="utf-8")[:14000]

    prompt = (
        "You are a ruthless, hyper-rigorous SIGIR 2027 Resources Track Senior Area Chair performing "
        "RED-TEAM GATE 3 on a near-submission manuscript.\n\n"
        "Audit the LaTeX manuscript against the exact LaTeX tables and robustness JSON below:\n"
        "1. NUMBER CONSISTENCY: Flag ANY number in `main.tex` prose/abstract that contradicts `table1..4` or `robustness_stats.json` (even by 0.1pp!).\n"
        "2. FRAMING & OVERCLAIM CHECK: Flag any overclaiming (e.g., claiming 'causal proof' instead of operational counterfactual consistency, claiming dominance where a model ties/loses, hiding sample sizes like Loftus n=12 or gemini-3.1 n=318).\n"
        "3. SIGIR RESOURCES TRACK FIT: Score (1-5) on Novelty, Technical Rigor, Reproducibility, IR Relevance, and Writing Clarity, and predict the current review decision (Reject / Borderline / Weak Accept / Accept) BEFORE vs AFTER adding BUPT GPU open-weight VLMs + SigLIP2 + 100-item human validation.\n"
        "4. TOP 5 EXACT FIXES required before camera-ready submission.\n\n"
        f"=== paper/main.tex ===\n{tex}\n\n"
        + "\n\n".join(tables)
        + f"\n\n=== robustness_stats.json (excerpt) ===\n{rob}\n"
    )

    res = await router.complete(
        [
            {"role": "system", "content": "Be brutally honest, concise, and mathematically exact. Never flatter."},
            {"role": "user", "content": prompt},
        ],
        provider="openai_official",
        model="gpt-5.4",
        temperature=0.0,
        max_tokens=2200,
        tag="red_team_gate3_sigir2027",
    )
    out = ROOT / "results" / "red_team_gate3_report.md"
    out.write_text(res["text"], encoding="utf-8")
    print(f"Saved Red-Team Gate 3 report -> {out} (cost=${res['cost_usd']:.4f})\n")
    print(res["text"])
    router.cache.close()


if __name__ == "__main__":
    asyncio.run(main())
