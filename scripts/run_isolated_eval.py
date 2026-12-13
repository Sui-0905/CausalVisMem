"""Thin cache-isolated launcher over the preregistration-locked `src/eval_harness.py`.

Allows parallel evaluation across independent providers (e.g., free Google AI Studio alongside
OpenAI) with zero SQLite lock contention and zero modification to locked core files!
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
from typing import Any, Dict, List
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval_harness import build_system, evaluate_system_on_scenario, summarize_eval_records  # noqa: E402
from src.llm_router import LLMRouter  # noqa: E402
from src.schemas import CounterfactualPair, EvalRecord, QAItem, RenderedSession  # noqa: E402


async def main() -> None:
    parser = argparse.ArgumentParser(description="Cache-isolated runner wrapping locked src.eval_harness.")
    parser.add_argument("--release-dir", default=str(ROOT / "data" / "release"))
    parser.add_argument("--scenarios", nargs="*", default=None)
    parser.add_argument("--out-dir", default=str(ROOT / "results"))
    parser.add_argument("--providers", default=str(ROOT / "configs" / "providers.yaml"))
    parser.add_argument("--cache-db", required=True)
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--provider", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--archs", nargs="+", required=True)
    parser.add_argument("--arms", nargs="+", default=["full"])
    parser.add_argument("--eval-open", action="store_true")
    parser.add_argument("--dual-judge", action="store_true")
    parser.add_argument("--max-budget-usd", type=float, default=1.0)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    with open(ROOT / "configs" / "prompts.yaml", "r", encoding="utf-8") as f:
        prompts = yaml.safe_load(f)

    router = LLMRouter(
        providers_cfg_path=Path(args.providers),
        cache_db_path=Path(args.cache_db),
        ledger_path=Path(args.ledger),
        max_budget_usd=args.max_budget_usd,
    )

    rel_root = Path(args.release_dir)
    sc_dirs = sorted(
        p for p in rel_root.iterdir()
        if p.is_dir() and (p / "qa_verified.json").exists()
        and (args.scenarios is None or p.name in set(args.scenarios))
    )

    all_records: List[EvalRecord] = []
    all_cf_metrics: Dict[str, List[Dict[str, Any]]] = {}
    out_dir = Path(args.out_dir) / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    for sc_dir in sc_dirs:
        sessions = [RenderedSession.model_validate(x) for x in json.loads((sc_dir / "sessions.json").read_text(encoding="utf-8"))]
        caption_map = json.loads((sc_dir / "caption_map.json").read_text(encoding="utf-8"))
        qa_items = [QAItem.model_validate(x) for x in json.loads((sc_dir / "qa_verified.json").read_text(encoding="utf-8"))]
        cf_pairs = [CounterfactualPair.model_validate(x) for x in json.loads((sc_dir / "counterfactuals.json").read_text(encoding="utf-8"))]

        oracle_map: Dict[str, bool] = {}
        ordered_archs = (["oracle"] if "oracle" in args.archs else []) + [a for a in args.archs if a != "oracle"]

        for arch in ordered_archs:
            system, uses_ret = build_system(arch, router, args.provider, args.model, ROOT)
            run_arms = ["oracle"] if arch == "oracle" else (args.arms if arch == "full_context" else ["full"])
            for arm in run_arms:
                recs, cf_m = await evaluate_system_on_scenario(
                    system,
                    sessions,
                    caption_map,
                    qa_items,
                    cf_pairs,
                    run_id=args.run_id,
                    arm=arm,
                    eval_open=args.eval_open and arm in ("full", "oracle"),
                    prompts=prompts,
                    dual_judge=args.dual_judge,
                    uses_retrieval=uses_ret,
                    oracle_map=oracle_map if oracle_map else None,
                )
                all_records.extend(recs)
                main_recs = [r for r in recs if r.arm == arm]
                acc_val = sum(1 for r in main_recs if r.mcq_correct) / float(max(1, len(main_recs)))
                cf_str = f" | CVC={cf_m['paired_consistency']:.1%} MPFR={cf_m['by_intervention']['feedback_flip_mpfr']['paired_consistency']:.1%}" if cf_m else ""
                print(
                    f"  [{sc_dir.name}] {system.name}::{arm} -> Acc={acc_val:.1%} (n={len(main_recs)}){cf_str} | cum_cost=${router.total_cost_usd:.4f}",
                    flush=True,
                )
                if arch == "oracle":
                    for r in recs:
                        if r.arm == "oracle":
                            oracle_map[r.question_id] = r.mcq_correct
                if cf_m is not None:
                    all_cf_metrics.setdefault(system.name, []).append(cf_m)

        # Incremental checkpoint after every scenario so zero work is ever lost!
        summary = summarize_eval_records(all_records)
        (out_dir / "records.jsonl").write_text("\n".join(r.model_dump_json() for r in all_records) + "\n", encoding="utf-8")
        (out_dir / "summary.json").write_text(
            json.dumps({"summary": summary, "counterfactual_metrics": all_cf_metrics}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    print(f"Saved {len(all_records)} eval records & summary to {out_dir} (total cost=${router.total_cost_usd:.4f})")
    router.cache.close()


if __name__ == "__main__":
    asyncio.run(main())
