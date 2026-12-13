"""Runner for External & Open-Ecosystem Baselines (Dense BGE-M3/OpenAI + SigLIP2, No-Session-Hint Stress Test, Official mem0ai).

Designed for BOTH local CPU (with `openai:text-embedding-3-small`) and BUPT '人人有算力' GPU nodes
(zero API cost with vLLM + local BGE-M3 + SigLIP2 + mem0ai).
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval_harness import evaluate_system_on_scenario, summarize_eval_records  # noqa: E402
from src.external_baselines import (  # noqa: E402
    DenseMultimodalRetriever,
    DenseRawPixelAgent,
    DenseVisStateMemAgent,
    LLMConsolidatedMem0Agent,
    RealMem0LibraryAgent,
)
from src.llm_router import LLMRouter  # noqa: E402
from src.schemas import CounterfactualPair, QAItem, RenderedSession  # noqa: E402


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run CausalVisMem external baselines (Dense BGE-M3/OpenAI+SigLIP2 & Official mem0ai).")
    parser.add_argument("--release-dir", default=str(ROOT / "data" / "release_v21"))
    parser.add_argument("--providers", default=str(ROOT / "configs" / "providers.yaml"))
    parser.add_argument("--scenarios", nargs="*", default=None)
    parser.add_argument("--provider", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["dense_rawpixel", "dense_visstatemem", "dense_rawpixel_nohint", "dense_visstatemem_nohint"],
        choices=[
            "dense_rawpixel",
            "dense_visstatemem",
            "dense_rawpixel_nohint",
            "dense_visstatemem_nohint",
            "fair_mem0_text",
            "fair_mem0_pixels",
            "mem0ai_official",
        ],
    )
    parser.add_argument("--text-encoder", default="BAAI/bge-m3", help="HF model or 'openai:text-embedding-3-small'")
    parser.add_argument("--vision-encoder", default="google/siglip2-base-patch16-384", help="HF vision encoder or '' to disable")
    parser.add_argument("--allow-text-only-fallback", action="store_true", help="Allow silent fallback if vision encoder fails to load")
    parser.add_argument("--max-budget-usd", type=float, default=6.0)
    parser.add_argument("--run-id", default="frozen_test_v21_external_baselines")
    args = parser.parse_args()

    prov_path = Path(args.providers)
    if not prov_path.exists():
        prov_path = ROOT / "configs" / "providers.example.yaml"

    router = LLMRouter(
        providers_cfg_path=prov_path,
        cache_db_path=ROOT / "data" / "cache" / "external_eval_cache.sqlite",
        ledger_path=ROOT / "data" / "cache" / "external_eval_ledger.jsonl",
        max_budget_usd=args.max_budget_usd,
    )

    rel_root = Path(args.release_dir)
    sc_dirs = sorted(
        p for p in rel_root.iterdir()
        if p.is_dir() and (p / "qa_verified.json").exists()
        and (args.scenarios is None or p.name in set(args.scenarios))
    )

    embed_cache = ROOT / "data" / "cache" / "dense_embed_cache.json"
    openai_keys = router.discover_provider_keys("openai_official") if "openai_official" in router.providers_cfg else []
    openai_key = openai_keys[0][1] if openai_keys else None

    vis_enc = None if (not args.vision_encoder or args.vision_encoder.lower() in ("none", "null", "off")) else args.vision_encoder
    ret_std = DenseMultimodalRetriever(
        args.text_encoder,
        vis_enc,
        mask_session_hints=False,
        embed_cache_path=embed_cache,
        openai_api_key=openai_key,
        allow_text_only_fallback=args.allow_text_only_fallback,
        router=router,
    )
    ret_nohint = DenseMultimodalRetriever(
        args.text_encoder,
        vis_enc,
        mask_session_hints=True,
        embed_cache_path=embed_cache,
        openai_api_key=openai_key,
        allow_text_only_fallback=args.allow_text_only_fallback,
        shared_from=ret_std,
        router=router,
    )

    all_records = []
    all_cf: Dict[str, List[Dict[str, Any]]] = {}

    for sc_dir in sc_dirs:
        sessions = [RenderedSession.model_validate(x) for x in json.loads((sc_dir / "sessions.json").read_text(encoding="utf-8"))]
        caption_map = json.loads((sc_dir / "caption_map.json").read_text(encoding="utf-8"))
        qa_items = [QAItem.model_validate(x) for x in json.loads((sc_dir / "qa_verified.json").read_text(encoding="utf-8"))]
        cf_pairs = [CounterfactualPair.model_validate(x) for x in json.loads((sc_dir / "counterfactuals.json").read_text(encoding="utf-8"))]

        for mode in args.modes:
            if mode == "dense_rawpixel":
                sys_obj = DenseRawPixelAgent(router, args.provider, args.model, ROOT, ret_std, top_k=4)
            elif mode == "dense_visstatemem":
                sys_obj = DenseVisStateMemAgent(router, args.provider, args.model, ROOT, ret_std, top_k=4)
            elif mode == "dense_rawpixel_nohint":
                sys_obj = DenseRawPixelAgent(router, args.provider, args.model, ROOT, ret_nohint, top_k=4)
            elif mode == "dense_visstatemem_nohint":
                sys_obj = DenseVisStateMemAgent(router, args.provider, args.model, ROOT, ret_nohint, top_k=4)
            elif mode == "fair_mem0_text":
                sys_obj = LLMConsolidatedMem0Agent(router, args.provider, args.model, ROOT, top_k=5, deliver_pixels=False)
            elif mode == "fair_mem0_pixels":
                sys_obj = LLMConsolidatedMem0Agent(router, args.provider, args.model, ROOT, top_k=5, deliver_pixels=True)
            elif mode == "mem0ai_official":
                pcfg = router.providers_cfg[args.provider]
                pkeys = router.discover_provider_keys(args.provider)
                api_key = pkeys[0][1] if pkeys else "local-vllm-key"
                # Match Qdrant vector dimension strictly to the configured text embedder (avoids 1536 vs 1024 crash!)
                if args.text_encoder.startswith("openai:"):
                    emb_dim = 3072 if "large" in args.text_encoder else 1536
                elif "bge-m3" in args.text_encoder.lower():
                    emb_dim = 1024
                else:
                    try:
                        from sentence_transformers import SentenceTransformer
                        emb_dim = int(SentenceTransformer(args.text_encoder).get_sentence_embedding_dimension())
                    except Exception:
                        emb_dim = 768
                mem0_cfg = {
                    "llm": {
                        "provider": "openai",
                        "config": {
                            "model": args.model,
                            "api_key": api_key,
                            "openai_base_url": pcfg["base_url"],
                            "temperature": 0.0,
                        },
                    },
                    "embedder": (
                        {"provider": "openai", "config": {"model": args.text_encoder.split(":", 1)[1], "api_key": openai_key or api_key}}
                        if args.text_encoder.startswith("openai:")
                        else {"provider": "huggingface", "config": {"model": args.text_encoder}}
                    ),
                    "vector_store": {
                        "provider": "qdrant",
                        "config": {"path": ":memory:", "embedding_model_dims": emb_dim},
                    },
                }
                sys_obj = RealMem0LibraryAgent(router, args.provider, args.model, ROOT, mem0_config=mem0_cfg, top_k=8)
            else:
                raise ValueError(mode)

            recs, cf_m = await evaluate_system_on_scenario(
                sys_obj, sessions, caption_map, qa_items, cf_pairs,
                run_id=args.run_id, arm="full", uses_retrieval=True,
            )
            all_records.extend(recs)
            main_recs = [r for r in recs if r.arm == "full"]
            acc = sum(1 for r in main_recs if r.mcq_correct) / max(1, len(main_recs))
            ev_by_qid = {q.question_id: set(q.evidence_sessions) for q in qa_items}
            ret_hits = [
                ev_by_qid[r.question_id].issubset(set(r.retrieved_sessions))
                for r in main_recs
                if r.question_id in ev_by_qid and ev_by_qid[r.question_id]
            ]
            ret_s = f" R@k={sum(ret_hits)/len(ret_hits):.1%}" if ret_hits else ""
            cf_s = f" | CVC={cf_m['paired_consistency']:.1%} MPFR={cf_m['by_intervention']['feedback_flip_mpfr']['paired_consistency']:.1%}" if cf_m else ""
            print(f"  [{sc_dir.name}] {sys_obj.name}::full -> Acc={acc:.1%}{ret_s} (n={len(main_recs)}){cf_s} | cum_cost=${router.total_cost_usd:.4f}", flush=True)
            if cf_m:
                all_cf.setdefault(sys_obj.name, []).append(cf_m)

        # Incremental checkpoint after every scenario
        out_dir = ROOT / "results" / args.run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        summary = summarize_eval_records(all_records)
        (out_dir / "records.jsonl").write_text("\n".join(r.model_dump_json() for r in all_records) + "\n", encoding="utf-8")
        (out_dir / "summary.json").write_text(json.dumps({"summary": summary, "counterfactual_metrics": all_cf}, indent=2, ensure_ascii=False), encoding="utf-8")

    out_dir = ROOT / "results" / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize_eval_records(all_records)
    (out_dir / "records.jsonl").write_text("\n".join(r.model_dump_json() for r in all_records) + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps({"summary": summary, "counterfactual_metrics": all_cf}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(all_records)} external baseline records to {out_dir} (total cost=${router.total_cost_usd:.4f})")
    router.cache.close()


if __name__ == "__main__":
    asyncio.run(main())
