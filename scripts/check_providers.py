"""One-command provider key audit & optional live connectivity smoke-test.

Usage:
    # Zero-cost env var audit (does NOT make any API calls):
    python scripts/check_providers.py

    # Live connectivity test on configured providers (tiny 5-token ping):
    python scripts/check_providers.py --live --providers google_ai_studio zhipu deepseek bailian
"""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.llm_router import LLMRouter  # noqa: E402


async def ping_provider(router: LLMRouter, provider: str, model: str) -> str:
    try:
        res = await router.complete(
            [{"role": "user", "content": "Reply with ONLY the word OK."}],
            provider=provider,
            model=model,
            max_tokens=8,
            temperature=0.0,
            use_cache=False,
            retries=1,
            tag="smoke_ping",
        )
        txt = res["text"].strip().replace("\n", " ")[:40]
        return f"OK ({res['latency_ms']:.0f}ms, reply='{txt}')"
    except Exception as e:
        return f"FAIL ({str(e)[:120]})"


async def main() -> None:
    parser = argparse.ArgumentParser(description="Audit configured API keys and optionally ping providers.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "providers.example.yaml"))
    parser.add_argument("--live", action="store_true", help="Send a tiny 5-token ping to verify live connectivity")
    parser.add_argument("--all-keys", action="store_true", help="Ping every individual key slot in multi-key pools")
    parser.add_argument("--vision", action="store_true", help="Also run 1 real keyframe vision check")
    parser.add_argument("--list-models", action="store_true", help="Also query /models on selected providers to verify exact model IDs")
    parser.add_argument("--providers", nargs="*", default=None, help="Specific providers to ping in --live mode")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_path}")

    router = LLMRouter(
        providers_cfg_path=cfg_path,
        cache_db_path=ROOT / "data" / "cache" / "smoke_cache.sqlite",
        ledger_path=ROOT / "data" / "cache" / "smoke_ledger.jsonl",
        max_budget_usd=0.20,
        dry_run=not args.live,
    )

    print("=== Provider API Key Audit ===")
    ready = []
    for pname, pcfg in router.providers_cfg.items():
        keys = router.discover_provider_keys(pname)
        models = list(pcfg.get("models", {}).keys())
        status = f"READY ({len(keys)} key(s): {[k[0] for k in keys]})" if keys else "MISSING KEY"
        print(f"  {pname:18s} | {status:48s} | models={models}")
        if keys:
            ready.append((pname, models[0]))

    print("\n=== Role Mapping Status ===")
    for role, rcfg in router.roles_cfg.items():
        pname, mname = rcfg["provider"], rcfg["model"]
        has_key = bool(router.discover_provider_keys(pname))
        flag = "OK" if has_key else "NEEDS KEY"
        print(f"  {role:18s} -> {pname}/{mname:28s} [{flag}]")

    if args.live:
        targets = [
            (p, m) for p, m in ready
            if args.providers is None or p in args.providers
        ]
        if args.list_models:
            print(f"\n=== Available Model IDs ===")
            for p, _ in targets:
                try:
                    pool, _ = router._get_pool_and_sem(p)
                    slot = await pool.acquire()
                    resp = await slot.client.models.list()
                    ids = [m.id for m in resp.data][:25]
                    print(f"  {p:18s}: {ids}")
                except Exception as e:
                    print(f"  {p:18s}: list_models error ({str(e)[:100]})")
        print(f"\n=== Live Ping ({len(targets)} provider(s)) ===")
        for p, m in targets:
            if args.all_keys:
                import time
                pool, _ = router._get_pool_and_sem(p)
                for slot in pool.slots:
                    try:
                        t0 = time.perf_counter()
                        resp = await slot.client.chat.completions.create(
                            model=m,
                            messages=[{"role": "user", "content": "Reply with ONLY OK."}],
                            max_tokens=8,
                            temperature=0.0,
                        )
                        ms = (time.perf_counter() - t0) * 1000.0
                        txt = (resp.choices[0].message.content or "").strip()[:30]
                        print(f"  {p:18s} [{slot.slot_name:18s}] ({m:24s}): OK ({ms:.0f}ms, reply='{txt}')")
                    except Exception as e:
                        print(f"  {p:18s} [{slot.slot_name:18s}] ({m:24s}): FAIL ({str(e)[:100]})")
            else:
                res = await ping_provider(router, p, m)
                print(f"  {p:18s} ({m:28s}): {res}")
        if args.vision:
            sample_img = ROOT / "data" / "frames" / "culinary_01" / "video1" / "step01_early_incomplete.jpg"
            if sample_img.exists():
                msg = router.build_vision_message("Describe the main food or object visible in 6 words.", [sample_img])
                vres = await router.complete([msg], role="vision_extractor", max_tokens=40, use_cache=False, tag="smoke_vision")
                print(f"  VISION CHECK       ({sample_img.name:28s}): OK ({vres['latency_ms']:.0f}ms, reply='{vres['text'].strip()[:80]}')")
    else:
        print("\n(Dry audit only — zero API calls made. Pass --live to send a 5-token ping.)")
    router.cache.close()


if __name__ == "__main__":
    asyncio.run(main())
