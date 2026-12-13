"""Red-Team Gate 2: Adversarial Statistical & Claims Auditor (autoresearch-tac governance).

Feeds the exact compiled `results/paper_assets/master_metrics.json` + `results/preregistration.json`
+ `results/red_team_gate1_frozen_test.json` to an adversarial Reviewer #2 / Area Chair model (`gpt-5.4`
or `deepseek-chat`) to ruthlessly hunt for:
  - overstated causal claims,
  - statistical gaps or unsupported conclusions,
  - fairness flaws across baselines vs VisStateMem,
  - dataset limitations that MUST be disclosed in the Limitations section.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.llm_router import LLMRouter  # noqa: E402


def compute_rt1_digest(rt1: dict, release_dir: Path) -> dict:
    """Compute honest Red-Team Gate 1 visual grounding & CF flip rates using actual CF-bearing item denominators."""
    cf_qids: set[str] = set()
    if release_dir.exists():
        for sc_dir in sorted(p for p in release_dir.iterdir() if p.is_dir()):
            cp = sc_dir / "counterfactuals.json"
            if cp.exists():
                for c in json.loads(cp.read_text(encoding="utf-8")):
                    if c.get("question_id"):
                        cf_qids.add(c["question_id"])
    findings = rt1.get("findings", [])
    cf_findings = [
        f for f in findings
        if (f["has_cf"] if "has_cf" in f else (f.get("question_id") in cf_qids if cf_qids else f.get("cf_flip_valid") is not None))
    ]
    return {
        "audited_n": rt1["audited_n"],
        "pass": rt1["pass_count"],
        "warn": rt1["warn_count"],
        "fail": rt1["fail_count"],
        "vis_valid_rate": round(sum(1 for f in findings if f.get("visual_grounding_valid")) / max(1, len(findings)), 3),
        "cf_audited_n": len(cf_findings),
        "cf_valid_count": sum(1 for f in cf_findings if f.get("cf_flip_valid")),
        "cf_valid_rate": round(sum(1 for f in cf_findings if f.get("cf_flip_valid")) / max(1, len(cf_findings)), 3),
    }


async def run_gate2(provider: str, model: str, out_path: Path) -> None:
    v21_m = ROOT / "results" / "paper_assets_v21" / "master_metrics_v21.json"
    v21_p = ROOT / "results" / "preregistration_v21.json"
    master = json.loads((v21_m if v21_m.exists() else (ROOT / "results" / "paper_assets" / "master_metrics.json")).read_text(encoding="utf-8"))
    prereg = json.loads((v21_p if v21_p.exists() else (ROOT / "results" / "preregistration.json")).read_text(encoding="utf-8"))
    rt1 = json.loads((ROOT / "results" / "red_team_gate1_frozen_test.json").read_text(encoding="utf-8"))

    # Compact statistical digest so auditor sees EVERY number cleanly
    digest: dict = {
        "preregistration": {
            "protocol_id": prereg.get("schema_version") or prereg.get("protocol_id"),
            "n_locked_files": prereg.get("total_locked_files") or len(prereg.get("frozen_code_sha256", {})),
        },
        "red_team_gate1": compute_rt1_digest(rt1, ROOT / "data" / "release"),
        "models": {},
    }
    for m, mdata in master["models"].items():
        rows = {}
        for k, v in mdata["summary"].items():
            if v["arm"] == "counterfactual_swap":
                continue
            rows[k] = {
                "acc": v["mcq_acc"],
                "ci95": v["mcq_ci95"],
                "ece": v["metamemory_ece"],
                "by_task": v["by_task"],
                "avg_tok": v["avg_input_tokens"],
                "avg_img": v["avg_delivered_images"],
            }
        digest["models"][m] = {
            "rows": rows,
            "cf_exact": mdata.get("cf_exact", mdata.get("cf_micro")),
            "significance": mdata.get("significance", mdata.get("mcnemar")),
        }
    if "open_rrg_gpt41mini" in master:
        digest["open_rrg_gpt41mini"] = {
            k: {
                "mcq": v["mcq_acc"],
                "open_j1": v["open_acc"],
                "rrg": v["recognition_recall_gap"],
                "kappa": v["judge_kappa"],
            }
            for k, v in master["open_rrg_gpt41mini"].items()
            if v["arm"] != "counterfactual_swap"
        }

    router = LLMRouter(
        providers_cfg_path=ROOT / "configs" / "providers.yaml",
        cache_db_path=ROOT / "data" / "cache" / "red_team_cache.sqlite",
        ledger_path=ROOT / "data" / "cache" / "red_team_ledger.jsonl",
        max_budget_usd=2.0,
    )
    sys_p = (
        "You are an extraordinarily rigorous SIGIR / NeurIPS Senior Area Chair & Reviewer #2 conducting "
        "Red-Team Gate 2 (Statistical & Methodological Audit) on CausalVisMem v2.0 before paper drafting. "
        "Be brutally honest and constructive. Structure your audit in Markdown with:\n"
        "1. Overall Readiness Verdict (ACCEPT-READY / MINOR-REVISIONS / MAJOR-REVISIONS)\n"
        "2. Strongest Bulletproof Contributions (with exact numbers to headline)\n"
        "3. Top 5 Adversarial Attacks a Harsh SIGIR Reviewer #2 Will Raise + Concrete Mitigations/Framing\n"
        "4. Mandatory Limitations & Threats to Validity to Disclose Honestly\n"
        "5. Exact Claims Allowed vs Claims Forbidden (so the manuscript never overclaims!)."
    )
    user_p = f"Audit the following complete Frozen Test statistical digest for CausalVisMem v2.0:\n\n```json\n{json.dumps(digest, indent=2, ensure_ascii=False)}\n```"
    res = await router.complete(
        [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
        provider=provider,
        model=model,
        temperature=0.2,
        max_tokens=3600,
        tag=f"red_team_gate2_{model}",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(res["text"], encoding="utf-8")
    print(f"Wrote Red-Team Gate 2 report to {out_path} (cost=${res['cost_usd']:.4f})")
    router.cache.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Red-Team Gate 2 statistical audit on compiled Frozen Test metrics.")
    parser.add_argument("--provider", default="openai_official")
    parser.add_argument("--model", default="gpt-5.4")
    parser.add_argument("--out", default=str(ROOT / "results" / "red_team_gate2_report.md"))
    args = parser.parse_args()
    asyncio.run(run_gate2(args.provider, args.model, Path(args.out)))


if __name__ == "__main__":
    main()
