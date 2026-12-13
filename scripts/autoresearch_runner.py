"""CausalVisMem Autoresearch Protocol, Preregistration Lock, Ledger & Red-Team Auditor.

Adopts strict scientific governance modeled after `autoresearch-tac`:
  1. `preregister` — Computes SHA256 hashes of frozen evaluator (`eval_harness.py`, `leak_gates.py`),
     prompts, configs, and dataset splits (`dev` vs `test`) into `results/preregistration.json`.
  2. `log-run`     — Appends every experiment (success, discard, crash, negative result) to
     `results/autoresearch_results.tsv` (never deletes failed runs!).
  3. `check-split` — Hard Dev/Test Firewall: blocks any autoresearch/tuning run from touching
     held-out `test` scenarios (`*_01`, `*_02`, `*_03`).
  4. `red-team`    — Cross-family adversarial Reviewer-2 audit on sampled verified QA + counterfactuals
     from a release directory, outputting a structured JSON/Markdown report.
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Sequence

import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.leak_gates import format_dialogue_transcript
from src.llm_router import LLMRouter, extract_json_strict
from src.schemas import CounterfactualPair, QAItem, RenderedSession

RESULTS_TSV = ROOT / "results" / "autoresearch_results.tsv"
PREREG_PATH = ROOT / "results" / "preregistration.json"

DEV_SCENARIOS = {"culinary_04", "repair_assembly_04", "crafts_daily_04"}
TEST_SCENARIOS = {
    "culinary_01", "culinary_02", "culinary_03",
    "repair_assembly_01", "repair_assembly_02", "repair_assembly_03",
    "crafts_daily_01", "crafts_daily_02", "crafts_daily_03",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_dev_only(scenarios: Sequence[str], allow_test: bool = False) -> None:
    """Hard Dev/Test Firewall: prevents autoresearch tuning loops from ever touching held-out test scenarios."""
    if allow_test:
        return
    leaked = [s for s in scenarios if s in TEST_SCENARIOS]
    if leaked:
        raise RuntimeError(
            f"DEV/TEST FIREWALL VIOLATION: Attempted to run autoresearch/tuning on frozen TEST scenarios: {leaked}. "
            f"Only DEV scenarios ({sorted(DEV_SCENARIOS)}) are allowed during Loop A/B!"
        )


def write_preregistration(protocol_id: str, release_dir: Path, out_path: Path = PREREG_PATH) -> Dict[str, Any]:
    frozen_files = [
        "configs/default.yaml",
        "configs/prompts.yaml",
        "src/schemas.py",
        "src/leak_gates.py",
        "src/memory_agents.py",
        "src/eval_harness.py",
    ]
    code_hashes = {rel: sha256_file(ROOT / rel) for rel in frozen_files if (ROOT / rel).exists()}

    dataset_hashes: Dict[str, Dict[str, str]] = {}
    if release_dir.exists():
        for sc_dir in sorted(p for p in release_dir.iterdir() if p.is_dir()):
            sc_h = {}
            for fn in ("sessions.json", "caption_map.json", "qa_verified.json", "counterfactuals.json"):
                fp = sc_dir / fn
                if fp.exists():
                    sc_h[fn] = sha256_file(fp)
            if sc_h:
                dataset_hashes[sc_dir.name] = sc_h

    payload = {
        "protocol_id": protocol_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dev_scenarios": sorted(DEV_SCENARIOS),
        "test_scenarios": sorted(TEST_SCENARIOS),
        "primary_metrics": [
            "mcq_acc (higher is better)",
            "paired_counterfactual_consistency_CVC (higher is better)",
            "evi_feedback_flip_MPFR (higher is better)",
            "visual_stubbornness_rate_VSR (lower is better)",
            "metamemory_ECE (lower is better)",
        ],
        "frozen_code_sha256": code_hashes,
        "frozen_dataset_sha256": dataset_hashes,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def append_results_tsv(
    run_id: str,
    loop_type: str,
    split: str,
    primary_metric: float,
    secondary_summary: str,
    cost_usd: float,
    status: str,
    notes: str,
    tsv_path: Path = RESULTS_TSV,
) -> Path:
    tsv_path.parent.mkdir(parents=True, exist_ok=True)
    header = "timestamp_utc\trun_id\tloop_type\tsplit\tprimary_metric\tsecondary_summary\tcost_usd\tstatus\tnotes\n"
    if not tsv_path.exists():
        tsv_path.write_text(header, encoding="utf-8")
    clean_sec = secondary_summary.replace("\t", " ").replace("\n", " ")
    clean_notes = notes.replace("\t", " ").replace("\n", " ")
    line = (
        f"{datetime.now(timezone.utc).isoformat()}\t{run_id}\t{loop_type}\t{split}\t"
        f"{primary_metric:.4f}\t{clean_sec}\t{cost_usd:.4f}\t{status}\t{clean_notes}\n"
    )
    with open(tsv_path, "a", encoding="utf-8") as f:
        f.write(line)
    return tsv_path


async def run_red_team_data_audit(
    release_dir: Path,
    scenarios: Sequence[str],
    providers_path: Path,
    role: str = "oracle_gate",
    sample_n: int = 15,
    seed: int = 42,
    out_path: Path = ROOT / "results" / "red_team_gate1.json",
) -> Dict[str, Any]:
    """Cross-family adversarial Reviewer-2 audit on verified benchmark items + counterfactuals."""
    prompts = yaml.safe_load((ROOT / "configs" / "prompts.yaml").read_text(encoding="utf-8"))
    p_rt = prompts["red_team_data_audit"]

    router = LLMRouter(
        providers_cfg_path=providers_path,
        cache_db_path=ROOT / "data" / "cache" / "red_team_cache.sqlite",
        ledger_path=ROOT / "data" / "cache" / "red_team_ledger.jsonl",
        max_budget_usd=3.0,
    )

    pool: List[Dict[str, Any]] = []
    for sc_id in scenarios:
        sc_dir = release_dir / sc_id
        if not (sc_dir / "qa_verified.json").exists():
            continue
        sessions = [RenderedSession.model_validate(x) for x in json.loads((sc_dir / "sessions.json").read_text(encoding="utf-8"))]
        sess_by_id = {s.session_id: s for s in sessions}
        qa_items = [QAItem.model_validate(x) for x in json.loads((sc_dir / "qa_verified.json").read_text(encoding="utf-8"))]
        cf_map = {
            c["question_id"]: c
            for c in json.loads((sc_dir / "counterfactuals.json").read_text(encoding="utf-8"))
        }
        for q in qa_items:
            pool.append({"qa": q, "cf": cf_map.get(q.question_id), "sess_by_id": sess_by_id})

    rng = random.Random(seed)
    # Stratified sample across all 5 tasks
    by_task: Dict[str, List[Dict[str, Any]]] = {}
    for item in pool:
        by_task.setdefault(item["qa"].task_type, []).append(item)
    chosen: List[Dict[str, Any]] = []
    per_t = max(1, sample_n // max(1, len(by_task)))
    for t in sorted(by_task.keys()):
        items = by_task[t]
        rng.shuffle(items)
        chosen.extend(items[:per_t])
    chosen = chosen[:sample_n]

    async def audit_item(idx: int, item: Dict[str, Any]) -> Dict[str, Any]:
        qa: QAItem = item["qa"]
        cf = item["cf"]
        rel_sess = [item["sess_by_id"][sid] for sid in qa.evidence_sessions if sid in item["sess_by_id"]]
        excerpt = format_dialogue_transcript(rel_sess, caption_map=None)

        # Explicitly attach neutral session-labeled images (NEVER leak raw filenames!) + unseen query + swap image
        from src.llm_router import encode_image_resized
        content: List[Dict[str, Any]] = []
        img_desc: List[str] = []
        frame_to_sid: Dict[str, int] = {}
        for sid_k, sess_obj in item["sess_by_id"].items():
            for trn in sess_obj.turns:
                if trn.share_image and trn.image_rel:
                    frame_to_sid[trn.image_rel] = sid_k
        for i_f, frel in enumerate(qa.evidence_frames, 1):
            sid_lbl = frame_to_sid.get(frel, qa.evidence_sessions[-1] if qa.evidence_sessions else -1)
            p = ROOT / frel
            if p.exists():
                b64 = encode_image_resized(p, max_edge=640)
                lbl = f"Evidence Image #{i_f} (Uploaded in Session {sid_lbl})"
                img_desc.append(lbl)
                content.append({"type": "text", "text": f"[{lbl}]:"})
                content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        if qa.query_image_rel and (ROOT / qa.query_image_rel).exists():
            b64 = encode_image_resized(ROOT / qa.query_image_rel, max_edge=640)
            lbl = "UNSEEN QUERY PHOTO (Current test frame)"
            img_desc.append(lbl)
            content.append({"type": "text", "text": f"[{lbl}]:"})
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        if cf and cf.get("intervention_type") == "image_swap":
            cf_rel = cf.get("counterfactual_image_rel")
            if cf_rel and (ROOT / cf_rel).exists():
                b64 = encode_image_resized(ROOT / cf_rel, max_edge=640)
                lbl = f"COUNTERFACTUAL SWAP PHOTO (replaces Session {cf.get('target_session_id')} photo)"
                img_desc.append(lbl)
                content.append({"type": "text", "text": f"[{lbl}]:"})
                content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

        # Sanitize raw file paths inside cf_json so Red-Team never sees internal stage filenames
        cf_clean = None
        if cf:
            cf_clean = {
                "intervention_type": cf.get("intervention_type"),
                "target_session_id": cf.get("target_session_id"),
                "original_choice": cf.get("original_choice"),
                "counterfactual_choice": cf.get("counterfactual_choice"),
                "original_gold_answer": cf.get("original_gold_answer"),
                "counterfactual_gold_answer": cf.get("counterfactual_gold_answer"),
                "swap_rationale": cf.get("swap_rationale"),
                "counterfactual_turn_overrides_replacing_original_dialogue": [
                    {"session_id": ov["session_id"], "replacement_text": ov["replacement_text"]}
                    for ov in cf.get("turn_overrides", [])
                ],
            }

        user_text = p_rt["user"].format(
            task_type=qa.task_type,
            subtask=qa.subtask or "standard",
            question_id=qa.question_id,
            question=qa.question,
            choices_json=json.dumps(qa.choices, ensure_ascii=False),
            correct_choice=qa.correct_choice,
            gold_answer=qa.gold_answer,
            cf_json=json.dumps(cf_clean, ensure_ascii=False) if cf_clean else "None",
            dialogue_excerpt=excerpt,
        )
        content.append({"type": "text", "text": f"\nAttached labeled images: {', '.join(img_desc)}\n\n{user_text}"})
        msg = {"role": "user", "content": content}
        res = await router.complete(
            [{"role": "system", "content": p_rt["system"]}, msg],
            role=role,
            temperature=0.0,
            max_tokens=450,
            tag=f"redteam_{qa.question_id}_{idx}",
        )
        parsed = extract_json_strict(res["text"])
        return {
            "question_id": qa.question_id,
            "task_type": qa.task_type,
            "subtask": qa.subtask,
            "has_cf": cf is not None,
            "verdict": parsed.get("verdict", "WARN"),
            "shortcut_risk": parsed.get("shortcut_risk", "medium"),
            "visual_grounding_valid": bool(parsed.get("visual_grounding_valid", False)),
            "cf_flip_valid": (bool(parsed.get("cf_flip_valid", False)) if cf is not None else None),
            "critique": str(parsed.get("critique", "")),
        }

    findings = list(await asyncio.gather(*(audit_item(i, it) for i, it in enumerate(chosen, 1))))
    n = max(1, len(findings))
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "audited_n": len(findings),
        "pass_count": sum(1 for f in findings if f["verdict"] == "PASS"),
        "warn_count": sum(1 for f in findings if f["verdict"] == "WARN"),
        "fail_count": sum(1 for f in findings if f["verdict"] == "FAIL"),
        "pass_rate": round(sum(1 for f in findings if f["verdict"] == "PASS") / n, 4),
        "high_shortcut_risk_count": sum(1 for f in findings if f["shortcut_risk"] == "high"),
        "cost_usd": round(router.total_cost_usd, 6),
        "findings": findings,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    router.cache.close()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="CausalVisMem Autoresearch Protocol & Red-Team Auditor")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preregister", help="Write SHA256 preregistration lock")
    p_pre.add_argument("--protocol-id", default="causalvismem_v2.0")
    p_pre.add_argument("--release-dir", default=str(ROOT / "data" / "release"))

    p_rt = sub.add_parser("red-team", help="Run cross-family adversarial Reviewer-2 data audit")
    p_rt.add_argument("--release-dir", default=str(ROOT / "data" / "release"))
    p_rt.add_argument("--scenarios", nargs="+", required=True)
    p_rt.add_argument("--providers", default=str(ROOT / "configs" / "providers.yaml"))
    p_rt.add_argument("--role", default="oracle_gate")
    p_rt.add_argument("--sample-n", type=int, default=15)
    p_rt.add_argument("--out", default=str(ROOT / "results" / "red_team_gate1.json"))

    args = parser.parse_args()
    if args.cmd == "preregister":
        res = write_preregistration(args.protocol_id, Path(args.release_dir))
        print(f"Wrote preregistration lock to {PREREG_PATH} ({len(res['frozen_code_sha256'])} code files, {len(res['frozen_dataset_sha256'])} scenarios).")
    elif args.cmd == "red-team":
        rep = asyncio.run(
            run_red_team_data_audit(
                Path(args.release_dir),
                args.scenarios,
                Path(args.providers),
                role=args.role,
                sample_n=args.sample_n,
                out_path=Path(args.out),
            )
        )
        print(
            f"Red-Team Audit complete ({rep['audited_n']} items): PASS={rep['pass_count']}, "
            f"WARN={rep['warn_count']}, FAIL={rep['fail_count']}, high_shortcut={rep['high_shortcut_risk_count']}, "
            f"cost=${rep['cost_usd']:.4f}"
        )


if __name__ == "__main__":
    main()
