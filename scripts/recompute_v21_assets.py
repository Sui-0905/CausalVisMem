"""Zero-Cost CausalVisMem v2.1 Publication Asset & Corrected-ECE Compiler.

Strictly $0.00 API cost (ZERO network calls; read-only SQLite SHA-256 cache replay):
  1. Cryptographically recovers exact raw LLM response texts from SQLite caches
     (`eval_cache.sqlite`, `external_eval_cache.sqlite`, `gemini35_cache.sqlite`)
     using the legacy v2.0 4-field SHA-256 fingerprint for all 8 core architectures
     (plus isolated `external_eval_cache.sqlite` token-signature lookup for external
     baselines), re-parses `Confidence: 1` with the fixed `parse_choice_and_confidence`
     (`1 -> 0.20`, not `1.00`), and computes exact integer-binned before/after Metamemory
     ECE (`compute_ece(..., decimals=None)` for zero double-rounding).
  2. Filters all existing Frozen Test records strictly to the clean, deduplicated
     `CausalVisMem v2.1` release (`data/release_v21/`), recomputing rule-based error
     categories via fixed `attribute_failure_stage` (subtracting unseen EVI query photo)
     and inferring per-run choice order directly from data rather than `run_id` strings.
  3. Computes ALL metrics directly from exact integer counts (`hits / n`) with ZERO
     intermediate double-rounding (including RRG, 5-task macro average, and 3-decimal ECE),
     adds CF-Subset Original Accuracy alongside CVC/MPFR, reports exact Always-A/B/C/D
     baselines, exact token savings %, J2 (`deepseek-chat`) as primary Open-Ended Free Recall
     (with J1 `gpt-4.1-mini` honestly labeled "Strict-Literal Judge, Same Rubric"),
     Rule-Based Error Categories, AND exact Scenario-Level Paired Sign-Flip Permutation
     p-values (2^S exact permutations) alongside item-level McNemar p-values and
     2,000-resample Bootstrap 95% CIs.
  4. Emits 6 vector PDF + 300-DPI PNG figures, 4 `booktabs` LaTeX tables,
     `master_metrics_v21.json`, `robustness_stats_v21.json`, and
     `sqlite_ece_recovery.json` under `results/paper_assets_v21/`.
"""
from __future__ import annotations

import asyncio
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.llm_router as _lr  # noqa: E402
import src.memory_agents as _ma  # noqa: E402
import src.external_baselines as _eb  # noqa: E402
from src.eval_harness import (  # noqa: E402
    ALL_TASKS,
    attribute_failure_stage,
    bootstrap_ci,
    build_system,
    cohens_kappa,
    compute_ece,
    is_abstention_choice_text,
    is_abstention_prediction,
    mcnemar_pvalue,
)
from src.leak_gates import parse_choice_and_confidence  # noqa: E402
from src.schemas import CounterfactualPair, QAItem, RenderedSession  # noqa: E402
from scripts.analyze_ir_and_behavior import (  # noqa: E402
    compute_flip_asymmetry_and_vsr,
    compute_ir_ranking,
    compute_pixel_l1_baseline,
    compute_stored_retrieval_by_task,
)
import random  # noqa: E402

# Fast in-memory image encoding cache so offline SHA-256 replay finishes in seconds
_ORIG_ENC = _lr.encode_image_resized


@lru_cache(maxsize=4096)
def _cached_enc_str(path_str: str, max_edge: int = 768, jpeg_quality: int = 85) -> str:
    return _ORIG_ENC(Path(path_str), max_edge=max_edge, jpeg_quality=jpeg_quality)


def _fast_enc(image_path: Path, max_edge: int = 768, jpeg_quality: int = 85) -> str:
    return _cached_enc_str(str(image_path), max_edge=max_edge, jpeg_quality=jpeg_quality)


_lr.encode_image_resized = _fast_enc
_ma.encode_image_resized = _fast_enc
_eb.encode_image_resized = _fast_enc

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

MODEL_DISPLAY_ORDER = [
    "gpt-4.1-mini",
    "gpt-5.4-mini",
    "gpt-5.4",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "Qwen3-VL-8B-Instruct",
    "InternVL3-8B",
]

MODEL_PROVIDER_MAP = {
    "gpt-4.1-mini": "openai_official",
    "gpt-5.4-mini": "openai_official",
    "gpt-5.4": "openai_official",
    "gemini-3.1-flash-lite": "google_ai_studio",
    "gemini-3.5-flash-lite": "google_ai_studio",
}


class OfflineLegacySQLiteRouter:
    """Strictly read-only SQLite lookup using v2.0 4-field SHA-256. ZERO network access."""

    def __init__(self, db_paths: Sequence[Path]):
        self.lookup: Dict[str, Tuple[str, int, int, int, str]] = {}
        self.by_token_sig: Dict[Tuple[str, int, int, str], List[Tuple[Optional[float], str]]] = defaultdict(list)
        self.ext_by_token_sig: Dict[Tuple[str, int, int, str], List[Tuple[Optional[float], str]]] = defaultdict(list)
        self.by_token_sig_hashes: Dict[Tuple[str, int, int, str], List[Tuple[Optional[float], str, str]]] = defaultdict(list)
        self.ext_by_token_sig_hashes: Dict[Tuple[str, int, int, str], List[Tuple[Optional[float], str, str]]] = defaultdict(list)
        for db in db_paths:
            if not db.exists():
                continue
            conn = sqlite3.connect(str(db))
            for h, _prov, model, txt, itok, otok, ctok in conn.execute(
                "SELECT req_hash, provider, model, response_text, input_tokens, output_tokens, cached_tokens FROM cache"
            ):
                if h not in self.lookup:
                    self.lookup[h] = (txt or "", int(itok or 0), int(otok or 0), int(ctok or 0), db.name)
                if txt:
                    ch, fixed_c = parse_choice_and_confidence(txt)
                    if ch is not None and fixed_c is not None:
                        sig_k = (model, int(itok or 0), int(otok or 0), ch)
                        self.by_token_sig[sig_k].append((fixed_c, db.name))
                        self.by_token_sig_hashes[sig_k].append((fixed_c, db.name, h))
                        if "external" in db.name.lower():
                            self.ext_by_token_sig[sig_k].append((fixed_c, db.name))
                            self.ext_by_token_sig_hashes[sig_k].append((fixed_c, db.name, h))
            conn.close()
        self.hits = 0
        self.misses = 0
        self.last_hit_hash: Optional[str] = None
        self.last_hit_db: Optional[str] = None

    @staticmethod
    def legacy_fp(provider: str, model: str, messages: List[Dict[str, Any]], temperature: float) -> str:
        payload = json.dumps(
            {"provider": provider, "model": model, "messages": messages, "temperature": temperature},
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    async def complete(
        self,
        messages: List[Dict[str, Any]],
        *,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        assert provider and model
        h = self.legacy_fp(provider, model, messages, temperature)
        row = self.lookup.get(h)
        if row is not None:
            self.hits += 1
            txt, itok, otok, ctok, dbn = row
            self.last_hit_hash = h
            self.last_hit_db = dbn
            return {
                "text": txt,
                "input_tokens": itok,
                "output_tokens": otok,
                "cached_tokens": ctok,
                "cost_usd": 0.0,
                "latency_ms": 0.0,
                "from_cache": True,
                "req_hash": h,
                "source_db": dbn,
            }
        self.misses += 1
        self.last_hit_hash = None
        self.last_hit_db = None
        return {
            "text": "",
            "input_tokens": 0,
            "output_tokens": 0,
            "cached_tokens": 0,
            "cost_usd": 0.0,
            "latency_ms": 0.0,
            "from_cache": False,
            "req_hash": h,
            "source_db": None,
        }


def reconstruct_v21_243_meta(v20_release_dir: Path) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Deterministically reconstruct the pre-R1/R2 243-QA / 74-CF v2.1 option-order metadata used by BUPT Qwen3-VL GPU runs."""
    letters = ("A", "B", "C", "D")
    drop_qa_243 = {
        "crafts_daily_02_esb_048", "crafts_daily_02_esb_033", "crafts_daily_02_esb_034",
        "repair_assembly_02_esb_030", "repair_assembly_02_esb_033", "culinary_03_cmcabs_090", "repair_assembly_03_esb_032",
    }
    drop_cf_qids_243 = {
        "repair_assembly_02_esb_030", "crafts_daily_03_dvu_063", "crafts_daily_03_dvu_055", "crafts_daily_03_ver_005",
    }
    drop_cf_pids_243 = {
        "crafts_daily_01_cf_swap_050", "crafts_daily_01_cf_swap_032", "crafts_daily_03_cf_swap_053",
        "crafts_daily_03_cf_swap_015", "culinary_01_cf_swap_044",
    }
    all_qas: List[Dict[str, Any]] = []
    cf_by_qid: Dict[str, Dict[str, Any]] = {}
    for sc_dir in sorted(p for p in v20_release_dir.iterdir() if p.is_dir() and (p / "qa_verified.json").exists()):
        all_qas.extend(json.loads((sc_dir / "qa_verified.json").read_text(encoding="utf-8")))
        for c in json.loads((sc_dir / "counterfactuals.json").read_text(encoding="utf-8")):
            if c["question_id"] not in drop_cf_qids_243:
                cf_by_qid[c["question_id"]] = c
    clusters: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for q in all_qas:
        if q["question_id"] in drop_qa_243:
            continue
        fk = tuple(sorted(q.get("evidence_frames", [])))
        if q["task_type"] == "VER":
            vc = "blade_grip_merged" if q["question_id"] in ("repair_assembly_02_ver_019", "repair_assembly_02_ver_020") else (q.get("visual_category") or "")
            clusters[(q["scenario_id"], q["task_type"], fk, vc)].append(q)
        else:
            clusters[(q["scenario_id"], q["task_type"], q.get("subtask") or "", fk, q.get("query_image_rel") or "")].append(q)
    kept = [
        sorted(items, key=lambda x: (
            0 if x["question_id"] in cf_by_qid else 1,
            0 if (not x.get("is_unanswerable") and (x.get("gate_audit") or {}).get("gate3_caption_bypass_passed")) else 1,
            x["question_id"],
        ))[0]
        for _, items in sorted(clusters.items())
    ]
    by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for q in kept:
        by_task[q["task_type"]].append(q)
    perm_map: Dict[str, Dict[str, str]] = {}
    global_offset = 0
    for task in ("VER", "ESB", "DVU", "EVI-CF", "CMC-ABS"):
        t_items = sorted(by_task[task], key=lambda x: x["question_id"])
        for idx, q in enumerate(t_items):
            target = letters[(global_offset + idx) % 4]
            other_old = [l for l in letters if l != q["correct_choice"]]
            other_new = [l for l in letters if l != target]
            seed_int = int(hashlib.sha256(f"v21_bal::{q['question_id']}".encode("utf-8")).hexdigest()[:8], 16)
            random.Random(seed_int).shuffle(other_new)
            perm = {q["correct_choice"]: target}
            for o, n in zip(other_old, other_new):
                perm[o] = n
            perm_map[q["question_id"]] = perm
            inv = {nl: ol for ol, nl in perm.items()}
            q["choices"] = {l: q["choices"][inv[l]] for l in letters}
            q["correct_choice"] = target
            q["abstention_choices"] = [k for k in letters if is_abstention_choice_text(q["choices"][k])]
        global_offset = (global_offset + len(t_items)) % 4
    qa_243 = {q["question_id"]: q for q in kept}
    cf_243: Dict[str, Dict[str, Any]] = {}
    for qid, c in cf_by_qid.items():
        if qid in qa_243 and c["pair_id"] not in drop_cf_pids_243:
            perm = perm_map[qid]
            c2 = dict(c)
            c2["original_choice"] = perm[c["original_choice"]]
            c2["counterfactual_choice"] = perm[c["counterfactual_choice"]]
            cf_243[c["pair_id"]] = c2
    return qa_243, cf_243


def load_release_meta(release_dir: Path) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, set[int]]]:
    qa_meta: Dict[str, Dict[str, Any]] = {}
    cf_meta: Dict[str, Dict[str, Any]] = {}
    ev_map: Dict[str, set[int]] = {}
    for sc_dir in sorted(p for p in release_dir.iterdir() if p.is_dir()):
        qp = sc_dir / "qa_verified.json"
        cp = sc_dir / "counterfactuals.json"
        if qp.exists():
            for q in json.loads(qp.read_text(encoding="utf-8")):
                qa_meta[q["question_id"]] = q
                ev_map[q["question_id"]] = set(q.get("evidence_sessions", []))
        if cp.exists():
            for c in json.loads(cp.read_text(encoding="utf-8")):
                cf_meta[c["pair_id"]] = c
    return qa_meta, cf_meta, ev_map


def load_merged_records(run_dirs: Sequence[Path], allow_missing: bool = False) -> Tuple[List[str], List[Dict[str, Any]]]:
    run_ids: List[str] = []
    rec_map: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    rec_src: Dict[Tuple[str, str, str], str] = {}
    for d in run_dirs:
        rp = d / "records.jsonl"
        if not rp.exists():
            if allow_missing:
                continue
            raise FileNotFoundError(f"Missing required records file: {rp}")
        run_ids.append(d.name)
        seen_in_file: set[Tuple[str, str, str]] = set()
        for line in rp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            k = (r["system_name"], r["arm"], r["question_id"])
            if k in seen_in_file:
                raise ValueError(f"Duplicate record key {k} within {rp}")
            seen_in_file.add(k)
            if k in rec_map:
                prev = rec_map[k]
                _metric_fields = (
                    "pred_choice",
                    "mcq_correct",
                    "confidence",
                    "retrieved_sessions",
                    "input_tokens",
                    "cached_tokens",
                    "output_tokens",
                    "write_tokens",
                    "latency_ms",
                    "write_latency_ms",
                    "cost_usd",
                    "delivered_images_count",
                )
                prev_sig = tuple(prev.get(f) for f in _metric_fields)
                cur_sig = tuple(r.get(f) for f in _metric_fields)
                if prev_sig != cur_sig:
                    raise ValueError(
                        f"Conflicting cross-run duplicate for {k}: {rec_src[k]} {prev_sig} vs {d.name} {cur_sig}"
                    )
            rec_map[k] = r
            rec_src[k] = d.name
    return run_ids, list(rec_map.values())


async def recover_exact_confidences_from_sqlite(
    v20_release_dir: Path,
    v21_qids: set[str],
    model_records: Dict[str, List[Dict[str, Any]]],
    router: OfflineLegacySQLiteRouter,
) -> Tuple[Dict[Tuple[str, str, str, str], float], Dict[str, Any], List[Dict[str, Any]]]:
    """Replay v2.0 prompts offline against SQLite caches to cryptographically recover fixed confidences."""
    # Preload v2.0 scenarios (exact prompts that produced the cached SQLite rows)
    scenarios_v20: Dict[str, Tuple[List[RenderedSession], Dict[str, str], Dict[str, QAItem]]] = {}
    for sc_dir in sorted(p for p in v20_release_dir.iterdir() if p.is_dir() and (p / "qa_verified.json").exists()):
        sessions = [RenderedSession.model_validate(x) for x in json.loads((sc_dir / "sessions.json").read_text(encoding="utf-8"))]
        caption_map = json.loads((sc_dir / "caption_map.json").read_text(encoding="utf-8"))
        qas = {q["question_id"]: QAItem.model_validate(q) for q in json.loads((sc_dir / "qa_verified.json").read_text(encoding="utf-8"))}
        scenarios_v20[sc_dir.name] = (sessions, caption_map, qas)

    # Map system_name prefix -> build_system arch key
    def arch_key_for_system(sys_name: str, model: str) -> Optional[str]:
        suf = f"_{model}"
        if not sys_name.endswith(suf):
            return None
        prefix = sys_name[: -len(suf)]
        mapping = {
            "full_context": "full_context",
            "caption_rag": "caption_rag",
            "rawpixel_delivery": "rawpixel_delivery",
            "visstatemem": "visstatemem",
            "visstatemem_u0b1e1": "visstatemem_no_visual",
            "visstatemem_u1b0e1": "visstatemem_no_bitemporal",
            "visstatemem_u1b1e0": "visstatemem_no_evi",
            "oracle": "oracle",
        }
        return mapping.get(prefix)

    recovered: Dict[Tuple[str, str, str, str], float] = {}  # (model, sys_name, arm, qid) -> fixed_conf
    ledger_rows: List[Dict[str, Any]] = []
    audit_stats: Dict[str, Any] = {
        "exact_sha256_matched": 0,
        "exact_sha256_conf_none_refusal": 0,
        "exact_sha256_missed": 0,
        "token_sig_matched_external": 0,
        "token_sig_matched_external_db": 0,
        "token_sig_matched_retired_fallback": 0,
        "external_sig_ambiguous": 0,
        "kept_original_external": 0,
        "flipped_1_to_02_total": 0,
        "flipped_by_system_arm": {},
    }

    for model, recs in model_records.items():
        prov = MODEL_PROVIDER_MAP.get(model)
        if not prov:
            continue
        # Group non-CF v2.1 records by (system_name, arm, scenario_id)
        grouped: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
        for r in recs:
            if r["arm"] == "counterfactual_swap" or r["question_id"] not in v21_qids:
                continue
            # Skip fresh v2.1 runs (already parsed with fixed Confidence: 1 -> 0.20!)
            if "v21" in str(r.get("run_id", "")).lower():
                continue
            grouped[(r["system_name"], r["arm"], r["scenario_id"])].append(r)

        # Replay standard architectures deterministically via build_system
        # Organize by (sys_name, scenario_id) so we only ingest each scenario once per system!
        by_sys_sc: Dict[Tuple[str, str], Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for (sn, arm, sc_id), rlist in grouped.items():
            by_sys_sc[(sn, sc_id)][arm].extend(rlist)

        for (sn, sc_id), arm_dict in sorted(by_sys_sc.items()):
            arch = arch_key_for_system(sn, model)
            if arch is not None and sc_id in scenarios_v20:
                sessions, caption_map, qas = scenarios_v20[sc_id]
                sys_obj, _ = build_system(arch, router, prov, model, ROOT)
                # Use historical v2.0 VisStateMem prompt ONLY to match cached v2.0 SQLite SHA-256 fingerprints
                if hasattr(sys_obj, "legacy_v20_prompt"):
                    sys_obj.legacy_v20_prompt = True
                sys_obj.reset(caption_map=caption_map, image_swaps=None, turn_overrides=None)
                for s in sessions:
                    await sys_obj.ingest_session(s)
                await sys_obj.finalize_ingestion()
                for arm, rlist in arm_dict.items():
                    for r in rlist:
                        qa = qas.get(r["question_id"])
                        if qa is None:
                            continue
                        prev_hits = router.hits
                        ans = await sys_obj.answer_question(qa, arm=arm, eval_open=False)
                        if router.hits > prev_hits:
                            audit_stats["exact_sha256_matched"] += 1
                            flipped = False
                            if ans.confidence is not None:
                                recovered[(model, sn, arm, r["question_id"])] = float(ans.confidence)
                                if r.get("confidence") == 1.0 and abs(float(ans.confidence) - 0.2) < 1e-6:
                                    flipped = True
                                    audit_stats["flipped_1_to_02_total"] += 1
                                    k = f"{sn}::{arm}"
                                    audit_stats["flipped_by_system_arm"][k] = audit_stats["flipped_by_system_arm"].get(k, 0) + 1
                            else:
                                audit_stats["exact_sha256_conf_none_refusal"] += 1
                            ledger_rows.append({
                                "model": model,
                                "system_name": sn,
                                "arm": arm,
                                "question_id": r["question_id"],
                                "run_id": r.get("run_id"),
                                "mode": "exact_sha256",
                                "req_hash": router.last_hit_hash,
                                "source_db": router.last_hit_db,
                                "old_confidence": r.get("confidence"),
                                "recovered_confidence": ans.confidence,
                                "flipped_1_to_02": flipped,
                            })
                        else:
                            audit_stats["exact_sha256_missed"] += 1
                            if r.get("confidence") is not None:
                                recovered[(model, sn, arm, r["question_id"])] = float(r["confidence"])
            else:
                # External baselines (`fair_mem0_*`, `dense_*`): isolate lookup to `external_eval_cache.sqlite` FIRST
                # so identical token signatures in `eval_cache.sqlite` never collide!
                for arm, rlist in arm_dict.items():
                    for r in rlist:
                        old_c = r.get("confidence")
                        if old_c is None:
                            continue
                        if old_c != 1.0:
                            recovered[(model, sn, arm, r["question_id"])] = float(old_c)
                            audit_stats["kept_original_external"] += 1
                            ledger_rows.append({
                                "model": model,
                                "system_name": sn,
                                "arm": arm,
                                "question_id": r["question_id"],
                                "run_id": r.get("run_id"),
                                "mode": "kept_non_one_external",
                                "req_hash": None,
                                "source_db": None,
                                "old_confidence": old_c,
                                "recovered_confidence": float(old_c),
                                "flipped_1_to_02": False,
                            })
                            continue
                        sig = (model, int(r["input_tokens"]), int(r["output_tokens"]), r.get("pred_choice") or "")
                        cands_h = router.ext_by_token_sig_hashes.get(sig, [])
                        from_ext_db = bool(cands_h)
                        if not cands_h:
                            cands_h = router.by_token_sig_hashes.get(sig, [])
                        elig_h = [(c, dbn, h) for c, dbn, h in cands_h if c in (0.2, 1.0)]
                        uniq = {c for c, _, _ in elig_h}
                        if len(uniq) == 1:
                            nc = float(next(iter(uniq)))
                            recovered[(model, sn, arm, r["question_id"])] = nc
                            audit_stats["token_sig_matched_external"] += 1
                            if from_ext_db:
                                audit_stats["token_sig_matched_external_db"] += 1
                            else:
                                audit_stats["token_sig_matched_retired_fallback"] += 1
                            flipped = abs(nc - 0.2) < 1e-6
                            if flipped:
                                audit_stats["flipped_1_to_02_total"] += 1
                                k = f"{sn}::{arm}"
                                audit_stats["flipped_by_system_arm"][k] = audit_stats["flipped_by_system_arm"].get(k, 0) + 1
                            ledger_rows.append({
                                "model": model,
                                "system_name": sn,
                                "arm": arm,
                                "question_id": r["question_id"],
                                "run_id": r.get("run_id"),
                                "mode": "external_token_sig" if from_ext_db else "retired_fallback_token_sig",
                                "req_hash": elig_h[0][2],
                                "source_db": elig_h[0][1],
                                "old_confidence": old_c,
                                "recovered_confidence": nc,
                                "flipped_1_to_02": flipped,
                            })
                        else:
                            if len(uniq) > 1:
                                audit_stats["external_sig_ambiguous"] += 1
                            recovered[(model, sn, arm, r["question_id"])] = float(old_c)
                            audit_stats["kept_original_external"] += 1
                            ledger_rows.append({
                                "model": model,
                                "system_name": sn,
                                "arm": arm,
                                "question_id": r["question_id"],
                                "run_id": r.get("run_id"),
                                "mode": "kept_ambiguous_or_unmatched_external",
                                "req_hash": None,
                                "source_db": None,
                                "old_confidence": old_c,
                                "recovered_confidence": float(old_c),
                                "flipped_1_to_02": False,
                            })

    return recovered, audit_stats, ledger_rows


def scenario_sign_flip_pvalue(
    recs_a: Sequence[Dict[str, Any]],
    recs_b: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Exact two-sided paired sign-flip permutation test at the independent scenario cluster level (2^S permutations)."""
    by_sc_a: Dict[str, List[bool]] = defaultdict(list)
    by_sc_b: Dict[str, List[bool]] = defaultdict(list)
    for r in recs_a:
        by_sc_a[r["scenario_id"]].append(bool(r["mcq_correct"]))
    for r in recs_b:
        by_sc_b[r["scenario_id"]].append(bool(r["mcq_correct"]))
    sids = sorted(set(by_sc_a) & set(by_sc_b))
    if not sids:
        return {"n_scenarios": 0, "mean_delta_pp": 0.0, "p_value": 1.0, "wins_a": 0, "ties": 0, "wins_b": 0}
    diffs = [
        (sum(by_sc_a[s]) / len(by_sc_a[s]) - sum(by_sc_b[s]) / len(by_sc_b[s])) * 100.0
        for s in sids
    ]
    obs = abs(float(np.mean(diffs)))
    n_sc = len(diffs)
    extreme = 0
    total = 2 ** n_sc
    for signs in itertools.product((-1.0, 1.0), repeat=n_sc):
        val = abs(sum(s * d for s, d in zip(signs, diffs)) / n_sc)
        if val >= obs - 1e-12:
            extreme += 1
    return {
        "n_scenarios": n_sc,
        "mean_delta_pp": round(float(np.mean(diffs)), 2),
        "p_value": round(extreme / float(total), 5),
        "wins_a": sum(1 for d in diffs if d > 1e-9),
        "ties": sum(1 for d in diffs if abs(d) <= 1e-9),
        "wins_b": sum(1 for d in diffs if d < -1e-9),
    }


def ratio_dict(hits: int, n: int) -> Dict[str, Any]:
    return {"hits": hits, "n": n, "rate": round(hits / n, 6) if n > 0 else None, "pct": round(hits * 100.0 / n, 2) if n > 0 else None}


def _infer_choice_order(
    recs: Sequence[Dict[str, Any]],
    versions: Dict[str, Dict[str, Dict[str, Any]]],
    *,
    choice_key: str,
    strict: bool = False,
) -> str:
    """Infer exact option-letter schema ('v21', 'v21_243', 'v20') directly from mcq_correct consistency."""
    mismatches: Dict[str, int] = {v: 0 for v in versions}
    checked: Dict[str, int] = {v: 0 for v in versions}
    for r in recs:
        item_id = r.get("question_id")
        pc = r.get("pred_choice")
        ok = bool(r.get("mcq_correct"))
        for vname, vmap in versions.items():
            meta = vmap.get(item_id)
            if not meta:
                continue
            checked[vname] += 1
            if (pc == meta.get(choice_key)) != ok:
                mismatches[vname] += 1
    best_mm = min(mismatches.values())
    cands = [v for v, mm in mismatches.items() if mm == best_mm]
    if strict and best_mm > 0:
        raise ValueError(
            f"Choice-order inference failed strict 0-mismatch check ({choice_key}): mismatches={mismatches}, checked={checked}"
        )
    if len(cands) == 1:
        return cands[0]
    run_hint = " ".join(str(r.get("run_id", "")).lower() for r in recs)
    if "qwen3" in run_hint and "v21_243" in cands:
        return "v21_243"
    if "v21" in run_hint and "v21" in cands:
        return "v21"
    for pref in ("v20", "v21_243", "v21"):
        if pref in cands:
            return pref
    return cands[0]


def _infer_is_v21_order_qa(
    recs: Sequence[Dict[str, Any]],
    v21_qa: Dict[str, Dict[str, Any]],
    v20_qa: Dict[str, Dict[str, Any]],
) -> bool:
    """Backwards-compatible binary helper: True iff records match v21 over v20 option letter order."""
    return _infer_choice_order(recs, {"v21": v21_qa, "v20": v20_qa}, choice_key="correct_choice") == "v21"


def _infer_is_v21_order_cf(
    c_list: Sequence[Dict[str, Any]],
    v21_cf: Dict[str, Dict[str, Any]],
    v20_cf: Dict[str, Dict[str, Any]],
) -> bool:
    """Backwards-compatible binary helper: True iff CF records match v21 over v20 option letter order."""
    return _infer_choice_order(c_list, {"v21": v21_cf, "v20": v20_cf}, choice_key="counterfactual_choice") == "v21"


def compute_v21_summary_for_model(
    model: str,
    recs: List[Dict[str, Any]],
    v21_qa: Dict[str, Dict[str, Any]],
    v21_cf: Dict[str, Dict[str, Any]],
    v20_qa: Dict[str, Dict[str, Any]],
    v20_cf: Dict[str, Dict[str, Any]],
    ev_map: Dict[str, set[int]],
    recovered_conf: Dict[Tuple[str, str, str, str], float],
    v21_243_qa: Optional[Dict[str, Dict[str, Any]]] = None,
    v21_243_cf: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    v21_qids = set(v21_qa.keys())
    v21_pids = set(v21_cf.keys())
    v21_qa_models: Dict[str, QAItem] = {qid: QAItem.model_validate(q) for qid, q in v21_qa.items()}

    qa_versions: Dict[str, Dict[str, Dict[str, Any]]] = {"v21": v21_qa, "v20": v20_qa}
    if v21_243_qa:
        qa_versions["v21_243"] = v21_243_qa
    cf_versions: Dict[str, Dict[str, Dict[str, Any]]] = {"v21": v21_cf, "v20": v20_cf}
    if v21_243_cf:
        cf_versions["v21_243"] = v21_243_cf

    # Filter records strictly to v2.1 unique QA & unique CFs
    main_recs = [r for r in recs if r["arm"] != "counterfactual_swap" and r["question_id"] in v21_qids]
    cf_recs = [r for r in recs if r["arm"] == "counterfactual_swap" and r["question_id"] in v21_pids]

    # Infer choice order ('v21', 'v21_243', 'v20') directly from data per (system_name, run_id)
    run_choice_ver: Dict[Tuple[str, str], str] = {}
    by_sys_run: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in main_recs:
        by_sys_run[(r["system_name"], str(r.get("run_id", "")))].append(r)
    for sr_k, sr_recs in by_sys_run.items():
        run_choice_ver[sr_k] = _infer_choice_order(sr_recs, qa_versions, choice_key="correct_choice", strict=True)

    by_ka: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in main_recs:
        by_ka[f"{r['system_name']}::{r['arm']}"].append(r)

    summary: Dict[str, Any] = {}
    ece_comparison: Dict[str, Dict[str, Any]] = {}
    retrieval_recall: Dict[str, Dict[str, Any]] = {}

    for key, sub in sorted(by_ka.items()):
        sn, arm = key.split("::", 1)
        n = len(sub)
        hits = sum(1 for r in sub if r["mcq_correct"])
        mean, lo, hi = bootstrap_ci([bool(r["mcq_correct"]) for r in sub])

        by_task: Dict[str, Any] = {}
        for t in ALL_TASKS:
            ts = [r for r in sub if r["task_type"] == t]
            by_task[t] = ratio_dict(sum(1 for r in ts if r["mcq_correct"]), len(ts))

        by_subtask: Dict[str, Any] = {}
        for st in (
            "proactive_interference_latest",
            "retroactive_interference_past",
            "experiential_threshold_transfer",
            "loftus_verbal_misinformation",
            "visual_unanswerable_abstention",
        ):
            ss = [r for r in sub if r["subtask"] == st]
            by_subtask[st] = ratio_dict(sum(1 for r in ss if r["mcq_correct"]), len(ss))

        by_horizon: Dict[str, Any] = {}
        for h in ("early", "mid", "late"):
            hs = [r for r in sub if r["horizon_bucket"] == h]
            by_horizon[h] = ratio_dict(sum(1 for r in hs if r["mcq_correct"]), len(hs))

        by_domain: Dict[str, Any] = {}
        for d in ("culinary", "repair_assembly", "crafts_daily"):
            ds = [r for r in sub if r["domain"] == d]
            by_domain[d] = ratio_dict(sum(1 for r in ds if r["mcq_correct"]), len(ds))

        # Rule-based error categories (dynamically recomputed via fixed attribute_failure_stage — never stale!)
        uses_ret = not (sn.startswith("full_context_") or sn.startswith("oracle_"))
        err_cats: Dict[str, int] = Counter(
            attribute_failure_stage(
                qa=v21_qa_models[r["question_id"]],
                mcq_correct=bool(r["mcq_correct"]),
                retrieved_sessions=r.get("retrieved_sessions") or [],
                delivered_images_count=int(r.get("delivered_images_count") or 0),
                uses_retrieval=uses_ret,
            )
            for r in sub
        )

        # Old (buggy) ECE vs Corrected SQLite ECE (exact integer-binned; raw float preserved for 0 double-rounding!)
        old_pairs = [(float(r["confidence"]), bool(r["mcq_correct"])) for r in sub if r.get("confidence") is not None]
        new_pairs = []
        for r in sub:
            fc = recovered_conf.get((model, sn, arm, r["question_id"]), r.get("confidence"))
            if fc is not None:
                new_pairs.append((float(fc), bool(r["mcq_correct"])))
        ece_old_raw = compute_ece([p[0] for p in old_pairs], [p[1] for p in old_pairs], decimals=None) if old_pairs else None
        ece_fixed_raw = compute_ece([p[0] for p in new_pairs], [p[1] for p in new_pairs], decimals=None) if new_pairs else None
        ece_old = round(ece_old_raw, 4) if ece_old_raw is not None else None
        ece_fixed = round(ece_fixed_raw, 4) if ece_fixed_raw is not None else None
        ece_comparison[key] = {
            "ece_buggy_v20": ece_old,
            "ece_fixed_v21": ece_fixed,
            "ece_fixed_v21_raw": ece_fixed_raw,
            "n_cal": len(new_pairs),
        }

        # Answerable-only & Selective Abstention F1 / FAR
        ans_sub = [r for r in sub if not v21_qa[r["question_id"]].get("is_unanswerable", False)]
        ans_hits = sum(1 for r in ans_sub if r["mcq_correct"])
        tp = fp = fn = 0
        for r in sub:
            ver = run_choice_ver.get((sn, str(r.get("run_id", ""))), "v20")
            q_ref = qa_versions[ver].get(r["question_id"], {})
            is_unans = bool(v21_qa[r["question_id"]].get("is_unanswerable", False))
            pred_c = r.get("pred_choice")
            pred_abs = is_abstention_prediction(q_ref, pred_c)
            if is_unans and pred_abs:
                tp += 1
            elif (not is_unans) and pred_abs:
                fp += 1
            elif is_unans and (not pred_abs):
                fn += 1
        prec = tp / max(1, tp + fp)
        rec_a = tp / max(1, tp + fn)
        f1_a = 2 * prec * rec_a / max(1e-9, prec + rec_a)
        far = fp / max(1, len(ans_sub))

        # 5-task macro avg from exact unrounded task fractions (zero double-rounding!) & LOSO range
        exact_task_rates = [by_task[t]["hits"] / float(by_task[t]["n"]) for t in ALL_TASKS if by_task[t]["n"] > 0]
        macro_5t = round(float(np.mean(exact_task_rates)), 6) if exact_task_rates else None
        sids = sorted({r["scenario_id"] for r in sub})
        loso_vals = [
            sum(1 for r in sub if r["scenario_id"] != ds and r["mcq_correct"])
            / max(1, sum(1 for r in sub if r["scenario_id"] != ds))
            for ds in sids
        ]

        # Retrieval Recall@k for full arm
        if arm == "full":
            r_hits = sum(
                1
                for r in sub
                if ev_map.get(r["question_id"]) and ev_map[r["question_id"]].issubset(set(r.get("retrieved_sessions") or []))
            )
            r_tot = sum(1 for r in sub if ev_map.get(r["question_id"]))
            retrieval_recall[sn] = ratio_dict(r_hits, r_tot)

        summary[key] = {
            "system_name": sn,
            "arm": arm,
            "n": n,
            "hits": hits,
            "mcq_acc": round(hits / max(1, n), 6),
            "mcq_pct": round(hits * 100.0 / max(1, n), 2),
            "mcq_ci95": [lo, hi],
            "answerable_only": ratio_dict(ans_hits, len(ans_sub)),
            "sel_abs_f1": round(f1_a, 4),
            "far": round(far, 4),
            "macro_5task": macro_5t,
            "loso_range": [round(min(loso_vals), 4), round(max(loso_vals), 4)] if loso_vals else None,
            "metamemory_ece": ece_fixed,
            "metamemory_ece_raw": ece_fixed_raw,
            "metamemory_ece_buggy_v20": ece_old,
            "by_task": by_task,
            "by_subtask": by_subtask,
            "by_horizon": by_horizon,
            "by_domain": by_domain,
            "rule_based_error_categories": dict(err_cats),
            "avg_input_tokens": round(sum(r["input_tokens"] for r in sub) / max(1, n), 1),
            "avg_cached_tokens": round(sum(r["cached_tokens"] for r in sub) / max(1, n), 1),
            "avg_delivered_images": round(sum(r["delivered_images_count"] for r in sub) / max(1, n), 2),
            "avg_write_tokens": round(sum(r.get("write_tokens", 0) for r in sub) / max(1, n), 1),
            "avg_latency_ms": round(sum(r["latency_ms"] for r in sub) / max(1, n), 1),
        }

    # Exact integer-count Paired Counterfactual stats (with CF-Subset Original Accuracy!)
    cf_by_sys: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in cf_recs:
        cf_by_sys[r["system_name"]].append(r)

    orig_by_sys: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in main_recs:
        if r["arm"] in ("full", "oracle"):
            orig_by_sys[r["system_name"]][r["question_id"]] = r

    cf_exact: Dict[str, Dict[str, Any]] = {}
    cf_pair_vectors: Dict[str, Dict[str, bool]] = {}
    for sn, c_list in sorted(cf_by_sys.items()):
        o_map = orig_by_sys.get(sn, {})
        cf_by_rid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in c_list:
            cf_by_rid[str(r.get("run_id", ""))].append(r)
        cf_rid_ver = {
            rid: (
                run_choice_ver[(sn, rid)]
                if (sn, rid) in run_choice_ver
                else _infer_choice_order(rlist, cf_versions, choice_key="counterfactual_choice", strict=True)
            )
            for rid, rlist in cf_by_rid.items()
        }
        tot_n = orig_hits = cf_hits = both_hits = stub_hits = 0
        sw_n = sw_orig = sw_both = 0
        fb_n = fb_orig = fb_both = 0
        pair_vec: Dict[str, bool] = {}
        sw_vec: List[bool] = []
        fb_vec: List[bool] = []

        for r in c_list:
            pid = r["question_id"]
            cm21 = v21_cf[pid]
            base_qid = cm21["question_id"]
            if base_qid not in o_map:
                raise KeyError(f"Missing original QA record {base_qid} for CF pair {pid} under system {sn}")
            o_rec = o_map[base_qid]
            o_ok = bool(o_rec["mcq_correct"])
            c_ok = bool(r["mcq_correct"])
            both = o_ok and c_ok
            # Stubbornness: match pred_choice against original_choice under data-inferred schema ('v21', 'v21_243', or 'v20')
            ver = cf_rid_ver.get(str(r.get("run_id", "")), "v20")
            cm_ref = cf_versions[ver][pid]
            orig_letter = cm_ref["original_choice"]
            stubborn = (r.get("pred_choice") == orig_letter)

            tot_n += 1
            orig_hits += int(o_ok)
            cf_hits += int(c_ok)
            both_hits += int(both)
            stub_hits += int(stubborn)
            pair_vec[pid] = both

            if cm21["intervention_type"] == "image_swap":
                sw_n += 1
                sw_orig += int(o_ok)
                sw_both += int(both)
                sw_vec.append(both)
            else:
                fb_n += 1
                fb_orig += int(o_ok)
                fb_both += int(both)
                fb_vec.append(both)

        if tot_n == 0:
            continue
        cf_pair_vectors[sn] = pair_vec
        cf_exact[sn] = {
            "n_pairs": tot_n,
            "orig_on_cf_hits": orig_hits,
            "orig_on_cf_acc": round(orig_hits / tot_n, 6),
            "orig_on_cf_pct": round(orig_hits * 100.0 / tot_n, 2),
            "cf_hits": cf_hits,
            "cf_acc": round(cf_hits / tot_n, 6),
            "cvc_hits": both_hits,
            "cvc": round(both_hits / tot_n, 6),
            "cvc_pct": round(both_hits * 100.0 / tot_n, 2),
            "cvc_ci95": list(bootstrap_ci(list(pair_vec.values()))),
            "vsr_hits": stub_hits,
            "vsr": round(stub_hits / tot_n, 6),
            "vsr_pct": round(stub_hits * 100.0 / tot_n, 2),
            "swap_n": sw_n,
            "swap_orig_hits": sw_orig,
            "swap_orig_pct": round(sw_orig * 100.0 / max(1, sw_n), 2),
            "swap_hits": sw_both,
            "swap_cvc": round(sw_both / max(1, sw_n), 6),
            "swap_cvc_pct": round(sw_both * 100.0 / max(1, sw_n), 2),
            "swap_ci95": list(bootstrap_ci(sw_vec)) if sw_vec else None,
            "mpfr_n": fb_n,
            "mpfr_orig_hits": fb_orig,
            "mpfr_orig_pct": round(fb_orig * 100.0 / max(1, fb_n), 2),
            "mpfr_hits": fb_both,
            "mpfr": round(fb_both / max(1, fb_n), 6),
            "mpfr_pct": round(fb_both * 100.0 / max(1, fb_n), 2),
            "mpfr_ci95": list(bootstrap_ci(fb_vec)) if fb_vec else None,
        }

    # Exact Token Savings % (VisStateMem vs FullContext)
    fc_key = f"full_context_{model}::full"
    vsm_key = f"visstatemem_{model}::full"
    token_savings_pct = None
    if fc_key in summary and vsm_key in summary and summary[fc_key]["avg_input_tokens"] > 0:
        token_savings_pct = round(
            (1.0 - summary[vsm_key]["avg_input_tokens"] / summary[fc_key]["avg_input_tokens"]) * 100.0, 2
        )

    # Item-level McNemar AND Scenario-level Sign-Flip Permutation tests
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
    significance: Dict[str, Any] = {}
    for ka, kb, name in checks:
        if ka in by_ka and kb in by_ka:
            ma = {r["question_id"]: r for r in by_ka[ka]}
            mb = {r["question_id"]: r for r in by_ka[kb]}
            qids = sorted(set(ma) & set(mb))
            if not qids:
                continue
            va = [bool(ma[q]["mcq_correct"]) for q in qids]
            vb = [bool(mb[q]["mcq_correct"]) for q in qids]
            sc_perm = scenario_sign_flip_pvalue([ma[q] for q in qids], [mb[q] for q in qids])
            significance[name] = {
                "n": len(qids),
                "delta_pp": round((sum(va) - sum(vb)) * 100.0 / len(qids), 2),
                "mcnemar_p": float(mcnemar_pvalue(va, vb)),
                "scenario_sign_flip": sc_perm,
            }

    # CF McNemar VSM vs FullContext & VSM vs Oracle item-level check
    vsm_sn = f"visstatemem_{model}"
    fc_sn = f"full_context_{model}"
    orc_sn = f"oracle_{model}"
    if vsm_sn in cf_pair_vectors and fc_sn in cf_pair_vectors:
        common = sorted(set(cf_pair_vectors[vsm_sn]) & set(cf_pair_vectors[fc_sn]))
        va = [cf_pair_vectors[vsm_sn][p] for p in common]
        vb = [cf_pair_vectors[fc_sn][p] for p in common]
        significance["vsm_vs_full_cvc"] = {
            "n_pairs": len(common),
            "delta_pp": round((sum(va) - sum(vb)) * 100.0 / max(1, len(common)), 2),
            "mcnemar_p": float(mcnemar_pvalue(va, vb)),
        }
    vsm_vs_oracle_cf = None
    if vsm_sn in cf_pair_vectors and orc_sn in cf_pair_vectors:
        common = sorted(set(cf_pair_vectors[vsm_sn]) & set(cf_pair_vectors[orc_sn]))
        vsm_vs_oracle_cf = {
            "n_pairs": len(common),
            "disagreements": sum(1 for p in common if cf_pair_vectors[vsm_sn][p] != cf_pair_vectors[orc_sn][p]),
            "vsm_only_wins": sum(1 for p in common if cf_pair_vectors[vsm_sn][p] and not cf_pair_vectors[orc_sn][p]),
            "oracle_only_wins": sum(1 for p in common if cf_pair_vectors[orc_sn][p] and not cf_pair_vectors[vsm_sn][p]),
        }

    return {
        "choice_order_versions": sorted(set(run_choice_ver.values())),
        "summary": summary,
        "cf_exact": cf_exact,
        "ece_comparison": ece_comparison,
        "retrieval_recall": retrieval_recall,
        "token_savings_vsm_vs_full_pct": token_savings_pct,
        "significance": significance,
        "vsm_vs_oracle_cf": vsm_vs_oracle_cf,
    }


def _paired_gap_signflip_pvalue(diffs: Sequence[int], n_resamples: int = 100000, seed: int = 42) -> float:
    """Two-sided item-paired sign-flip test for non-zero paired gap differences (exact binomial when <=20 nonzero or Monte Carlo)."""
    nz = [int(d) for d in diffs if d != 0]
    m = len(nz)
    if m == 0:
        return 1.0
    obs = abs(sum(nz))
    # All values in {-2, -1, 1, 2}; use exact DP over subset sums for 100% deterministic exact p-value!
    counts: Dict[int, int] = {0: 1}
    for v in nz:
        nxt: Dict[int, int] = defaultdict(int)
        for s, c in counts.items():
            nxt[s + v] += c
            nxt[s - v] += c
        counts = nxt
    total = 1 << m
    extreme = sum(c for s, c in counts.items() if abs(s) >= obs)
    return round(min(1.0, extreme / float(total)), 6)


def compute_v21_open_rrg(
    open_runs: Dict[str, List[Dict[str, Any]]],
    v21_qids: set[str],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for model, recs in open_runs.items():
        filt = [
            r
            for r in recs
            if r["question_id"] in v21_qids
            and r.get("open_judge_primary") is not None
            and r.get("open_judge_secondary") is not None
        ]
        by_ka: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in filt:
            by_ka[f"{r['system_name']}::{r['arm']}"].append(r)

        m_out: Dict[str, Any] = {"systems": {}}
        mcq_vecs: Dict[str, Dict[str, bool]] = {}
        j2_vecs: Dict[str, Dict[str, bool]] = {}
        j1_vecs: Dict[str, Dict[str, bool]] = {}
        for key, sub in sorted(by_ka.items()):
            sn, arm = key.split("::", 1)
            n = len(sub)
            mcq_h = sum(1 for r in sub if r["mcq_correct"])
            j1_h = sum(1 for r in sub if r["open_judge_primary"])
            j2_h = sum(1 for r in sub if r["open_judge_secondary"])
            evi_sub = [r for r in sub if r["task_type"] == "EVI-CF"]
            evi_j2_h = sum(1 for r in evi_sub if r["open_judge_secondary"])
            evi_j1_h = sum(1 for r in evi_sub if r["open_judge_primary"])
            kappa = cohens_kappa([bool(r["open_judge_primary"]) for r in sub], [bool(r["open_judge_secondary"]) for r in sub])
            mcq_vecs[sn] = {r["question_id"]: bool(r["mcq_correct"]) for r in sub}
            j2_vecs[sn] = {r["question_id"]: bool(r["open_judge_secondary"]) for r in sub}
            j1_vecs[sn] = {r["question_id"]: bool(r["open_judge_primary"]) for r in sub}
            m_out["systems"][key] = {
                "system_name": sn,
                "arm": arm,
                "n": n,
                "mcq": ratio_dict(mcq_h, n),
                "open_j2_primary": ratio_dict(j2_h, n),
                "open_j2_ci95": list(bootstrap_ci([bool(r["open_judge_secondary"]) for r in sub])),
                "open_j1_strict_same_rubric": ratio_dict(j1_h, n),
                "open_j1_ci95": list(bootstrap_ci([bool(r["open_judge_primary"]) for r in sub])),
                "rrg_j2_primary_pp": round((mcq_h - j2_h) * 100.0 / n, 2),
                "rrg_j1_strict_pp": round((mcq_h - j1_h) * 100.0 / n, 2),
                "evi_j2": ratio_dict(evi_j2_h, len(evi_sub)),
                "evi_j1": ratio_dict(evi_j1_h, len(evi_sub)),
                "dual_judge_kappa": kappa,
            }
        vsm_sn = f"visstatemem_{model}"
        fc_sn = f"full_context_{model}"
        if vsm_sn in j2_vecs and fc_sn in j2_vecs:
            qids = sorted(set(j2_vecs[vsm_sn]) & set(j2_vecs[fc_sn]))
            # Item-paired RRG = (MCQ - J2) gap difference: negative means VisStateMem narrows RRG relative to FullContext
            gap_diffs_j2 = [
                (int(mcq_vecs[vsm_sn][q]) - int(j2_vecs[vsm_sn][q])) - (int(mcq_vecs[fc_sn][q]) - int(j2_vecs[fc_sn][q]))
                for q in qids
            ]
            gap_diffs_j1 = [
                (int(mcq_vecs[vsm_sn][q]) - int(j1_vecs[vsm_sn][q])) - (int(mcq_vecs[fc_sn][q]) - int(j1_vecs[fc_sn][q]))
                for q in qids
            ]
            m_out["vsm_vs_full_mcnemar"] = {
                "n": len(qids),
                "j2_delta_pp": round((sum(j2_vecs[vsm_sn][q] for q in qids) - sum(j2_vecs[fc_sn][q] for q in qids)) * 100.0 / len(qids), 2),
                "j2_p": float(mcnemar_pvalue([j2_vecs[vsm_sn][q] for q in qids], [j2_vecs[fc_sn][q] for q in qids])),
                "rrg2_gap_delta_pp": round(sum(gap_diffs_j2) * 100.0 / len(qids), 2),
                "rrg2_gap_signflip_p": _paired_gap_signflip_pvalue(gap_diffs_j2),
                "j1_delta_pp": round((sum(j1_vecs[vsm_sn][q] for q in qids) - sum(j1_vecs[fc_sn][q] for q in qids)) * 100.0 / len(qids), 2),
                "j1_p": float(mcnemar_pvalue([j1_vecs[vsm_sn][q] for q in qids], [j1_vecs[fc_sn][q] for q in qids])),
                "rrg1_gap_delta_pp": round(sum(gap_diffs_j1) * 100.0 / len(qids), 2),
                "rrg1_gap_signflip_p": _paired_gap_signflip_pvalue(gap_diffs_j1),
            }
        out[model] = m_out
    return out


def compute_trivial_choice_baselines(qa_meta: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    if not qa_meta:
        return {}
    counts = Counter(q["correct_choice"] for q in qa_meta.values())
    n = len(qa_meta)
    per_task = {}
    for t in ALL_TASKS:
        tc = Counter(q["correct_choice"] for q in qa_meta.values() if q["task_type"] == t)
        per_task[t] = {k: tc.get(k, 0) for k in ("A", "B", "C", "D")}
    return {
        "n": n,
        "counts": {k: counts.get(k, 0) for k in ("A", "B", "C", "D")},
        "always_letter_pct": {k: round(counts.get(k, 0) * 100.0 / max(1, n), 2) for k in ("A", "B", "C", "D")},
        "max_always_letter_pct": round(max(counts.values()) * 100.0 / max(1, n), 2) if counts else 0.0,
        "per_task_counts": per_task,
    }


def ordered_models(models_dict: Dict[str, Any]) -> List[str]:
    known = [m for m in MODEL_DISPLAY_ORDER if m in models_dict]
    extra = [m for m in sorted(models_dict) if m not in known]
    return known + extra


# ==============================================================================
# Publication Figures (Vector PDF + 300-DPI PNG)
# ==============================================================================

def plot_all_figures(master: Dict[str, Any], out_dir: Path) -> None:
    models_data = master["models"]
    open_data = master["open_rrg"]
    models = ordered_models(models_data)
    primary_m = "gpt-4.1-mini" if "gpt-4.1-mini" in models_data else models[0]

    # Dynamic average delivered image counts for primary backbone (never stale!)
    pm_sum = models_data[primary_m]["summary"]
    fc_img = pm_sum.get(f"full_context_{primary_m}::full", {}).get("avg_delivered_images", 20.0)
    vsm_img = pm_sum.get(f"visstatemem_{primary_m}::full", {}).get("avg_delivered_images", 3.8)
    raw_img = pm_sum.get(f"rawpixel_delivery_{primary_m}::full", {}).get("avg_delivered_images", 4.1)
    orc_img = pm_sum.get(f"oracle_{primary_m}::oracle", {}).get("avg_delivered_images", 1.6)

    # Fig 1: Multi-Model 5-Arm Causal Disentanglement (compact SIGIR aspect ratio)
    x = np.arange(len(models))
    w = 0.14
    fig, ax = plt.subplots(figsize=(max(7.6, 1.55 * len(models) + 1.2), 2.55))
    arms_cfg = [
        ("Memory-Blind", "memory_blind", "full_context", "#d9d9d9", "#555555"),
        ("Text-Blind", "text_blind", "full_context", "#a6a6a6", None),
        ("Caption-Only", "caption_only", "full_context", "#6baed6", None),
        (f"FullContext ({fc_img:.1f} img)", "full", "full_context", "#2171b5", None),
        (f"VisStateMem v3 ({vsm_img:.1f} img)", "full", "visstatemem", "#e6550d", None),
        ("VisStateMem CVC", "cvc", "visstatemem", "#31a354", None),
    ]
    offsets = np.linspace(-2.5 * w, 2.5 * w, len(arms_cfg))
    for off, (lbl, arm_k, arch_k, col, ec) in zip(offsets, arms_cfg):
        vals = []
        for m in models:
            md = models_data[m]
            if arm_k == "cvc":
                vals.append(md["cf_exact"].get(f"{arch_k}_{m}", {}).get("cvc_pct", 0.0))
            else:
                vals.append(md["summary"].get(f"{arch_k}_{m}::{arm_k}", {}).get("mcq_pct", 0.0))
        bars = ax.bar(x + off, vals, w, label=lbl, color=col, edgecolor=ec or "none", linewidth=0.6)
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax.text(b.get_x() + b.get_width() / 2.0, h + 1.1, f"{h:.0f}", ha="center", va="bottom", fontsize=6.5)
    n_qa_v21 = master["n_qa_v21"]
    n_cf_v21 = master["n_cf_v21"]
    n_mpfr_v21 = master["n_cf_feedback_flip_v21"]
    ax.axhline(25.0, linestyle="--", color="#666666", linewidth=0.9, label="Random Chance (25%)")
    ax.set_ylabel("Accuracy / Paired CVC (%)")
    ax.set_title(f"Five-Arm Causal Visual Memory Disentanglement (CausalVisMem v2.1, n={n_qa_v21})")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}\n(n={models_data[m]['summary'].get(f'full_context_{m}::full', {}).get('n', 0)})" for m in models], rotation=6, fontsize=7.6)
    ax.set_ylim(0, 108)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.34), frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_multimodel_disentanglement.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig1_multimodel_disentanglement.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Correlational Acc vs CF-Subset Orig Acc vs Paired CVC vs MPFR
    md = models_data[primary_m]
    arch_order = [
        ("Mem0-Text\n(LLM)", f"fair_mem0_text_{primary_m}", "full"),
        ("CaptionRAG", f"caption_rag_{primary_m}", "full"),
        ("Mem0-Pixels\n(LLM)", f"fair_mem0_pixels_{primary_m}", "full"),
        (f"FullContext\n({fc_img:.1f} img)", f"full_context_{primary_m}", "full"),
        (f"RawPixel\n({raw_img:.1f} img)", f"rawpixel_delivery_{primary_m}", "full"),
        (f"VisStateMem v3\n({vsm_img:.1f} img)", f"visstatemem_{primary_m}", "full"),
        ("Oracle\nCeiling", f"oracle_{primary_m}", "oracle"),
    ]
    present = [(lbl, sn, arm) for lbl, sn, arm in arch_order if f"{sn}::{arm}" in md["summary"]]
    x = np.arange(len(present))
    w = 0.20
    fig, ax = plt.subplots(figsize=(7.6, 2.55))
    acc_v = [md["summary"][f"{sn}::{arm}"]["mcq_pct"] for _, sn, arm in present]
    orig_cf_v = [md["cf_exact"].get(sn, {}).get("orig_on_cf_pct", 0.0) for _, sn, _ in present]
    cvc_v = [md["cf_exact"].get(sn, {}).get("cvc_pct", 0.0) for _, sn, _ in present]
    mpfr_v = [md["cf_exact"].get(sn, {}).get("mpfr_pct", 0.0) for _, sn, _ in present]
    b1 = ax.bar(x - 1.5 * w, acc_v, w, label=f"Overall MCQ Acc (n={n_qa_v21})", color="#3182bd")
    b2 = ax.bar(x - 0.5 * w, orig_cf_v, w, label=f"CF-Subset Orig Acc (n={n_cf_v21})", color="#9ecae1")
    b3 = ax.bar(x + 0.5 * w, cvc_v, w, label=f"Paired Counterfactual CVC (n={n_cf_v21})", color="#fd8d3c")
    b4 = ax.bar(x + 1.5 * w, mpfr_v, w, label=f"EVI-CF Feedback-Flip MPFR (n={n_mpfr_v21})", color="#31a354")
    for bars in (b1, b2, b3, b4):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2.0, h + 1.1, f"{h:.0f}", ha="center", va="bottom", fontsize=6.0)
    ax.set_ylabel("Score (%)")
    ax.set_title(f"Correlational Accuracy vs. Paired Counterfactual Consistency ({primary_m}, v2.1)")
    ax.set_xticks(x)
    ax.set_xticklabels([p[0] for p in present], fontsize=7.6)
    ax.set_ylim(0, 110)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), frameon=False, ncol=2, fontsize=7.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_correlational_vs_counterfactual.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig2_correlational_vs_counterfactual.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Pareto Frontier & 3-Module Ablation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 2.65), gridspec_kw={"width_ratios": [1.15, 1.0]})
    pts = [
        ("Mem0-Text (LLM)", f"fair_mem0_text_{primary_m}", "full", "#969696", "o"),
        ("CaptionRAG", f"caption_rag_{primary_m}", "full", "#6baed6", "o"),
        ("Mem0-Pixels (LLM)", f"fair_mem0_pixels_{primary_m}", "full", "#756bb1", "D"),
        (f"FullContext ({fc_img:.1f} img)", f"full_context_{primary_m}", "full", "#2171b5", "s"),
        (f"RawPixel ({raw_img:.1f} img)", f"rawpixel_delivery_{primary_m}", "full", "#41ab5d", "^"),
        (f"VisStateMem v3 ({vsm_img:.1f} img)", f"visstatemem_{primary_m}", "full", "#e6550d", "*"),
        (f"Oracle ({orc_img:.1f} img)", f"oracle_{primary_m}", "oracle", "#238b45", "P"),
    ]
    offsets_map = {
        f"Oracle ({orc_img:.1f} img)": (-8, -15),
        f"VisStateMem v3 ({vsm_img:.1f} img)": (10, 6),
        f"RawPixel ({raw_img:.1f} img)": (10, -13),
        f"FullContext ({fc_img:.1f} img)": (-82, 8),
        "CaptionRAG": (-20, 8),
        "Mem0-Pixels (LLM)": (8, 4),
        "Mem0-Text (LLM)": (8, -5),
    }
    for lbl, sn, arm, col, mk in pts:
        key = f"{sn}::{arm}"
        if key not in md["summary"]:
            continue
        tok_k = md["summary"][key]["avg_input_tokens"] / 1000.0
        cvc = md["cf_exact"].get(sn, {}).get("cvc_pct", 0.0)
        sz = 165 if "VisStateMem" in lbl else 75
        ax1.scatter(tok_k, cvc, s=sz, color=col, marker=mk, zorder=4)
        dx, dy = offsets_map.get(lbl, (6, 4))
        ax1.annotate(lbl, (tok_k, cvc), xytext=(dx, dy), textcoords="offset points", fontsize=7.1)
    ax1.set_xlabel("Average Input Tokens per Query (K)")
    ax1.set_ylabel("Paired CVC (%)")
    ax1.set_title(f"(a) CVC vs. Token Efficiency ({primary_m}, v2.1)")
    ax1.set_ylim(20, 95)
    ax1.grid(True, linestyle=":", alpha=0.5)

    abl = [
        ("Full\nVisStateMem", f"visstatemem_{primary_m}"),
        ("w/o\nVisual Units", f"visstatemem_u0b1e1_{primary_m}"),
        ("w/o\nBi-Temporal", f"visstatemem_u1b0e1_{primary_m}"),
        ("w/o\nContrastive EVI", f"visstatemem_u1b1e0_{primary_m}"),
    ]
    pres = [(l, sn) for l, sn in abl if f"{sn}::full" in md["summary"]]
    xa = np.arange(len(pres))
    wa = 0.26
    a_acc = [md["summary"][f"{sn}::full"]["mcq_pct"] for _, sn in pres]
    a_cvc = [md["cf_exact"].get(sn, {}).get("cvc_pct", 0.0) for _, sn in pres]
    a_mpf = [md["cf_exact"].get(sn, {}).get("mpfr_pct", 0.0) for _, sn in pres]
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
    ax2.set_title(f"(b) Controlled 3-Module Ablation (v2.1, n={n_qa_v21})")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_pareto_and_ablation.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig3_pareto_and_ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 4: Recognition-Recall Gap (J2 Primary + J1 Strict-Literal Same Rubric) across BOTH gpt-4.1-mini & gpt-5.4
    open_models = [m for m in ("gpt-4.1-mini", "gpt-5.4") if m in open_data]
    if open_models:
        fig, axes = plt.subplots(1, len(open_models), figsize=(4.4 * len(open_models), 2.55), sharey=True)
        if len(open_models) == 1:
            axes = [axes]
        for ax, om in zip(axes, open_models):
            od = open_data[om]["systems"]
            order = [
                ("FullContext", f"full_context_{om}::full"),
                ("RawPixel", f"rawpixel_delivery_{om}::full"),
                ("VisStateMem", f"visstatemem_{om}::full"),
                ("Oracle", f"oracle_{om}::oracle"),
            ]
            pres_o = [(lbl, k) for lbl, k in order if k in od]
            xo = np.arange(len(pres_o))
            wo = 0.25
            mcq_v = [od[k]["mcq"]["hits"] * 100.0 / od[k]["mcq"]["n"] for _, k in pres_o]
            j2_v = [od[k]["open_j2_primary"]["hits"] * 100.0 / od[k]["open_j2_primary"]["n"] for _, k in pres_o]
            j1_v = [od[k]["open_j1_strict_same_rubric"]["hits"] * 100.0 / od[k]["open_j1_strict_same_rubric"]["n"] for _, k in pres_o]
            b1 = ax.bar(xo - wo, mcq_v, wo, label="Recognition (MCQ)", color="#2171b5")
            b2 = ax.bar(xo, j2_v, wo, label="Free Recall — J2 Primary (DeepSeek)", color="#41ab5d")
            b3 = ax.bar(xo + wo, j1_v, wo, label="Free Recall — J1 Stricter-Aggregate (Same Rubric)", color="#e6550d")
            for bars in (b1, b2, b3):
                for b in bars:
                    h = b.get_height()
                    ax.text(b.get_x() + b.get_width() / 2.0, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=6.6)
            ax.set_xticks(xo)
            ax.set_xticklabels([p[0] for p in pres_o])
            ax.set_ylim(0, 108)
            ax.set_title(f"{om} (v2.1, n={n_qa_v21})")
        axes[0].set_ylabel("Accuracy (%)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False)
        fig.suptitle("Recognition-Recall Gap (RRG): Primary Semantic Judge J2 vs. Stricter-Aggregate J1 (Same Rubric)", y=1.02, fontsize=10)
        fig.tight_layout()
        fig.savefig(out_dir / "fig4_recognition_recall_gap.pdf", bbox_inches="tight")
        fig.savefig(out_dir / "fig4_recognition_recall_gap.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # Fig 5: Rule-Based Error Categories (honest non-causal label)
    stages = [
        ("retrieval_miss", "Retrieval Miss", "#d62728"),
        ("delivery_drop", "Delivery Drop", "#ff7f0e"),
        ("stale_update_error", "DVU Update Error", "#9467bd"),
        ("visual_encoding_loss", "Visual Detail Error", "#1f77b4"),
        ("experiential_reasoning_error", "EVI-CF Error", "#e377c2"),
        ("misinformation_sycophancy", "Loftus Misinfo Error", "#8c564b"),
        ("abstention_error", "Abstention Error", "#17becf"),
    ]
    order5 = [
        ("Mem0-Text (LLM)", f"fair_mem0_text_{primary_m}::full"),
        ("CaptionRAG", f"caption_rag_{primary_m}::full"),
        ("Dense No-Hint VSM", f"dense_visstatemem_nohint_{primary_m}::full"),
        ("Mem0-Pixels (LLM)", f"fair_mem0_pixels_{primary_m}::full"),
        ("FullContext", f"full_context_{primary_m}::full"),
        ("RawPixel", f"rawpixel_delivery_{primary_m}::full"),
        ("VisStateMem v3", f"visstatemem_{primary_m}::full"),
    ]
    pres5 = [(l, k) for l, k in order5 if k in md["summary"]]
    y = np.arange(len(pres5))
    fig, ax = plt.subplots(figsize=(7.8, 3.7))
    left = np.zeros(len(pres5))
    for st_k, st_l, col in stages:
        vals = []
        for _, k in pres5:
            fd = md["summary"][k]["rule_based_error_categories"]
            tot_err = sum(c for fk, c in fd.items() if fk != "correct")
            vals.append(100.0 * fd.get(st_k, 0) / max(1, tot_err))
        arr = np.array(vals)
        ax.barh(y, arr, left=left, label=st_l, color=col, height=0.58)
        left += arr
    ax.set_yticks(y)
    ax.set_yticklabels([p[0] for p in pres5])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of Incorrect Predictions (%)")
    ax.set_title(f"Rule-Based Error Category Breakdown ({primary_m}, v2.1, n={n_qa_v21})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=4, frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_rule_based_error_categories.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig5_rule_based_error_categories.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 6: Long-Horizon Retention Curve
    horizons = ["early", "mid", "late"]
    h_labels = ["Early\n(Sessions 1–6)", "Mid\n(Sessions 7–13)", "Late\n(Sessions 14–20)"]
    series = [
        ("VisStateMem v3", f"visstatemem_{primary_m}::full", "#e6550d", "o", "-"),
        ("RawPixelDelivery", f"rawpixel_delivery_{primary_m}::full", "#31a354", "^", "-"),
        ("FullContext (20 img)", f"full_context_{primary_m}::full", "#2171b5", "s", "-"),
        ("Mem0-Pixels (LLM)", f"fair_mem0_pixels_{primary_m}::full", "#756bb1", "D", "--"),
        ("CaptionRAG", f"caption_rag_{primary_m}::full", "#6baed6", "v", "--"),
        ("Dense VSM (No-Hint)", f"dense_visstatemem_nohint_{primary_m}::full", "#d62728", "x", ":"),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    xh = np.arange(len(horizons))
    for lbl, key, col, mk, ls in series:
        if key not in md["summary"]:
            continue
        bh = md["summary"][key]["by_horizon"]
        ys = [bh[h]["pct"] or 0.0 for h in horizons]
        ax.plot(xh, ys, marker=mk, linestyle=ls, color=col, linewidth=1.8, markersize=6, label=lbl)
    ax.set_xticks(xh)
    ax.set_xticklabels(h_labels)
    ax.set_ylabel("MCQ Accuracy (%)")
    ax.set_ylim(45, 100)
    ax.set_title(f"Long-Horizon Retention Across 20-Session Lifecycles ({primary_m}, v2.1)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig6_horizon_retention.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig6_horizon_retention.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 7: SIGIR 2-Panel IR Depth (Task-Stratified No-Hint EvHit@4) & Feedback-Flip Asymmetry (App->Rej vs Rej->App)
    ir_diag = master.get("ir_behavior_diagnostics") or {}
    bm25_nh = ((ir_diag.get("bm25_ir_ranking") or {}).get("modes") or {}).get("nohint", {}).get("by_task", {})
    stored_ret = ir_diag.get("stored_evhit4_by_task") or {}
    g41_t = (stored_ret.get("gpt-4.1-mini") or {}).get("dense_rawpixel_nohint_gpt-4.1-mini", {}).get("by_task", {})
    q3r_t = (stored_ret.get("Qwen3-VL-8B-Instruct") or {}).get("dense_rawpixel_nohint_Qwen3-VL-8B-Instruct", {}).get("by_task", {})
    q3v_t = (stored_ret.get("Qwen3-VL-8B-Instruct") or {}).get("dense_visstatemem_nohint_Qwen3-VL-8B-Instruct", {}).get("by_task", {})
    flip_asym = ir_diag.get("feedback_flip_asymmetry") or {}

    if bm25_nh and g41_t and q3r_t and q3v_t and flip_asym:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 2.20), gridspec_kw={"width_ratios": [1.15, 1.0]})
        tasks_ord = ["VER", "ESB", "DVU", "EVI-CF", "CMC-ABS"]
        xt = np.arange(len(tasks_ord))
        wt = 0.20
        ir_series = [
            ("BM25 (No-Hint)", [bm25_nh[t]["evhit4_pct"] for t in tasks_ord], "#969696"),
            ("Dense Text (oai-small)", [g41_t[t]["pct"] for t in tasks_ord], "#d62728"),
            ("BGE-M3+SigLIP2 (RawPixel)", [q3r_t[t]["pct"] for t in tasks_ord], "#3182bd"),
            ("BGE-M3+SigLIP2 (VSM v3)", [q3v_t[t]["pct"] for t in tasks_ord], "#e6550d"),
        ]
        for idx, (lbl, vals, col) in enumerate(ir_series):
            bars = ax1.bar(xt + (idx - 1.5) * wt, vals, wt, label=lbl, color=col)
            for b in bars:
                h = b.get_height()
                if h >= 1:
                    ax1.text(b.get_x() + b.get_width() / 2.0, h + 1.2, f"{h:.0f}", ha="center", va="bottom", fontsize=5.8)
        ax1.set_xticks(xt)
        ax1.set_xticklabels(tasks_ord, fontsize=8)
        ax1.set_ylim(0, 102)
        ax1.set_ylabel("EvHit@4 (%)")
        ax1.set_title("(a) No-Session-Hint Retrieval EvHit@4 by Task")
        ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.31), ncol=2, frameon=False, fontsize=6.8)

        m_specs = [
            ("gpt-5.4", f"visstatemem_gpt-5.4", "gpt-5.4\n(VSM)"),
            ("gpt-4.1-mini", f"visstatemem_gpt-4.1-mini", "gpt-4.1m\n(VSM)"),
            ("gpt-5.4-mini", f"visstatemem_gpt-5.4-mini", "gpt-5.4m\n(VSM)"),
            ("Qwen3-VL-8B-Instruct", f"visstatemem_Qwen3-VL-8B-Instruct", "Qwen3-VL\n(VSM)"),
            ("Qwen3-VL-8B-Instruct", f"rawpixel_delivery_Qwen3-VL-8B-Instruct", "Qwen3-VL\n(RawPix)"),
            ("InternVL3-8B", f"visstatemem_InternVL3-8B", "InternVL3\n(VSM)"),
        ]
        pres_f = [(lbl, flip_asym[m][sn]) for m, sn, lbl in m_specs if m in flip_asym and sn in flip_asym[m]]
        xf = np.arange(len(pres_f))
        wf = 0.34
        ar_vals = [d["app_to_rej_pct"] for _, d in pres_f]
        ra_vals = [d["rej_to_app_pct"] for _, d in pres_f]
        b_ar = ax2.bar(xf - wf / 2.0, ar_vals, wf, label="App -> Rej (n=15)", color="#2171b5")
        b_ra = ax2.bar(xf + wf / 2.0, ra_vals, wf, label="Rej -> App (n=15)", color="#fd8d3c")
        for bars in (b_ar, b_ra):
            for b in bars:
                h = b.get_height()
                ax2.text(b.get_x() + b.get_width() / 2.0, h + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=6.0)
        ax2.set_xticks(xf)
        ax2.set_xticklabels([p[0] for p in pres_f], fontsize=7.0)
        ax2.set_ylim(0, 114)
        ax2.set_ylabel("Paired Flip Success (%)")
        ax2.set_title("(b) Bidirectional EVI-CF Flip Asymmetry")
        ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.31), ncol=2, frameon=False, fontsize=7.0)
        fig.tight_layout()
        fig.savefig(out_dir / "fig7_ir_and_flip_asymmetry.pdf", bbox_inches="tight")
        fig.savefig(out_dir / "fig7_ir_and_flip_asymmetry.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


# ==============================================================================
# Publication LaTeX Tables (Exact Integer Ratios — Zero Double-Rounding!)
# ==============================================================================

def _fmt_ratio(d: Optional[Dict[str, Any]]) -> str:
    if not d or d.get("n", 0) == 0:
        return "--"
    return f"{d['hits'] * 100.0 / d['n']:.1f}"


def render_v21_latex_tables(master: Dict[str, Any], out_dir: Path) -> None:
    models_data = master["models"]
    open_data = master["open_rrg"]

    # Table 1: Main Cross-Model Table (Exact Integer Counts + CF-Subset Orig Acc + Corrected ECE!)
    rows: List[str] = []
    for m in ordered_models(models_data):
        md = models_data[m]
        n_full = md["summary"].get(f"full_context_{m}::full", {}).get("n", 0)
        cf_n = md["cf_exact"].get(f"visstatemem_{m}", {}).get("n_pairs", 0)
        rows.append(f"\\multicolumn{{12}}{{l}}{{\\textit{{\\textbf{{Backbone: {m}}} ($n{{=}}{n_full}$, {cf_n} CFs)}}}} \\\\")
        arch_rows = [
            ("Memory-Blind", f"full_context_{m}", "memory_blind"),
            ("Text-Blind", f"full_context_{m}", "text_blind"),
            ("Caption-Only", f"full_context_{m}", "caption_only"),
            ("Mem0-Text (LLM)", f"fair_mem0_text_{m}", "full"),
            # Note: unmodified mem0ai_official is intentionally excluded from Table 1 (see master["mem0ai_sdk_diagnostic"])
            # because local 8B JSON extraction silently yielded empty full-arm stores on 7/9 scenarios.
            ("CaptionRAG", f"caption_rag_{m}", "full"),
            ("Mem0-Pixels (LLM)", f"fair_mem0_pixels_{m}", "full"),
            ("FullContext (20 img)", f"full_context_{m}", "full"),
            ("RawPixelDelivery", f"rawpixel_delivery_{m}", "full"),
            (r"\textbf{VisStateMem v3 (Ours)}", f"visstatemem_{m}", "full"),
            ("Oracle Retrieval (Gold Sess.)", f"oracle_{m}", "oracle"),
        ]
        for lbl, sn, arm in arch_rows:
            key = f"{sn}::{arm}"
            if key not in md["summary"]:
                continue
            e = md["summary"][key]
            bt = e["by_task"]
            cf = md["cf_exact"].get(sn) if arm in ("full", "oracle") else None
            orig_cf_s = f"{cf['orig_on_cf_hits'] * 100.0 / cf['n_pairs']:.1f}" if cf else "--"
            cvc_s = f"{cf['cvc_hits'] * 100.0 / cf['n_pairs']:.1f}" if cf else "--"
            mpf_s = f"{cf['mpfr_hits'] * 100.0 / max(1, cf['mpfr_n']):.1f}" if cf else "--"
            ece_raw = e.get("metamemory_ece_raw")
            if not isinstance(ece_raw, (int, float)):
                ece_raw = e.get("metamemory_ece")
            ece_s = f"{ece_raw:.3f}" if isinstance(ece_raw, (int, float)) else "--"
            tok_s = f"{e['avg_input_tokens'] / 1000.0:.1f}K"
            ov_s = f"{e['hits'] * 100.0 / e['n']:.1f}"
            rows.append(
                f"  {lbl} & {_fmt_ratio(bt.get('VER'))} & {_fmt_ratio(bt.get('ESB'))} & {_fmt_ratio(bt.get('DVU'))} & "
                f"{_fmt_ratio(bt.get('EVI-CF'))} & {_fmt_ratio(bt.get('CMC-ABS'))} & \\textbf{{{ov_s}}} & "
                f"{orig_cf_s} & {cvc_s} & {mpf_s} & {ece_s} & {tok_s} \\\\"
            )
        rows.append(r"\midrule")

    n_qa = master["n_qa_v21"]
    n_cf = master["n_cf_v21"]
    n_swap = master["n_cf_image_swap_v21"]
    n_flip = master["n_cf_feedback_flip_v21"]
    g31_n = models_data.get("gemini-3.1-flash-lite", {}).get("summary", {}).get("full_context_gemini-3.1-flash-lite::full", {}).get("n", 0)
    g31_cf = models_data.get("gemini-3.1-flash-lite", {}).get("cf_exact", {}).get("visstatemem_gemini-3.1-flash-lite", {}).get("n_pairs", 0)
    tab1 = "\n".join([
        r"\begin{table*}[t]",
        r"\centering\scriptsize\setlength{\tabcolsep}{3.4pt}\renewcommand{\arraystretch}{0.76}",
        f"\\caption{{Main benchmark results on deduplicated \\textsc{{CausalVisMem v2.1}} Frozen Test ($n{{=}}{n_qa}$ QA across 9 scenarios, $n{{=}}{n_cf}$ paired counterfactuals: {n_flip} \\textsc{{EVI-CF}} feedback flips + {n_swap} image swaps; \\texttt{{gemini-3.1-flash-lite}} covers 8 scenarios, $n{{=}}{g31_n}$, {g31_cf} CFs). \\textbf{{Orig$_{{CF}}$}} is original accuracy on CF pairs; \\textbf{{ECE}} uses exact integer-binned \\texttt{{Confidence:1}}$\\to 0.20$ calibration.}}",
        r"\label{tab:main_results}",
        r"\begin{tabular}{lccccccccccc}",
        r"\toprule",
        r"\textbf{Architecture / Arm} & \textbf{VER} & \textbf{ESB} & \textbf{DVU} & \textbf{EVI-CF} & \textbf{CMC-ABS} & \textbf{Overall} & \textbf{Orig$_{CF}$} & \textbf{CVC} & \textbf{MPFR} & \textbf{ECE$\downarrow$} & \textbf{Tok} \\",
        r"\midrule",
        *(rows[:-1] if rows else []),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]) + "\n"
    (out_dir / "table1_main_results.tex").write_text(tab1, encoding="utf-8")

    # Table 2: Controlled 3-Module Ablation (auto-scaled cleanly to column width!)
    abl_rows: List[str] = []
    for m in ("gpt-4.1-mini", "gpt-5.4-mini"):
        if m not in models_data:
            continue
        md = models_data[m]
        if f"visstatemem_u0b1e1_{m}::full" not in md["summary"]:
            continue
        abl_rows.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{\\textbf{{Backbone: {m}}} ($n{{=}}{n_qa}$, {n_cf} CFs)}}}} \\\\")
        for lbl, sn in [
            (r"\textbf{VisStateMem v3 (Full)}", f"visstatemem_{m}"),
            (r"\quad w/o Native Visual Units", f"visstatemem_u0b1e1_{m}"),
            (r"\quad w/o Bi-Temporal Tracking", f"visstatemem_u1b0e1_{m}"),
            (r"\quad w/o Contrastive EVI Delivery", f"visstatemem_u1b1e0_{m}"),
        ]:
            key = f"{sn}::full"
            if key not in md["summary"]:
                continue
            e = md["summary"][key]
            cf = md["cf_exact"].get(sn, {})
            bt = e["by_task"]
            abl_rows.append(
                f"  {lbl} & {e['hits']*100.0/e['n']:.1f} & {_fmt_ratio(bt['DVU'])} & {_fmt_ratio(bt['ESB'])} & "
                f"{_fmt_ratio(bt['EVI-CF'])} & {cf.get('cvc_hits',0)*100.0/max(1,cf.get('n_pairs',1)):.1f} & "
                f"{cf.get('swap_hits',0)*100.0/max(1,cf.get('swap_n',1)):.1f} & "
                f"{cf.get('mpfr_hits',0)*100.0/max(1,cf.get('mpfr_n',1)):.1f} & {e['avg_input_tokens']/1000.0:.2f}K \\\\"
            )
        abl_rows.append(r"\midrule")
    if abl_rows:
        tab2 = "\n".join([
            r"\begin{table}[t]",
            r"\centering\scriptsize\setlength{\tabcolsep}{3.0pt}\renewcommand{\arraystretch}{0.88}",
            f"\\caption{{Controlled 3-module ablation of \\textsc{{VisStateMem v3}} ($n{{=}}{n_qa}$, {n_cf} CFs).}}",
            r"\label{tab:ablation}",
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{lcccccccc}",
            r"\toprule",
            r"\textbf{Variant} & \textbf{Acc} & \textbf{DVU} & \textbf{ESB} & \textbf{EVI} & \textbf{CVC} & \textbf{Swap} & \textbf{MPFR} & \textbf{Tok} \\",
            r"\midrule",
            *abl_rows[:-1],
            r"\bottomrule",
            r"\end{tabular}",
            r"}",
            r"\end{table}",
        ]) + "\n"
        (out_dir / "table2_ablation.tex").write_text(tab2, encoding="utf-8")

    # Table 3: Open-Ended Free Recall (J2 Primary Semantic Judge + J1 Strict-Literal Same Rubric)
    rrg_rows: List[str] = []
    for m in ("gpt-4.1-mini", "gpt-5.4"):
        if m not in open_data:
            continue
        od = open_data[m]["systems"]
        rrg_rows.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{\\textbf{{Backbone: {m}}} ($n{{=}}{n_qa}$)}}}} \\\\")
        for lbl, sn, arm in [
            ("FullContext (20 img)", f"full_context_{m}", "full"),
            ("RawPixelDelivery", f"rawpixel_delivery_{m}", "full"),
            (r"\textbf{VisStateMem v3 (Ours)}", f"visstatemem_{m}", "full"),
            ("Oracle Retrieval (Gold Sess.)", f"oracle_{m}", "oracle"),
        ]:
            k = f"{sn}::{arm}"
            if k not in od:
                continue
            d = od[k]
            mcq = d["mcq"]["hits"] * 100.0 / d["mcq"]["n"]
            j2 = d["open_j2_primary"]["hits"] * 100.0 / d["open_j2_primary"]["n"]
            j1 = d["open_j1_strict_same_rubric"]["hits"] * 100.0 / d["open_j1_strict_same_rubric"]["n"]
            evi_j2 = d["evi_j2"]["hits"] * 100.0 / max(1, d["evi_j2"]["n"])
            rrg_rows.append(
                f"  {lbl} & {mcq:.1f} & \\textbf{{{j2:.1f}}} & {mcq-j2:+.1f} & {j1:.1f} & {mcq-j1:+.1f} & {evi_j2:.1f} \\\\"
            )
        rrg_rows.append(r"\midrule")
    if rrg_rows:
        tab3 = "\n".join([
            r"\begin{table}[t]",
            r"\centering\scriptsize\setlength{\tabcolsep}{3.0pt}\renewcommand{\arraystretch}{0.84}",
            f"\\caption{{Recognition--Recall Gap (\\textsc{{RRG}}, \\texttt{{v2.1}}, $n{{=}}{n_qa}$, archived dual-judge runs). Shared rubric: \\textbf{{J2}} semantic primary; \\textbf{{J1}} stricter judge.}}",
            r"\label{tab:open_rrg}",
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{lcccccc}",
            r"\toprule",
            r"\textbf{Architecture} & \textbf{MCQ} & \textbf{J2 (Prim.)} & \textbf{RRG$_2$} & \textbf{J1 (Stricter)} & \textbf{RRG$_1$} & \textbf{EVI J2} \\",
            r"\midrule",
            *rrg_rows[:-1],
            r"\bottomrule",
            r"\end{tabular}",
            r"}",
            r"\end{table}",
        ]) + "\n"
        (out_dir / "table3_open_rrg.tex").write_text(tab3, encoding="utf-8")

    # Table 4: Dense Neural Retrieval & No-Session-Hint Stress Test
    dense_rows: List[str] = []
    for m in ordered_models(models_data):
        md = models_data[m]
        if f"dense_rawpixel_{m}::full" not in md["summary"] and f"dense_visstatemem_nohint_{m}::full" not in md["summary"]:
            continue
        recalls = md["retrieval_recall"]
        dense_rows.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{\\textbf{{Backbone: {m}}} ($n{{=}}{n_qa}$, {n_cf} CFs)}}}} \\\\")
        for lbl, sn in [
            ("BM25 Hybrid + RawPixel (Standard)", f"rawpixel_delivery_{m}"),
            ("BM25 Hybrid + VisStateMem v3 (Standard)", f"visstatemem_{m}"),
            ("Dense Embed + RawPixel (Standard)", f"dense_rawpixel_{m}"),
            ("Dense Embed + VisStateMem v3 (Standard)", f"dense_visstatemem_{m}"),
            ("Dense Embed + RawPixel (No-Session-Hint)", f"dense_rawpixel_nohint_{m}"),
            ("Dense Embed + VisStateMem v3 (No-Session-Hint)", f"dense_visstatemem_nohint_{m}"),
        ]:
            key = f"{sn}::full"
            if key not in md["summary"]:
                continue
            e = md["summary"][key]
            cf = md["cf_exact"].get(sn, {})
            rk = recalls.get(sn)
            rk_s = f"{rk['hits']*100.0/rk['n']:.1f}" if rk and rk["n"] > 0 else "--"
            dense_rows.append(
                f"  {lbl} & {rk_s} & {e['hits']*100.0/e['n']:.1f} & {_fmt_ratio(e['by_task']['VER'])} & "
                f"{_fmt_ratio(e['by_task']['DVU'])} & {cf.get('cvc_hits',0)*100.0/max(1,cf.get('n_pairs',1)):.1f} & "
                f"{cf.get('swap_hits',0)*100.0/max(1,cf.get('swap_n',1)):.1f} & "
                f"{cf.get('mpfr_hits',0)*100.0/max(1,cf.get('mpfr_n',1)):.1f} \\\\"
            )
        dense_rows.append(r"\midrule")
    if dense_rows:
        has_open_dense = any(
            m not in ("gpt-4.1-mini", "gpt-5.4-mini", "gpt-5.4", "gemini-3.1-flash-lite", "gemini-3.5-flash-lite")
            and (f"dense_rawpixel_{m}::full" in models_data[m]["summary"] or f"dense_visstatemem_nohint_{m}::full" in models_data[m]["summary"])
            for m in models_data
        )
        enc_desc = (
            r"\texttt{text-embedding-3-small} for cloud API runs; \texttt{BGE-M3 + SigLIP2} for open-weight GPU runs"
            if has_open_dense
            else r"\texttt{text-embedding-3-small}"
        )
        def _evhit_pct(model_key: str, sys_key: str) -> Optional[float]:
            rk = models_data.get(model_key, {}).get("retrieval_recall", {}).get(sys_key)
            if rk and rk.get("n", 0) > 0:
                return rk["hits"] * 100.0 / rk["n"]
            return None

        g41_nr = _evhit_pct("gpt-4.1-mini", "dense_rawpixel_nohint_gpt-4.1-mini")
        q3_nr = _evhit_pct("Qwen3-VL-8B-Instruct", "dense_rawpixel_nohint_Qwen3-VL-8B-Instruct")
        g41_nv = _evhit_pct("gpt-4.1-mini", "dense_visstatemem_nohint_gpt-4.1-mini")
        q3_nv = _evhit_pct("Qwen3-VL-8B-Instruct", "dense_visstatemem_nohint_Qwen3-VL-8B-Instruct")
        if all(isinstance(v, (int, float)) for v in (g41_nr, q3_nr, g41_nv, q3_nv)):
            sig_note = (
                f" Multimodal \\texttt{{BGE-M3+SigLIP2}} lifts No-Hint \\textbf{{EvHit@4}} $+{q3_nr - g41_nr:.1f}\\,\\text{{pp}}$ (${g41_nr:.1f}\\%\\to {q3_nr:.1f}\\%$ RawPixel; ${g41_nv:.1f}\\%\\to {q3_nv:.1f}\\%$ VSM)."
            )
        else:
            sig_note = ""
        tab4 = "\n".join([
            r"\begin{table}[t]",
            r"\centering\scriptsize\setlength{\tabcolsep}{2.8pt}\renewcommand{\arraystretch}{0.84}",
            f"\\caption{{Dense retrieval ({enc_desc}) \\& \\texttt{{No-Hint}} test (\\textsc{{v2.1}}, $n{{=}}{n_qa}$).{sig_note}}}",
            r"\label{tab:dense_nohint}",
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{lccccccc}",
            r"\toprule",
            r"\textbf{Retriever + Memory Architecture} & \textbf{EvHit@4} & \textbf{Overall} & \textbf{VER} & \textbf{DVU} & \textbf{CVC} & \textbf{Swap} & \textbf{MPFR} \\",
            r"\midrule",
            *dense_rows[:-1],
            r"\bottomrule",
            r"\end{tabular}",
            r"}",
            r"\end{table}",
        ]) + "\n"
        (out_dir / "table4_dense_nohint.tex").write_text(tab4, encoding="utf-8")

    # Table 5: Unified v2.1 Cross-Protocol Calibration Bridge & Clean v2.1 Open RRG
    bridge_models = master.get("v21_unified_bridge") or {}
    open_v21 = master.get("open_rrg_v21") or {}
    b_rows: List[str] = []
    for bm in ("gpt-4.1-mini", "gemini-3.5-flash-lite"):
        if bm not in bridge_models:
            continue
        bd = bridge_models[bm]
        bs = bd["summary"]
        bcf = bd["cf_exact"]
        bod = (open_v21.get(bm) or {}).get("systems", {})
        b_rows.append(f"\\multicolumn{{10}}{{l}}{{\\textit{{\\textbf{{Backbone: {bm} (Unified v2.1)}} ($n{{=}}{n_qa}$, {n_cf} CFs)}}}} \\\\")
        b_specs = [
            ("Memory-Blind", f"full_context_{bm}", "memory_blind"),
            ("Text-Blind", f"full_context_{bm}", "text_blind"),
            ("Caption-Only", f"full_context_{bm}", "caption_only"),
            ("Mem0-Text (LLM)", f"fair_mem0_text_{bm}", "full"),
            ("CaptionRAG", f"caption_rag_{bm}", "full"),
            ("Mem0-Pixels (LLM)", f"fair_mem0_pixels_{bm}", "full"),
            ("FullContext (20 img)", f"full_context_{bm}", "full"),
            ("RawPixelDelivery", f"rawpixel_delivery_{bm}", "full"),
            (r"\textbf{VisStateMem v3 (Ours)}", f"visstatemem_{bm}", "full"),
            (r"\quad w/o Native Visual Units", f"visstatemem_u0b1e1_{bm}", "full"),
            (r"\quad w/o Bi-Temporal Tracking", f"visstatemem_u1b0e1_{bm}", "full"),
            (r"\quad w/o Contrastive EVI", f"visstatemem_u1b1e0_{bm}", "full"),
            ("Oracle Retrieval (Gold Sess.)", f"oracle_{bm}", "oracle"),
        ]
        for lbl, sn, arm in b_specs:
            key = f"{sn}::{arm}"
            if key not in bs:
                continue
            e = bs[key]
            # Fail-closed guard: never print partial/in-progress runs under an n=159 backbone header
            if int(e.get("n", 0)) != n_qa:
                continue
            cf = bcf.get(sn) if arm in ("full", "oracle") else None
            if cf and int(cf.get("n_pairs", 0)) != n_cf:
                continue
            bt = e["by_task"]
            od_item = bod.get(key)
            j2_s = f"{od_item['open_j2_primary']['hits']*100.0/od_item['open_j2_primary']['n']:.1f}" if od_item else "--"
            j1_s = f"{od_item['open_j1_strict_same_rubric']['hits']*100.0/od_item['open_j1_strict_same_rubric']['n']:.1f}" if od_item else "--"
            cvc_s = f"{cf['cvc_hits']*100.0/cf['n_pairs']:.1f}" if cf else "--"
            mpf_s = f"{cf['mpfr_hits']*100.0/max(1,cf['mpfr_n']):.1f}" if cf else "--"
            ece_s = f"{e['metamemory_ece_raw']:.3f}" if isinstance(e.get("metamemory_ece_raw"), (int, float)) else "--"
            b_rows.append(
                f"  {lbl} & \\textbf{{{e['hits']*100.0/e['n']:.1f}}} & {_fmt_ratio(bt['DVU'])} & {_fmt_ratio(bt['EVI-CF'])} & "
                f"{cvc_s} & {mpf_s} & {ece_s} & {j2_s} & {j1_s} & {e['avg_input_tokens']/1000.0:.1f}K \\\\"
            )
        b_rows.append(r"\midrule")
    if b_rows:
        tab5 = "\n".join([
            r"\begin{table}[t]",
            r"\centering\scriptsize\setlength{\tabcolsep}{2.8pt}\renewcommand{\arraystretch}{0.86}",
            f"\\caption{{Unified \\texttt{{v2.1}} cross-protocol bridge (canonical prompt, repaired S11, balanced options, \\& \\texttt{{v2.1}} nuggets; $n{{=}}{n_qa}$, {n_cf} CFs).}}",
            r"\label{tab:v21_bridge}",
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{lccccccccc}",
            r"\toprule",
            r"\textbf{Architecture (v2.1)} & \textbf{Acc} & \textbf{DVU} & \textbf{EVI} & \textbf{CVC} & \textbf{MPFR} & \textbf{ECE$\downarrow$} & \textbf{J2} & \textbf{J1} & \textbf{Tok} \\",
            r"\midrule",
            *b_rows[:-1],
            r"\bottomrule",
            r"\end{tabular}",
            r"}",
            r"\end{table}",
        ]) + "\n"
        (out_dir / "table5_v21_bridge.tex").write_text(tab5, encoding="utf-8")


def load_recovered_confidences_from_ledger(
    ledger_path: Path,
    summary_path: Path,
    model_records: Dict[str, List[Dict[str, Any]]],
    v21_qids: set[str],
) -> Tuple[Dict[Tuple[str, str, str, str], float], Dict[str, Any], List[Dict[str, Any]]]:
    """Fail-closed ledger fallback when raw SQLite API caches are absent (e.g., clean audit-ZIP or public GitHub unpack)."""
    if not ledger_path.exists():
        raise FileNotFoundError(
            f"Neither raw SQLite caches nor published ECE recovery ledger found at {ledger_path}."
        )
    ledger_rows = [json.loads(ln) for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    recovered: Dict[Tuple[str, str, str, str], float] = {}
    seen_keys: set[Tuple[str, str, str, str]] = set()
    for row in ledger_rows:
        key = (str(row["model"]), str(row["system_name"]), str(row["arm"]), str(row["question_id"]))
        if key in seen_keys:
            raise ValueError(f"Duplicate ledger key {key} in {ledger_path}")
        seen_keys.add(key)
        if row.get("recovered_confidence") is not None:
            recovered[key] = float(row["recovered_confidence"])

    # Verify every archived cloud record (v2.0) in model_records is accounted for in the ledger (fail-closed!)
    missing_cloud = 0
    for m, recs in model_records.items():
        for r in recs:
            if r.get("arm") == "counterfactual_swap" or r.get("question_id") not in v21_qids:
                continue
            if str(r.get("run_id", "")).startswith("frozen_test_v21_"):
                continue
            key = (m, str(r["system_name"]), str(r["arm"]), str(r["question_id"]))
            if key not in seen_keys:
                missing_cloud += 1
    if missing_cloud > 0:
        raise RuntimeError(
            f"Published ECE ledger {ledger_path.name} is missing {missing_cloud} archived cloud v2.1 record(s)."
        )

    if summary_path.exists():
        prev_audit = json.loads(summary_path.read_text(encoding="utf-8")).get("audit_summary", {})
        audit = dict(prev_audit)
    else:
        ext_db = sum(1 for r in ledger_rows if r.get("mode") == "external_token_sig")
        ext_ret = sum(1 for r in ledger_rows if r.get("mode") == "retired_fallback_token_sig")
        flipped_by_sa = dict(
            Counter(
                f"{r['system_name']}::{r['arm']}"
                for r in ledger_rows
                if r.get("flipped_1_to_02") is True
            )
        )
        audit = {
            "exact_sha256_matched": sum(1 for r in ledger_rows if r.get("mode") == "exact_sha256"),
            "exact_sha256_conf_none_refusal": sum(
                1 for r in ledger_rows if r.get("mode") == "exact_sha256" and r.get("recovered_confidence") is None
            ),
            "exact_sha256_missed": 0,
            "token_sig_matched_external": ext_db + ext_ret,
            "token_sig_matched_external_db": ext_db,
            "token_sig_matched_retired_fallback": ext_ret,
            "external_sig_ambiguous": 0,
            "kept_original_external": sum(
                1 for r in ledger_rows if r.get("mode") in ("kept_non_one_external", "kept_ambiguous_or_unmatched_external")
            ),
            "flipped_1_to_02_total": sum(1 for r in ledger_rows if r.get("flipped_1_to_02") is True),
            "flipped_by_system_arm": flipped_by_sa,
        }
    audit["recovery_source"] = "published_ledger_fallback"
    return recovered, audit, ledger_rows


async def async_main() -> None:
    res_root = ROOT / "results"
    out_dir = res_root / "paper_assets_v21"
    out_dir.mkdir(parents=True, exist_ok=True)

    v21_qa, v21_cf, v21_ev_map = load_release_meta(ROOT / "data" / "release_v21")
    v20_dir = ROOT / "data" / "release"
    if v20_dir.exists() and any(v20_dir.glob("*/qa_verified.json")):
        v20_qa, v20_cf, _ = load_release_meta(v20_dir)
        v21_243_qa, v21_243_cf = reconstruct_v21_243_meta(v20_dir)
    else:
        v20_qa, v20_cf = {}, {}
        v21_243_qa, v21_243_cf = dict(v21_qa), dict(v21_cf)
    print(
        f"Loaded v2.1 release: {len(v21_qa)} unique QA, {len(v21_cf)} unique CFs "
        f"(v2.1 pre-R1/R2: {len(v21_243_qa)} QA, {len(v21_243_cf)} CFs; v2.0 archive: {len(v20_qa)} QA, {len(v20_cf)} CFs)"
    )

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
        ],
        "gemini-3.5-flash-lite": [
            res_root / "frozen_test_gemini35lite_full9",
        ],
    }
    # Auto-discover any fresh BUPT GPU / Google v2.1 run directories (`frozen_test_v21_*`)!
    for d in sorted(res_root.glob("frozen_test_v21_*")):
        rp = d / "records.jsonl"
        if not rp.exists():
            continue
        first_line = next((ln for ln in rp.read_text(encoding="utf-8").splitlines() if ln.strip()), None)
        if not first_line:
            continue
        b_model = json.loads(first_line).get("backbone_model")
        if b_model:
            model_run_lists.setdefault(b_model, []).append(d)

    model_records: Dict[str, List[Dict[str, Any]]] = {}
    model_run_ids: Dict[str, List[str]] = {}
    for m, dirs in model_run_lists.items():
        if not any((d / "records.jsonl").exists() for d in dirs):
            continue
        rids, recs = load_merged_records(dirs)
        if recs:
            model_run_ids[m] = rids
            model_records[m] = recs

    open_runs: Dict[str, List[Dict[str, Any]]] = {}
    for m, dn in [
        ("gpt-4.1-mini", "frozen_test_gpt41mini_open_rrg"),
        ("gpt-5.4", "frozen_test_gpt54_open_rrg"),
    ]:
        if not (res_root / dn / "records.jsonl").exists():
            continue
        _, recs = load_merged_records([res_root / dn])
        if recs:
            open_runs[m] = recs

    # Step 1: Offline Cryptographic SHA-256 SQLite ECE Recovery (or fail-closed published-ledger fallback if caches omitted)
    dbs = [
        ROOT / "data" / "cache" / "eval_cache.sqlite",
        ROOT / "data" / "cache" / "external_eval_cache.sqlite",
        ROOT / "data" / "cache" / "gemini35_cache.sqlite",
    ]
    has_live_dbs = all(p.exists() for p in dbs) and bool(v20_qa)
    if has_live_dbs:
        offline_router = OfflineLegacySQLiteRouter(dbs)
        recovered_conf, ece_audit, ece_ledger = await recover_exact_confidences_from_sqlite(
            v20_dir, set(v21_qa.keys()), model_records, offline_router
        )
        ece_audit["recovery_source"] = "live_sqlite_sha256"
    elif (out_dir / "sqlite_ece_recovery_ledger.jsonl").exists():
        recovered_conf, ece_audit, ece_ledger = load_recovered_confidences_from_ledger(
            out_dir / "sqlite_ece_recovery_ledger.jsonl",
            out_dir / "sqlite_ece_recovery.json",
            model_records,
            set(v21_qa.keys()),
        )
    elif not any(not str(r.get("run_id", "")).startswith("frozen_test_v21_") for recs in model_records.values() for r in recs):
        recovered_conf, ece_audit, ece_ledger = {}, {"exact_sha256_matched": 0, "exact_sha256_missed": 0, "token_sig_matched_external": 0, "flipped_1_to_02_total": 0, "recovery_source": "v21_native_only"}, []
    else:
        raise FileNotFoundError(
            "Archived cloud records require either raw SQLite caches under data/cache/ or results/paper_assets_v21/sqlite_ece_recovery_ledger.jsonl."
        )
    print(
        f"Offline ECE recovery ({ece_audit.get('recovery_source')}): exact_sha256_matched={ece_audit.get('exact_sha256_matched')}, "
        f"missed={ece_audit.get('exact_sha256_missed')}, external_sig_matched={ece_audit.get('token_sig_matched_external')}, "
        f"flipped_1_to_02={ece_audit.get('flipped_1_to_02_total')}, ledger_rows={len(ece_ledger)}"
    )
    if ece_audit.get("exact_sha256_missed", 0) > 0:
        raise RuntimeError(
            f"Fail-closed ECE provenance check failed: {ece_audit['exact_sha256_missed']} core records missed exact SQLite SHA-256 recovery."
        )

    # Step 2: Recompute all exact integer-ratio v2.1 metrics + scenario-level permutation tests
    n_swap_v21 = sum(1 for c in v21_cf.values() if c.get("intervention_type") == "image_swap")
    n_flip_v21 = sum(1 for c in v21_cf.values() if c.get("intervention_type") == "feedback_flip")
    master: Dict[str, Any] = {
        "dataset_version": "CausalVisMem v2.1",
        "eval_protocol_note": (
            f"Cloud MLLM metrics on v2.1 (n={len(v21_qa)} unique QA, {len(v21_cf)} unique CFs) are zero-cost exact integer-ratio "
            "re-aggregations of frozen v2.0 records filtered to v2.1 IDs (evaluated under archived v2.0 choice order, archived v2.0 "
            "session histories, archived v2.0 open-ended nuggets for Table 3, legacy 1-line Mem0 prompt, and structured 4-rule "
            "VisStateMem prompt). Open-weight GPU evaluations (Qwen3-VL-8B-Instruct + BGE-M3 + SigLIP2 + mem0ai, and InternVL3-8B) "
            "ran under v2.1 canonical reader prompts, fixed Confidence: 1 -> 0.20 parsing, and multimodal dense retrieval on the "
            "243-QA / 74-CF balanced superset and are filtered deterministically to the final 159 QA / 44 CF v2.1 release with "
            "0-mismatch choice-order verification (matching v21_243 option letters for FAR/VSR). All new runs post-R2 use the final 159 QA / 44 CF release."
        ),
        "n_qa_v21": len(v21_qa),
        "n_cf_v21": len(v21_cf),
        "n_cf_image_swap_v21": n_swap_v21,
        "n_cf_feedback_flip_v21": n_flip_v21,
        "n_answerable_v21": sum(1 for q in v21_qa.values() if not q.get("is_unanswerable", False)),
        "n_unanswerable_v21": sum(1 for q in v21_qa.values() if q.get("is_unanswerable", False)),
        "trivial_choice_baselines": {
            "v20_archive": compute_trivial_choice_baselines(v20_qa),
            "v21_balanced": compute_trivial_choice_baselines(v21_qa),
        },
        "models": {},
        "open_rrg": compute_v21_open_rrg(open_runs, set(v21_qa.keys())),
    }

    robustness: Dict[str, Any] = {"models": {}, "open_rrg": master["open_rrg"]}
    ece_full_report: Dict[str, Any] = {
        "audit_summary": {
            **ece_audit,
            "ledger_file": "sqlite_ece_recovery_ledger.jsonl",
            "ledger_rows": len(ece_ledger),
        },
        "by_model": {},
    }

    for m in ordered_models(model_records):
        res_m = compute_v21_summary_for_model(
            m,
            model_records[m],
            v21_qa,
            v21_cf,
            v20_qa,
            v20_cf,
            v21_ev_map,
            recovered_conf,
            v21_243_qa=v21_243_qa,
            v21_243_cf=v21_243_cf,
        )
        res_m["run_ids"] = model_run_ids[m]
        master["models"][m] = res_m
        ece_full_report["by_model"][m] = res_m["ece_comparison"]
        robustness["models"][m] = {
            "token_savings_vsm_vs_full_pct": res_m["token_savings_vsm_vs_full_pct"],
            "significance": res_m["significance"],
            "vsm_vs_oracle_cf": res_m["vsm_vs_oracle_cf"],
            "retrieval_recall": res_m["retrieval_recall"],
        }

    # Step 2B: Load additive Unified-v2.1 Cross-Protocol Bridge & Clean v2.1 Open RRG (does NOT mutate archived 8,511-row ECE ledger!)
    bridge_run_specs: Dict[str, List[Path]] = {
        "gpt-4.1-mini": [
            res_root / "v21_bridge_gpt41mini_core" / "v21_bridge_gpt41mini_ret",
            res_root / "v21_bridge_gpt41mini_core" / "v21_bridge_gpt41mini_fc",
            res_root / "v21_bridge_gpt41mini_core" / "v21_bridge_gpt41mini_abl",
        ],
        "gemini-3.5-flash-lite": [
            res_root / "v21_bridge_gemini35_core" / "v21_bridge_gemini35_core",
            res_root / "v21_bridge_gemini35_abl" / "v21_bridge_gemini35_abl",
            res_root / "v21_bridge_gemini35_fc" / "v21_bridge_gemini35_fc",
            res_root / "v21_bridge_gemini35_mem0" / "v21_bridge_gemini35_mem0",
        ],
    }
    v21_bridge: Dict[str, Any] = {}
    bridge_mcq_lookup: Dict[str, Dict[Tuple[str, str, str], bool]] = {}
    for bm, bdirs in bridge_run_specs.items():
        if not any((d / "records.jsonl").exists() for d in bdirs):
            continue
        run_ids_b, b_recs = load_merged_records(bdirs, allow_missing=True)
        if not b_recs:
            continue
        res_b = compute_v21_summary_for_model(
            bm, b_recs, v21_qa, v21_cf, v20_qa, v20_cf, v21_ev_map, {},
            v21_243_qa=v21_243_qa, v21_243_cf=v21_243_cf,
        )
        res_b["run_ids"] = run_ids_b
        v21_bridge[bm] = res_b
        bridge_mcq_lookup[bm] = {(r["system_name"], r["arm"], r["question_id"]): bool(r["mcq_correct"]) for r in b_recs}
    master["v21_unified_bridge"] = v21_bridge

    open_v21_runs: Dict[str, List[Dict[str, Any]]] = {}
    for om, od_path in [
        ("gpt-4.1-mini", res_root / "v21_bridge_gpt41mini_open_rrg" / "v21_bridge_gpt41mini_open_rrg"),
        ("gemini-3.5-flash-lite", res_root / "v21_bridge_gemini35_open_rrg" / "v21_bridge_gemini35_open_rrg"),
    ]:
        if not (od_path / "records.jsonl").exists():
            continue
        _, o_recs = load_merged_records([od_path])
        lk = bridge_mcq_lookup.get(om, {})
        for r in o_recs:
            k = (r["system_name"], r["arm"], r["question_id"])
            if k in lk:
                r["mcq_correct"] = lk[k]
        if o_recs:
            open_v21_runs[om] = o_recs
    master["open_rrg_v21"] = compute_v21_open_rrg(open_v21_runs, set(v21_qa.keys()))

    # Step 2C: Pure-CPU IR ranking, Pixel-L1 control, and Flip Asymmetry diagnostics (single source of truth)
    v21_dir = ROOT / "data" / "release_v21"
    ir_diag = {
        "bm25_ir_ranking": compute_ir_ranking(v21_dir),
        "stored_evhit4_by_task": compute_stored_retrieval_by_task(v21_dir, v21_qa),
        "pixel_l1_64x64_baseline": compute_pixel_l1_baseline(v21_dir),
        "feedback_flip_asymmetry": compute_flip_asymmetry_and_vsr(v21_qa, v21_cf, mm=master),
    }
    master["ir_behavior_diagnostics"] = ir_diag
    (out_dir / "ir_behavior_diagnostics_v21.json").write_text(json.dumps(ir_diag, indent=2, ensure_ascii=False), encoding="utf-8")

    # Diagnostic audit for unmodified official mem0ai SDK (excluded from Table 1 to prevent strawman comparison)
    mem0_diag: Dict[str, Any] = {}
    for m, recs in model_records.items():
        m_full = [r for r in recs if r.get("system_name") == f"mem0ai_official_{m}" and r.get("arm") == "full" and r.get("question_id") in v21_qa]
        m_cf = [r for r in recs if r.get("system_name") == f"mem0ai_official_{m}" and r.get("arm") == "counterfactual_swap" and r.get("question_id") in v21_cf]
        if not m_full:
            continue
        by_sc_full: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in m_full:
            by_sc_full[r["scenario_id"]].append(r)
        o_map = {r["question_id"]: r for r in m_full}
        pop_scs = sorted(sc for sc, rs in by_sc_full.items() if any(r.get("retrieved_sessions") for r in rs))
        emp_scs = sorted(sc for sc, rs in by_sc_full.items() if not any(r.get("retrieved_sessions") for r in rs))
        pop_full = [r for r in m_full if r["scenario_id"] in pop_scs]
        emp_full = [r for r in m_full if r["scenario_id"] in emp_scs]
        pop_cf = [r for r in m_cf if r["scenario_id"] in pop_scs]
        pop_cvc = sum(1 for r in pop_cf if r["mcq_correct"] and o_map[v21_cf[r["question_id"]]["question_id"]]["mcq_correct"])
        per_pop: Dict[str, Any] = {}
        for sc in pop_scs:
            rs = by_sc_full[sc]
            cfs = [r for r in m_cf if r["scenario_id"] == sc]
            cvc_sc = sum(1 for r in cfs if r["mcq_correct"] and o_map[v21_cf[r["question_id"]]["question_id"]]["mcq_correct"])
            uniq_sids = sorted({sid for r in rs for sid in (r.get("retrieved_sessions") or [])})
            per_pop[sc] = {
                "n": len(rs),
                "hits": sum(1 for r in rs if r["mcq_correct"]),
                "acc_pct": round(sum(1 for r in rs if r["mcq_correct"]) * 100.0 / max(1, len(rs)), 2),
                "n_cf": len(cfs),
                "cvc_hits": cvc_sc,
                "cvc_pct": round(cvc_sc * 100.0 / max(1, len(cfs)), 2),
                "distinct_retrieved_sessions": uniq_sids,
                "n_distinct_retrieved_sessions": len(uniq_sids),
            }
        mem0_diag[m] = {
            "raw_records_total": sum(1 for r in recs if r.get("system_name") == f"mem0ai_official_{m}"),
            "v21_full_n": len(m_full),
            "v21_cf_n": len(m_cf),
            "populated_full_scenarios": pop_scs,
            "empty_full_scenarios": emp_scs,
            "populated_full_hits": sum(1 for r in pop_full if r["mcq_correct"]),
            "populated_full_n": len(pop_full),
            "populated_full_acc_pct": round(sum(1 for r in pop_full if r["mcq_correct"]) * 100.0 / max(1, len(pop_full)), 2),
            "populated_cf_n": len(pop_cf),
            "populated_cvc_hits": pop_cvc,
            "populated_cvc_pct": round(pop_cvc * 100.0 / max(1, len(pop_cf)), 2),
            "empty_full_hits": sum(1 for r in emp_full if r["mcq_correct"]),
            "empty_full_n": len(emp_full),
            "empty_full_acc_pct": round(sum(1 for r in emp_full if r["mcq_correct"]) * 100.0 / max(1, len(emp_full)), 2),
            "per_populated_scenario": per_pop,
            "excluded_from_table1_reason": (
                "Unmodified mem0ai write-time JSON extraction/update silently yielded empty full-arm stores "
                f"on {len(emp_scs)}/{len(by_sc_full)} scenarios under local {m}; excluded from Table 1 to prevent strawman comparison."
            ),
        }
    master["mem0ai_sdk_diagnostic"] = mem0_diag

    # Save JSONs & ECE recovery ledger
    (out_dir / "master_metrics_v21.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "robustness_stats_v21.json").write_text(json.dumps(robustness, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "sqlite_ece_recovery.json").write_text(json.dumps(ece_full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "sqlite_ece_recovery_ledger.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in ece_ledger) + ("\n" if ece_ledger else ""),
        encoding="utf-8",
    )

    # Render Figures & LaTeX Tables
    plot_all_figures(master, out_dir)
    render_v21_latex_tables(master, out_dir)

    # Print crisp verification summary
    print(f"\n================ CAUSALVISMEM v2.1 SUMMARY (n={len(v21_qa)}, {len(v21_cf)} CFs) ================")
    for m in ordered_models(master["models"]):
        md = master["models"][m]
        s = md["summary"]
        cf = md["cf_exact"]
        mb = s.get(f"full_context_{m}::memory_blind", {})
        fc = s.get(f"full_context_{m}::full", {})
        vsm = s.get(f"visstatemem_{m}::full", {})
        orc = s.get(f"oracle_{m}::oracle", {})
        print(
            f"[{m:22s}] n={fc.get('n',0):3d} | MemBlind={mb.get('mcq_pct',0):5.1f}% (ECE {mb.get('metamemory_ece_buggy_v20')}->{mb.get('metamemory_ece')}) "
            f"| Full={fc.get('mcq_pct',0):5.1f}% (CVC {cf.get(f'full_context_{m}',{}).get('cvc_pct',0):4.1f}%) "
            f"| VSM={vsm.get('mcq_pct',0):5.1f}% (CVC {cf.get(f'visstatemem_{m}',{}).get('cvc_pct',0):4.1f}%, MPFR {cf.get(f'visstatemem_{m}',{}).get('mpfr_pct',0):4.1f}%, TokSave={md['token_savings_vsm_vs_full_pct']}%) "
            f"| Oracle={orc.get('mcq_pct',0):5.1f}%"
        )
    print(f"\n--- Open-Ended RRG (v2.1, n={len(v21_qa)}, J2 Primary vs J1 Strict Same-Rubric) ---")
    for om, od in master["open_rrg"].items():
        for k, d in od["systems"].items():
            print(
                f"  {k:36s} | MCQ={d['mcq']['pct']:5.1f}% | J2={d['open_j2_primary']['pct']:5.1f}% (RRG2={d['rrg_j2_primary_pp']:+5.1f}pp) "
                f"| J1={d['open_j1_strict_same_rubric']['pct']:5.1f}% (RRG1={d['rrg_j1_strict_pp']:+5.1f}pp) | kappa={d['dual_judge_kappa']:.3f}"
            )
    print(f"\nAll v2.1 assets written to {out_dir}")


if __name__ == "__main__":
    asyncio.run(async_main())
