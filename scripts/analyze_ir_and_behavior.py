"""Zero-API-Cost IR Ranking, Pixel-L1 Baseline, and Behavioral Counterfactual Diagnostics (CausalVisMem v2.1).

Pure CPU computation over `data/release_v21/` and frozen benchmark record files:
  1. Reproduces `HybridSessionRetriever` (BM25 + explicit Session boost) in rank-preserving mode to compute
     exact `Hit@1`, `Rec@4`, `EvHit@4`, `MRR`, and `nDCG@4` for Standard vs. No-Session-Hint queries,
     plus per-task `EvHit@4` across stored `text-embedding-3-small` and `BGE-M3 + SigLIP2` dense runs.
  2. Evaluates a deterministic 64x64 RGB pixel-L1 nearest-reference baseline across `EVI-CF` Original (30),
     `feedback_flip` (30 resolved sessions), and `image_swap` sensitivity.
  3. Quantifies directional `feedback_flip` asymmetry (`App->Rej` vs. `Rej->App`, 15 each), split `VSR`
     (`image_swap` vs. `feedback_flip`), and unmodified `mem0ai` write-vs-retrieval failure traces.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval_harness import is_abstention_choice_text
from src.external_baselines import mask_explicit_session_hints
from src.memory_agents import VisStateMemAgent, _apply_swap, _format_sessions_consistent, _overrides_to_map, _resolve_session_turns, _tokenize_bm25
from src.schemas import CounterfactualPair, QAItem, RenderedSession, TurnOverride

TASKS = ("VER", "ESB", "DVU", "EVI-CF", "CMC-ABS")


def bm25_ranked_sessions(
    sessions: List[RenderedSession],
    caption_map: Dict[str, str],
    query: str,
    use_explicit_boost: bool = True,
    k1: float = 1.5,
    b: float = 0.75,
) -> List[int]:
    """Compute exact HybridSessionRetriever BM25 relevance ranking without sorting top-k by session ID."""
    docs: List[Tuple[int, List[str]]] = []
    df: Dict[str, int] = {}
    tot_len = 0
    for s in sessions:
        txt = _format_sessions_consistent([s], caption_map=caption_map, all_sessions=sessions)
        toks = _tokenize_bm25(txt)
        docs.append((s.session_id, toks))
        tot_len += len(toks)
        for t in set(toks):
            df[t] = df.get(t, 0) + 1
    avgdl = max(1.0, tot_len / float(max(1, len(docs))))
    q_toks = _tokenize_bm25(query)
    explicit_sids = {int(m) for m in re.findall(r"session\s+(\d+)", query.lower())} if use_explicit_boost else set()
    n_docs = len(docs)
    scored: List[Tuple[float, int]] = []
    for sid, d_toks in docs:
        tf: Dict[str, int] = {}
        for t in d_toks:
            tf[t] = tf.get(t, 0) + 1
        dl = len(d_toks)
        score = 0.0
        for qt in q_toks:
            if qt not in tf:
                continue
            df_val = df.get(qt, 0)
            idf = math.log(1.0 + (n_docs - df_val + 0.5) / (df_val + 0.5))
            num = tf[qt] * (k1 + 1.0)
            den = tf[qt] + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * (num / den)
        if sid in explicit_sids:
            score += 10.0
        scored.append((score, sid))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [sid for _, sid in scored]


def ndcg_at_k(ranked: List[int], rel_set: set[int], k: int = 4) -> float:
    """Normalized discounted cumulative gain at cutoff k with binary session relevance."""
    if not rel_set:
        return 0.0
    dcg = sum(1.0 / math.log2(rank + 2) for rank, sid in enumerate(ranked[:k]) if sid in rel_set)
    idcg = sum(1.0 / math.log2(rank + 2) for rank in range(min(k, len(rel_set))))
    return dcg / idcg if idcg > 0 else 0.0


def mrr_all(ranked: List[int], rel_set: set[int]) -> float:
    """Reciprocal rank of the highest-ranked relevant evidence session."""
    for rank, sid in enumerate(ranked):
        if sid in rel_set:
            return 1.0 / float(rank + 1)
    return 0.0


def load_rgb_64(rel_path: str) -> np.ndarray:
    """Load an image resized to 64x64 float32 OpenCV BGR normalized to [0, 1] (symmetric L1 is channel-order invariant)."""
    arr = cv2.imread(str(ROOT / rel_path))
    if arr is None:
        raise FileNotFoundError(f"Missing image: {rel_path}")
    arr = cv2.resize(arr, (64, 64), interpolation=cv2.INTER_AREA)
    return arr.astype(np.float32) / 255.0


def infer_img_verdict(resolved_turns: List[Tuple[Any, str]], upload_idx: int) -> Optional[str]:
    """Classify uploaded photo turn verdict via shared v2.1 VisStateMemAgent tagger (no assistant-turn leakage)."""
    tag = VisStateMemAgent.classify_upload_feedback_tag(resolved_turns, upload_idx, legacy_v20=False)
    if tag == "APPROVED_BENCHMARK":
        return "Approved"
    if tag == "REJECTED_STATE":
        return "Flagged"
    return None


def compute_ir_ranking(rel_dir: Path) -> Dict[str, Any]:
    """Compute pure-CPU Standard vs. No-Session-Hint BM25 ranking metrics across CausalVisMem v2.1."""
    rows: List[Dict[str, Any]] = []
    for sc_dir in sorted(p for p in rel_dir.iterdir() if p.is_dir()):
        sessions = [RenderedSession.model_validate(x) for x in json.loads((sc_dir / "sessions.json").read_text(encoding="utf-8"))]
        cmap = json.loads((sc_dir / "caption_map.json").read_text(encoding="utf-8"))
        qas = [QAItem.model_validate(x) for x in json.loads((sc_dir / "qa_verified.json").read_text(encoding="utf-8"))]
        for q in qas:
            ev = set(q.evidence_sessions or [])
            r_std = bm25_ranked_sessions(sessions, cmap, q.question, use_explicit_boost=True)
            r_nh = bm25_ranked_sessions(sessions, cmap, mask_explicit_session_hints(q.question), use_explicit_boost=False)
            rows.append({
                "qid": q.question_id,
                "task": q.task_type,
                "is_unanswerable": bool(q.is_unanswerable),
                "std": {
                    "hit1": int(r_std[0] in ev),
                    "evhit4": int(ev.issubset(set(r_std[:4]))),
                    "rec4": len(ev & set(r_std[:4])) / float(max(1, len(ev))),
                    "mrr": mrr_all(r_std, ev),
                    "ndcg4": ndcg_at_k(r_std, ev, 4),
                },
                "nohint": {
                    "hit1": int(r_nh[0] in ev),
                    "evhit4": int(ev.issubset(set(r_nh[:4]))),
                    "rec4": len(ev & set(r_nh[:4])) / float(max(1, len(ev))),
                    "mrr": mrr_all(r_nh, ev),
                    "ndcg4": ndcg_at_k(r_nh, ev, 4),
                },
            })

    out: Dict[str, Any] = {"n": len(rows), "modes": {}}
    for mode in ("std", "nohint"):
        n = len(rows)
        by_t: Dict[str, Any] = {}
        for t in TASKS:
            sub = [r for r in rows if r["task"] == t]
            by_t[t] = {
                "n": len(sub),
                "evhit4_hits": sum(r[mode]["evhit4"] for r in sub),
                "evhit4_pct": round(100.0 * sum(r[mode]["evhit4"] for r in sub) / max(1, len(sub)), 2),
                "mrr": round(sum(r[mode]["mrr"] for r in sub) / max(1, len(sub)), 4),
                "ndcg4": round(sum(r[mode]["ndcg4"] for r in sub) / max(1, len(sub)), 4),
            }
        out["modes"][mode] = {
            "evhit4_hits": sum(r[mode]["evhit4"] for r in rows),
            "evhit4_pct": round(100.0 * sum(r[mode]["evhit4"] for r in rows) / n, 2),
            "hit1_pct": round(100.0 * sum(r[mode]["hit1"] for r in rows) / n, 2),
            "rec4_pct": round(100.0 * sum(r[mode]["rec4"] for r in rows) / n, 2),
            "mrr": round(sum(r[mode]["mrr"] for r in rows) / n, 4),
            "ndcg4": round(sum(r[mode]["ndcg4"] for r in rows) / n, 4),
            "by_task": by_t,
        }
    return out


def compute_stored_retrieval_by_task(rel_dir: Path, qa_meta: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Break down stored EvHit@4 by task across cloud text-dense and open multimodal BGE-M3 + SigLIP2 runs."""
    run_sets = {
        "gpt-4.1-mini": ["results/frozen_test_gpt41mini_full10", "results/frozen_test_gpt41mini_external6"],
        "Qwen3-VL-8B-Instruct": ["results/frozen_test_v21_Qwen3-VL-8B-Instruct_core5", "results/frozen_test_v21_Qwen3-VL-8B-Instruct_external"],
    }
    out: Dict[str, Any] = {}
    for m, dirs in run_sets.items():
        recs: List[Dict[str, Any]] = []
        for d in dirs:
            rp = ROOT / d / "records.jsonl"
            if rp.exists():
                recs.extend(json.loads(ln) for ln in rp.read_text(encoding="utf-8").splitlines() if ln.strip())
        by_s: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in recs:
            if r["arm"] == "full" and r["question_id"] in qa_meta:
                by_s[r["system_name"]].append(r)
        out[m] = {}
        for sn in sorted(by_s):
            if not any(tok in sn for tok in ("rawpixel", "visstatemem")) or "_u" in sn:
                continue
            rs = by_s[sn]
            hits = sum(1 for r in rs if set(qa_meta[r["question_id"]]["evidence_sessions"]).issubset(set(r.get("retrieved_sessions") or [])))
            rec4 = sum(
                len(set(qa_meta[r["question_id"]]["evidence_sessions"]) & set(r.get("retrieved_sessions") or []))
                / float(max(1, len(qa_meta[r["question_id"]]["evidence_sessions"])))
                for r in rs
            )
            bt = {}
            for t in TASKS:
                ts = [r for r in rs if qa_meta[r["question_id"]]["task_type"] == t]
                th = sum(1 for r in ts if set(qa_meta[r["question_id"]]["evidence_sessions"]).issubset(set(r.get("retrieved_sessions") or [])))
                tr = sum(
                    len(set(qa_meta[r["question_id"]]["evidence_sessions"]) & set(r.get("retrieved_sessions") or []))
                    / float(max(1, len(qa_meta[r["question_id"]]["evidence_sessions"])))
                    for r in ts
                )
                bt[t] = {
                    "hits": th,
                    "n": len(ts),
                    "pct": round(100.0 * th / max(1, len(ts)), 2),
                    "rec4_pct": round(100.0 * tr / max(1, len(ts)), 2),
                }
            out[m][sn] = {
                "hits": hits,
                "n": len(rs),
                "pct": round(100.0 * hits / max(1, len(rs)), 2),
                "rec4_pct": round(100.0 * rec4 / max(1, len(rs)), 2),
                "by_task": bt,
            }
    return out


def _run_pixel_l1_variant(rel_dir: Path, scope_to_ev_sessions: bool) -> Dict[str, Any]:
    """Evaluate 64x64 pixel-L1 nearest-labeled-frame baseline over all labeled sessions or evidence sessions."""
    img_cache: Dict[str, np.ndarray] = {}

    def get_img(rel: str) -> np.ndarray:
        if rel not in img_cache:
            img_cache[rel] = load_rgb_64(rel)
        return img_cache[rel]

    orig_hits = flip_hits = both_hits = 0
    misses_orig: List[str] = []
    misses_flip: List[str] = []
    n_evi = 0
    for sc_dir in sorted(p for p in rel_dir.iterdir() if p.is_dir()):
        sessions = [RenderedSession.model_validate(x) for x in json.loads((sc_dir / "sessions.json").read_text(encoding="utf-8"))]
        qas = [QAItem.model_validate(x) for x in json.loads((sc_dir / "qa_verified.json").read_text(encoding="utf-8"))]
        cfs = {c.question_id: c for c in [CounterfactualPair.model_validate(x) for x in json.loads((sc_dir / "counterfactuals.json").read_text(encoding="utf-8"))]}
        for q in qas:
            if q.task_type != "EVI-CF" or not q.query_image_rel or q.question_id not in cfs:
                continue
            n_evi += 1
            cf = cfs[q.question_id]
            q_vec = get_img(q.query_image_rel)
            orig_gold = "Approved" if "approv" in (cf.original_gold_answer or "").lower() else "Flagged"
            cf_gold = "Approved" if "approv" in (cf.counterfactual_gold_answer or "").lower() else "Flagged"
            ev_set = set(q.evidence_sessions or [])

            def pred_verdict(t_overrides: Optional[Dict[Tuple[int, str], str]] = None) -> str:
                cands: List[Tuple[float, str]] = []
                for s in sessions:
                    if scope_to_ev_sessions and s.session_id not in ev_set:
                        continue
                    rturns = _resolve_session_turns(s, t_overrides, all_sessions=sessions)
                    for idx, (t, _) in enumerate(rturns):
                        if t.share_image and t.image_rel:
                            v_lbl = infer_img_verdict(rturns, idx)
                            if v_lbl is None:
                                continue
                            dist = float(np.mean(np.abs(q_vec - get_img(t.image_rel))))
                            cands.append((dist, v_lbl))
                cands.sort(key=lambda x: x[0])
                return cands[0][1]

            p_orig = pred_verdict(None)
            ov_map = _overrides_to_map(cf.turn_overrides)
            p_flip = pred_verdict(ov_map)
            o_ok = p_orig == orig_gold
            f_ok = p_flip == cf_gold
            orig_hits += int(o_ok)
            flip_hits += int(f_ok)
            both_hits += int(o_ok and f_ok)
            if not o_ok:
                misses_orig.append(q.question_id)
            if not f_ok:
                misses_flip.append(q.question_id)

    return {
        "n_evi_cf": n_evi,
        "orig_hits": orig_hits,
        "orig_pct": round(100.0 * orig_hits / max(1, n_evi), 2),
        "flip_hits": flip_hits,
        "flip_pct": round(100.0 * flip_hits / max(1, n_evi), 2),
        "mpfr_hits": both_hits,
        "mpfr_pct": round(100.0 * both_hits / max(1, n_evi), 2),
        "misses_orig": misses_orig,
        "misses_flip": misses_flip,
    }


def compute_pixel_l1_baseline(rel_dir: Path) -> Dict[str, Any]:
    """Evaluate 64x64 pixel-L1 baseline on both unrestricted labeled sessions and ev_sessions-scoped pools."""
    unrestricted = _run_pixel_l1_variant(rel_dir, scope_to_ev_sessions=False)
    ev_scoped = _run_pixel_l1_variant(rel_dir, scope_to_ev_sessions=True)
    return {
        **unrestricted,
        "ev_sessions_scoped": ev_scoped,
    }


def compute_flip_asymmetry_and_vsr(
    qa_meta: Dict[str, Dict[str, Any]],
    cf_meta: Dict[str, Dict[str, Any]],
    mm: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute App->Rej vs Rej->App asymmetry and Swap vs Flip stubbornness across stored models."""
    dir_map: Dict[str, str] = {}
    for pid, cm in cf_meta.items():
        if cm["intervention_type"] == "feedback_flip":
            dir_map[pid] = "App->Rej" if "approv" in (cm.get("original_gold_answer") or "").lower() else "Rej->App"

    if mm is None:
        mm_p = ROOT / "results" / "paper_assets_v21" / "master_metrics_v21.json"
        mm = json.loads(mm_p.read_text(encoding="utf-8")) if mm_p.exists() else {"models": {}}
    model_dirs = {
        "gpt-4.1-mini": ["results/frozen_test_gpt41mini_full10"],
        "gpt-5.4-mini": ["results/frozen_test_gpt54mini_full6", "results/frozen_test_gpt54mini_symmetry"],
        "gpt-5.4": ["results/frozen_test_gpt54_frontier5"],
        "gemini-3.5-flash-lite": ["results/frozen_test_gemini35lite_full9"],
        "Qwen3-VL-8B-Instruct": ["results/frozen_test_v21_Qwen3-VL-8B-Instruct_core5"],
        "InternVL3-8B": ["results/frozen_test_v21_InternVL3-8B_core5"],
    }
    out: Dict[str, Any] = {}
    for m, dirs in model_dirs.items():
        recs: List[Dict[str, Any]] = []
        for d in dirs:
            rp = ROOT / d / "records.jsonl"
            if rp.exists():
                recs.extend(json.loads(ln) for ln in rp.read_text(encoding="utf-8").splitlines() if ln.strip())
        orig_map = {(r["system_name"], r["question_id"]): r for r in recs if r["arm"] in ("full", "oracle") and r["question_id"] in qa_meta}
        cf_map = {(r["system_name"], r["question_id"]): r for r in recs if r["arm"] == "counterfactual_swap" and r["question_id"] in cf_meta}
        out[m] = {}
        for sn in sorted({s for s, _ in cf_map}):
            if not any(sn.startswith(p) for p in ("full_context_", "rawpixel_delivery_", "visstatemem_", "oracle_")) or "_u" in sn:
                continue
            ar_b = ar_n = ra_b = ra_n = ra_rej = ar_app = 0
            for pid, cm in cf_meta.items():
                if (sn, pid) not in cf_map or cm["intervention_type"] != "feedback_flip":
                    continue
                cr = cf_map[(sn, pid)]
                or_ = orig_map[(sn, cm["question_id"])]
                o_ok, c_ok = bool(or_["mcq_correct"]), bool(cr["mcq_correct"])
                if dir_map[pid] == "App->Rej":
                    ar_n += 1
                    ar_b += int(o_ok and c_ok)
                    if o_ok and not c_ok and cr.get("pred_choice") == or_.get("pred_choice"):
                        ar_app += 1
                else:
                    ra_n += 1
                    ra_b += int(o_ok and c_ok)
                    if o_ok and not c_ok and cr.get("pred_choice") == or_.get("pred_choice"):
                        ra_rej += 1
            cf_e = mm["models"].get(m, {}).get("cf_exact", {}).get(sn, {})
            out[m][sn] = {
                "app_to_rej_both": ar_b,
                "app_to_rej_n": ar_n,
                "app_to_rej_pct": round(100.0 * ar_b / max(1, ar_n), 2),
                "app_to_rej_orig_only": ar_app,
                "rej_to_app_both": ra_b,
                "rej_to_app_n": ra_n,
                "rej_to_app_pct": round(100.0 * ra_b / max(1, ra_n), 2),
                "rej_to_app_always_rej_err": ra_rej,
                "overall_vsr_pct": cf_e.get("vsr_pct"),
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute pure-CPU IR ranking and counterfactual asymmetry diagnostics.")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "paper_assets_v21" / "ir_behavior_diagnostics_v21.json",
        help="Destination JSON path.",
    )
    args = parser.parse_args()
    rel_dir = ROOT / "data" / "release_v21"
    qa_meta: Dict[str, Dict[str, Any]] = {}
    cf_meta: Dict[str, Dict[str, Any]] = {}
    for sc_dir in sorted(p for p in rel_dir.iterdir() if p.is_dir()):
        for q in json.loads((sc_dir / "qa_verified.json").read_text(encoding="utf-8")):
            qa_meta[q["question_id"]] = q
        for c in json.loads((sc_dir / "counterfactuals.json").read_text(encoding="utf-8")):
            cf_meta[c["pair_id"]] = c

    res = {
        "bm25_ir_ranking": compute_ir_ranking(rel_dir),
        "stored_evhit4_by_task": compute_stored_retrieval_by_task(rel_dir, qa_meta),
        "pixel_l1_64x64_baseline": compute_pixel_l1_baseline(rel_dir),
        "feedback_flip_asymmetry": compute_flip_asymmetry_and_vsr(qa_meta, cf_meta),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote IR & behavioral diagnostics -> {args.out}")
    for mode in ("std", "nohint"):
        m = res["bm25_ir_ranking"]["modes"][mode]
        print(f"  BM25[{mode:6s}]: EvHit@4={m['evhit4_pct']}% Hit@1={m['hit1_pct']}% Rec@4={m['rec4_pct']}% MRR={m['mrr']} nDCG@4={m['ndcg4']}")


if __name__ == "__main__":
    main()
