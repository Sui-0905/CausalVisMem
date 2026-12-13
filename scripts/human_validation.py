"""True Zero-Gold, Opaque-ID, Freshly-Permuted Two-Stage Bilingual (ZH/EN) Human Validation Workbenches & Hardened IAA Scorer (CausalVisMem v2.1).

Eliminates ALL validation, leakage, tampering, and order-sensitivity threats for SIGIR 2027 Resources Track:
  1. Built strictly from the purified `data/release_v21/` (`159` unique QA, `44` unique CFs:
     `14` photo-verified image_swap + `30` polarity-resolved feedback_flip).
  2. STRICT ZERO CROSS-FILE QUESTION-ID OVERLAP:
       - `100-QA` workbench samples `100` items strictly from the `115` Non-CF QAs via Unique-Frame-First
         Stratified Selection (ZERO question-ID overlap with the `44-CF` workbench).
       - `44-CF` workbench exports ALL `44` unique CF pairs (`30` feedback_flip + `14` image_swap),
         combined coverage `144 / 159 (90.6%)` across all 5 tasks with `0` duplicate canonical question IDs.
  3. OPAQUE ASSIGNMENT IDs + FRESH PER-ITEM OPTION PERMUTATION + COORDINATOR KEY SEPARATION:
       - Stage-1 Blind HTML, Blind Pack JSON, and Chinese Companion HTML expose ONLY opaque IDs
         (`QA-001`..`QA-100`, `CF-001`..`CF-044`) and opaque frame slots (`IMG-01`..), ZERO canonical
         `question_id` / `pair_id` / `scenario_id`, ZERO semantic frame filenames,
         ZERO `_cmcabs_` / `_ver_` / `_dvu_` / `_esb_` / `_evicf_` task substrings, ZERO gold labels,
         ZERO `task_type` / `subtask`, and ZERO answer-distribution quotas.
       - Every item's A/B/C/D options are independently permuted with OS CSPRNG (`secrets.SystemRandom()`
         by default; `perm_mode="per_item_csprng"`, `perm_seed=null`), breaking ALL deterministic public-recipe key recovery.
       - Canonical ID mappings, permutations, and display gold keys are stored ONLY in coordinator-held key files
         (`coordinator_key_100qa_v21.json`, `coordinator_key_cf_v21.json`), bound cryptographically via
         `assignment_sha256`.
  4. TAMPER-RESISTANT TWO-STAGE WORKFLOW:
       - Stage 1 (Annotator Blind HTML): annotators lock blind answers and submit `<id>_<hash>_v21_*_stage1_blind.json`
         to the coordinator BEFORE receiving Stage-2 Audit HTML.
       - Stage 2 (Coordinator-Held Audit HTML): validates `assignment_sha256`, `blind_id`, and CF `intervention_type`;
         REFUSES to overwrite or unlock any already-locked blind answer for the same annotator after gold reveal.
  5. HARDENED FAIL-CLOSED SCORER (`score`, `score-combined`):
       - Exact Stage-2 workbench whitelist (`causalvismem_v21_100qa`, `causalvismem_v21_cf`).
       - Strict typed validation: explicit boolean `revealed`, strict `bool | None` audit votes (rejects `"false"`),
         validated choice tokens, zero duplicate or bogus IDs.
       - Validates against Coordinator Key (for blinded exports) or release directory (for legacy canonical exports),
         recomputes `blind_correct` / `blind_paired_cvc` / `approved` from locked blind choices + key + boolean votes,
         and supports mandatory cross-checking against retained original Stage-1 exports (`--stage1`).
       - Omits order-dependent pooled two-column Cohen's kappa for `distinct_rater_pools` while reporting per-pool
         Cohen's kappa plus order-invariant pooled `raw_agreement`, `mean_rate`, `joint_approval_rate`, and `gwets_ac1`.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import hashlib
import html
import json
import random
import re
import secrets
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.memory_agents import _resolve_session_turns  # noqa: E402
from src.schemas import RenderedSession  # noqa: E402

DEFAULT_RELEASE_DIR = ROOT / "data" / "release_v21"
DEFAULT_HV_DIR = ROOT / "results" / "human_validation_v21"

VALID_STAGE2_WORKBENCHES = {"causalvismem_v21_100qa", "causalvismem_v21_cf"}
VALID_STAGE1_WORKBENCHES = {"causalvismem_v21_100qa_stage1_blind", "causalvismem_v21_cf_stage1_blind"}
VALID_CHOICES = {"A", "B", "C", "D", "UNSURE"}
LETTERS = ("A", "B", "C", "D")


# ==============================================================================
# Statistical IAA Functions
# ==============================================================================

def gwets_ac1(v1: List[bool], v2: List[bool]) -> float:
    """Compute Gwet's AC1 (well-defined under single-category unanimity and order-invariant)."""
    n = len(v1)
    if n == 0:
        return 0.0
    po = sum(1 for a, b in zip(v1, v2) if a == b) / n
    pi = (sum(1 for a in v1 if a) + sum(1 for b in v2 if b)) / (2.0 * n)
    pe = 2.0 * pi * (1.0 - pi)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def binary_cohens_kappa(v1: List[bool], v2: List[bool]) -> Optional[float]:
    """Compute binary Cohen's kappa; returns None when undefined (pe == 1.0 under single-category unanimity)."""
    n = len(v1)
    if n == 0 or len(v2) != n:
        return None
    po = sum(1 for a, b in zip(v1, v2) if a == b) / n
    p1_yes = sum(1 for a in v1 if a) / n
    p2_yes = sum(1 for b in v2 if b) / n
    pe = p1_yes * p2_yes + (1.0 - p1_yes) * (1.0 - p2_yes)
    if abs(1.0 - pe) < 1e-12:
        return None
    return (po - pe) / (1.0 - pe)


def multiclass_cohens_kappa(v1: List[str], v2: List[str]) -> Optional[float]:
    """Compute unweighted multi-class Cohen's kappa; returns None when undefined (pe == 1.0)."""
    n = len(v1)
    if n == 0 or len(v2) != n:
        return None
    po = sum(1 for a, b in zip(v1, v2) if a == b) / n
    c1 = Counter(v1)
    c2 = Counter(v2)
    labels = set(c1.keys()) | set(c2.keys())
    pe = sum((c1[k] / n) * (c2[k] / n) for k in labels)
    if abs(1.0 - pe) < 1e-12:
        return None
    return (po - pe) / (1.0 - pe)


# ==============================================================================
# Media, Dialogue, Blind Assignment & Permutation Helpers
# ==============================================================================

def _img_data_uri(rel_path: str) -> str:
    p = ROOT / rel_path
    if not p.exists():
        return ""
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _build_neutral_frame_labels(
    ev_sessions_data: List[Dict[str, Any]],
) -> Tuple[Dict[str, str], Dict[str, int], List[str]]:
    """Map raw image_rel -> strictly neutral 'Session S Photo #k' label + chronological frame list (ZERO filename leakage!)."""
    label_map: Dict[str, str] = {}
    sid_map: Dict[str, int] = {}
    ordered_frames: List[str] = []
    seen_frames: Set[str] = set()
    for s in ev_sessions_data:
        sid = int(s["session_id"])
        photo_idx = 0
        for t in s["turns"]:
            if t.get("share_image") and t.get("image_rel"):
                photo_idx += 1
                rel = t["image_rel"]
                label_map[rel] = f"Session {sid} — 照片 #{photo_idx} / Photo #{photo_idx}"
                sid_map[rel] = sid
                if rel not in seen_frames:
                    ordered_frames.append(rel)
                    seen_frames.add(rel)
    return label_map, sid_map, ordered_frames


def _render_dialogue_html(ev_sessions_data: List[Dict[str, Any]], label_map: Dict[str, str]) -> str:
    sess_blocks = []
    for s in ev_sessions_data:
        t_lines = []
        for t in s["turns"]:
            img_tag = ""
            if t.get("share_image") and t.get("image_rel"):
                lbl = label_map.get(t["image_rel"], f"Session {s['session_id']} Photo")
                img_tag = f' <span class="img-badge">[附照片 / Attached: {html.escape(lbl)}]</span>'
            t_lines.append(f'<div><b>{html.escape(t["speaker"])}:</b> {html.escape(t["text"])}{img_tag}</div>')
        sess_blocks.append(
            f'<div class="sess-box"><div class="sess-hdr">Session {s["session_id"]} ({html.escape(s["date"])})</div>{"".join(t_lines)}</div>'
        )
    return "".join(sess_blocks)


def _compute_flipped_sessions_data(
    scenario_id: str,
    ev_sessions_data: List[Dict[str, Any]],
    cf: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Pre-compute exact `_resolve_session_turns()` rewritten sessions (1:1 VLM parity, no scenario_id needed downstream)."""
    ov_map = {(int(ov["session_id"]), ov["frame_rel"]): ov["replacement_text"] for ov in cf.get("turn_overrides", [])}
    rsessions = [
        RenderedSession.model_validate(
            {
                "scenario_id": scenario_id,
                "session_id": int(s_dict["session_id"]),
                "date": s_dict["date"],
                "phase": "practice",
                "summary": "",
                "turns": s_dict["turns"],
            }
        )
        for s_dict in ev_sessions_data
    ]
    out_sessions: List[Dict[str, Any]] = []
    for s_dict, rs in zip(ev_sessions_data, rsessions):
        resolved = _resolve_session_turns(rs, ov_map, all_sessions=rsessions)
        turns_out = []
        for t_obj, eff_txt in resolved:
            turns_out.append(
                {
                    "speaker": t_obj.speaker,
                    "text": eff_txt,
                    "changed": eff_txt != t_obj.text,
                    "share_image": bool(t_obj.share_image),
                    "image_rel": t_obj.image_rel,
                }
            )
        out_sessions.append(
            {
                "session_id": int(s_dict["session_id"]),
                "date": s_dict["date"],
                "turns": turns_out,
            }
        )
    return out_sessions


def _render_flipped_sessions_html_from_resolved(
    flipped_sessions_data: List[Dict[str, Any]],
    label_map: Dict[str, str],
) -> str:
    flipped_sess_blocks: List[str] = []
    for s_dict in flipped_sessions_data:
        t_lines = []
        for t in s_dict["turns"]:
            img_tag = ""
            if t.get("share_image") and t.get("image_rel"):
                lbl = label_map.get(t["image_rel"], f"Session {s_dict['session_id']} Photo")
                img_tag = f' <span class="img-badge">[附照片 / Attached: {html.escape(lbl)}]</span>'
            changed_cls = ' style="background:#ffedd5;padding:2px 4px;border-radius:3px;"' if t.get("changed") else ""
            t_lines.append(f'<div{changed_cls}><b>{html.escape(t["speaker"])}:</b> {html.escape(t["text"])}{img_tag}</div>')
        flipped_sess_blocks.append(
            f'<div class="sess-box"><div class="sess-hdr">Session {s_dict["session_id"]} (反事实翻转后完整对话 / Flipped Session)</div>{"".join(t_lines)}</div>'
        )
    return "".join(flipped_sess_blocks)


def _load_all_items(release_dir: Path) -> List[Dict[str, Any]]:
    all_items: List[Dict[str, Any]] = []
    for sc_dir in sorted(p for p in release_dir.iterdir() if p.is_dir() and (p / "qa_verified.json").exists()):
        qas = json.loads((sc_dir / "qa_verified.json").read_text(encoding="utf-8"))
        sessions = {s["session_id"]: s for s in json.loads((sc_dir / "sessions.json").read_text(encoding="utf-8"))}
        cfs = {c["question_id"]: c for c in json.loads((sc_dir / "counterfactuals.json").read_text(encoding="utf-8"))}
        slot_to_cls: Dict[str, str] = {}
        meta_p = sc_dir / "metadata.json"
        if meta_p.exists():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            for v in meta.get("videos", []):
                if isinstance(v, dict) and v.get("video_slot") and v.get("task_class"):
                    slot_to_cls[v["video_slot"]] = v["task_class"]
        for q in qas:
            ev_turns = []
            for sid in sorted(q["evidence_sessions"]):
                s = sessions.get(sid)
                if s:
                    ev_turns.append({"session_id": sid, "date": s["date"], "turns": s["turns"]})
            proj_names = []
            for ef in q.get("evidence_frames", []):
                m = re.search(r"/(video\d+)/", ef)
                if m and m.group(1) in slot_to_cls and slot_to_cls[m.group(1)] not in proj_names:
                    proj_names.append(slot_to_cls[m.group(1)])
            all_items.append(
                {
                    "qa": q,
                    "project_name": " / ".join(proj_names),
                    "evidence_sessions_data": ev_turns,
                    "cf": cfs.get(q["question_id"]),
                }
            )
    return all_items


def _blind_item_image_paths(
    ev_sessions_data: List[Dict[str, Any]],
    evidence_frames: Sequence[str],
    query_image_rel: Optional[str],
    cf_view: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], List[str], Optional[str], Optional[Dict[str, Any]], Dict[str, str]]:
    """Replace all semantic JPEG file paths with opaque per-item slot IDs (`IMG-01`, `IMG-02`, ...).

    Returns `(blind_ev_sessions, blind_ev_frames, blind_query_img, blind_cf_view, slot_to_real_rel)`.
    Eliminates ALL semantic filename shortcuts (`_target_probe`, `_target_complete`, `_early_incomplete`, scenario_id)
    from the annotator-visible blind JSON packs while preserving real paths strictly inside Coordinator Keys.
    """
    rel_to_slot: Dict[str, str] = {}
    slot_to_rel: Dict[str, str] = {}

    def _slot(rel: Optional[str]) -> Optional[str]:
        if not rel:
            return None
        if rel not in rel_to_slot:
            sid = f"IMG-{len(rel_to_slot) + 1:02d}"
            rel_to_slot[rel] = sid
            slot_to_rel[sid] = rel
        return rel_to_slot[rel]

    def _blind_sessions(slist: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out_s: List[Dict[str, Any]] = []
        for s in slist:
            turns_b = []
            for t in s.get("turns", []):
                tb = dict(t)
                if tb.get("image_rel"):
                    tb["image_rel"] = _slot(tb["image_rel"])
                turns_b.append(tb)
            sb = dict(s)
            sb["turns"] = turns_b
            out_s.append(sb)
        return out_s

    b_sessions = _blind_sessions(ev_sessions_data)
    b_frames = [s for ef in evidence_frames if (s := _slot(ef)) is not None]
    b_query = _slot(query_image_rel)
    b_cf_view: Optional[Dict[str, Any]] = None
    if cf_view is not None:
        b_cf_view = dict(cf_view)
        if b_cf_view.get("original_image_rel"):
            b_cf_view["original_image_rel"] = _slot(b_cf_view["original_image_rel"])
        if b_cf_view.get("counterfactual_image_rel"):
            b_cf_view["counterfactual_image_rel"] = _slot(b_cf_view["counterfactual_image_rel"])
        if b_cf_view.get("flipped_sessions_data"):
            b_cf_view["flipped_sessions_data"] = _blind_sessions(b_cf_view["flipped_sessions_data"])
    return b_sessions, b_frames, b_query, b_cf_view, slot_to_rel


def _permute_choices(choices: Dict[str, str], rng: Any) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, str]]:
    """Independently permute A/B/C/D options; returns (display_choices, display_to_canonical, canonical_to_display)."""
    src_order = rng.sample(list(LETTERS), 4)
    disp_to_canon = {disp: src for disp, src in zip(LETTERS, src_order)}
    canon_to_disp = {src: disp for disp, src in disp_to_canon.items()}
    disp_choices = {disp: choices[src] for disp, src in disp_to_canon.items()}
    return disp_choices, disp_to_canon, canon_to_disp


def _compute_assignment_sha256(workbench: str, blind_items: List[Dict[str, Any]]) -> str:
    """Compute a deterministic cryptographic fingerprint of the blinded assignment (IDs, stems, permuted options, itype)."""
    fingerprint_payload = {
        "workbench": workbench,
        "items": [
            {
                "blind_id": it["blind_id"],
                "question": it["question"],
                "choices": it["choices"],
                "intervention_type": it.get("intervention_type"),
            }
            for it in blind_items
        ],
    }
    raw = json.dumps(fingerprint_payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


COMMON_CSS = """
  body { font-family: system-ui, -apple-system, "Microsoft YaHei", "PingFang SC", sans-serif; max-width: 1140px; margin: 18px auto; padding: 0 16px; background: #f4f6f9; color: #1e293b; }
  .topbar { position: sticky; top: 0; background: #0f2942; color: #fff; padding: 12px 16px; border-radius: 8px; display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between; z-index: 20; margin-bottom: 16px; box-shadow: 0 3px 10px rgba(0,0,0,0.18); }
  .topbar.stage2-bar { background: #14532d; }
  .topbar input[type="text"], .topbar input:not([type]) { padding: 5px 8px; border-radius: 4px; border: none; width: 140px; }
  .storage-warn { display: none; background: #fef2f2; border: 2px solid #dc2626; color: #991b1b; border-radius: 8px; padding: 10px 14px; margin-bottom: 14px; font-size: 13.5px; font-weight: 600; }
  .storage-warn.visible { display: block; }
  .guide { background: #eef6ff; border: 1px solid #bfdbfe; border-radius: 8px; padding: 12px 16px; margin-bottom: 16px; font-size: 13.5px; line-height: 1.6; }
  .guide h3 { margin: 0 0 6px 0; color: #1e3a8a; font-size: 15px; }
  .tip-warn { background: #fffbeb; border: 1px solid #f59e0b; border-radius: 5px; padding: 6px 10px; margin-top: 8px; color: #92400e; font-size: 13px; }
  .tip-ok { background: #f0fdf4; border: 1px solid #86efac; border-radius: 5px; padding: 6px 10px; margin-top: 8px; color: #166534; font-size: 13px; }
  .card { background: #fff; border: 1px solid #d9e2ec; border-radius: 8px; padding: 16px; margin-bottom: 18px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }
  .card.done { border-left: 6px solid #16a34a; }
  .card.locked-blind { border-left: 6px solid #1d4ed8; }
  .card.hidden-filter { display: none; }
  .meta { font-size: 12.5px; color: #475569; margin-bottom: 10px; border-bottom: 1px solid #f1f5f9; padding-bottom: 6px; }
  .proj-pill { display: inline-block; background: #e0e7ff; color: #3730a3; padding: 1px 7px; border-radius: 4px; font-weight: 700; font-size: 11.5px; }
  .sess-box { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 8px 10px; margin: 6px 0; font-size: 13px; line-height: 1.5; }
  .sess-hdr { font-weight: 700; color: #1e40af; margin-bottom: 4px; }
  .img-badge { background: #dbeafe; color: #1e40af; padding: 1px 5px; border-radius: 3px; font-size: 11px; }
  .imgs { display: flex; gap: 12px; flex-wrap: wrap; margin: 12px 0; }
  figure { margin: 0; border: 1px solid #cbd5e1; padding: 6px; border-radius: 6px; max-width: 300px; background: #fff; }
  figure.query { border: 2px solid #1d4ed8; background: #eff6ff; }
  figure.swap-target { border: 2px dashed #dc2626; background: #fef2f2; }
  figure.cf { border: 2px solid #ea580c; background: #fff7ed; }
  img { max-width: 100%; max-height: 220px; display: block; border-radius: 3px; cursor: zoom-in; transition: opacity 0.15s; }
  img:hover { opacity: 0.9; }
  figcaption { font-size: 11.5px; color: #334155; margin-top: 4px; font-weight: 600; }
  .stage-box { border-radius: 7px; padding: 12px 14px; margin-top: 10px; }
  .stage1 { background: #fefce8; border: 1px solid #fde047; }
  .audit-box { background: #f0fdf4; border: 1px solid #86efac; }
  .audit-box.waiting-import { opacity: 0.55; }
  .stage-title { font-weight: 700; font-size: 14px; margin-bottom: 8px; }
  .blind-opt { display: block; margin: 5px 0; padding: 6px 10px; border-radius: 5px; background: #fff; border: 1px solid #e2e8f0; cursor: pointer; font-size: 13.5px; }
  .blind-opt:hover { background: #f8fafc; border-color: #94a3b8; }
  .blind-opt.unsure-opt { background: #f8fafc; color: #475569; font-size: 12.5px; }
  .cf-box { background: #fff7ed; border: 1px solid #fdba74; border-radius: 6px; padding: 9px 12px; margin: 8px 0; font-size: 13px; }
  .ref-banner { background: #dcfce7; border: 1px solid #4ade80; border-radius: 6px; padding: 8px 12px; margin: 8px 0; font-size: 13.5px; line-height: 1.5; }
  .imported-blind-box { background: #eff6ff; border: 1px solid #93c5fd; border-radius: 6px; padding: 8px 12px; margin: 8px 0; font-size: 13.5px; }
  .blind-status { display: inline-block; padding: 2px 8px; border-radius: 4px; font-weight: 700; font-size: 12.5px; margin-left: 8px; }
  .blind-hit { background: #16a34a; color: #fff; }
  .blind-miss { background: #dc2626; color: #fff; }
  .blind-pending { background: #64748b; color: #fff; }
  .q-row { margin: 8px 0; padding: 6px 8px; background: #fff; border-radius: 5px; border: 1px solid #e2e8f0; font-size: 13.5px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; }
  .q-lbl { flex: 1 1 540px; line-height: 1.45; }
  .q-radios { flex: 0 0 auto; white-space: nowrap; }
  .q-radios label { margin-left: 10px; font-weight: 600; cursor: pointer; }
  .note-inp { width: 100%; box-sizing: border-box; margin-top: 8px; padding: 6px 8px; border: 1px solid #cbd5e1; border-radius: 5px; font-size: 13px; }
  button { padding: 7px 14px; font-size: 13.5px; font-weight: 600; background: #ea580c; color: #fff; border: none; border-radius: 6px; cursor: pointer; }
  button:hover { background: #c2410c; }
  button.sec { background: #334155; }
  button.sec:hover { background: #1e293b; }
  button.lock-btn { background: #1d4ed8; margin-top: 8px; }
  button.lock-btn:hover { background: #1e40af; }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  #img-lightbox { display: none; position: fixed; inset: 0; background: rgba(15, 23, 42, 0.88); z-index: 999; align-items: center; justify-content: center; flex-direction: column; padding: 20px; cursor: zoom-out; }
  #img-lightbox.open { display: flex; }
  #img-lightbox img { max-width: 92vw; max-height: 84vh; border: 3px solid #fff; border-radius: 6px; box-shadow: 0 12px 40px rgba(0,0,0,0.5); cursor: zoom-out; }
  #img-lightbox .lb-cap { color: #f8fafc; margin-top: 10px; font-size: 14px; font-weight: 600; text-align: center; max-width: 90vw; }
"""

LIGHTBOX_HTML = """
  <div id="img-lightbox" onclick="closeZoom()">
    <img id="lb-img" src="" alt="zoomed photo" />
    <div class="lb-cap" id="lb-cap"></div>
  </div>
"""

COMMON_UTIL_JS = """
const VALID_CHOICES = new Set(['A', 'B', 'C', 'D', 'UNSURE']);
function openZoom(imgEl) {
  const lb = document.getElementById('img-lightbox');
  const lbImg = document.getElementById('lb-img');
  const lbCap = document.getElementById('lb-cap');
  lbImg.src = imgEl.src;
  const fig = imgEl.closest('figure');
  const cap = fig ? fig.querySelector('figcaption') : null;
  lbCap.textContent = (cap ? cap.textContent + ' — ' : '') + '点击任意位置或按 ESC 关闭 / Click anywhere or press ESC to close';
  lb.classList.add('open');
}
function closeZoom() {
  document.getElementById('img-lightbox').classList.remove('open');
}
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeZoom(); });
function shortHash8(str) {
  let h = 2166136261 >>> 0;
  const s = String(str || '');
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return ('00000000' + h.toString(16)).slice(-8);
}
function safeFilenameWithHash(name) {
  const raw = (name || 'annotator').trim() || 'annotator';
  const clean = raw.replace(/[^a-zA-Z0-9_\\-\\u4e00-\\u9fa5]+/g, '_').replace(/^_+|_+$/g, '') || 'annotator';
  return clean + '_' + shortHash8(raw);
}
function reportStorageError(err) {
  const el = document.getElementById('storage-warn');
  if (!el) return;
  el.textContent = '⚠️ 本地浏览器自动保存失败（可能处于无痕模式或存储已满），请务必及时点击右上角“导出 JSON”备份进度！ / Local autosave failed (' + (err && err.message ? err.message : err) + '). Please export JSON frequently!';
  el.classList.add('visible');
}
function clearStorageError() {
  const el = document.getElementById('storage-warn');
  if (!el) return;
  el.textContent = '';
  el.classList.remove('visible');
}
"""


def _select_stratified_unique_frames(
    non_cf_items: List[Dict[str, Any]],
    n_total: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """Select `n_total` strictly Non-CF items with ZERO CF-workbench overlap, maximizing unique frames & canonical balance."""
    rng = random.Random(seed)
    pool = list(non_cf_items)
    rng.shuffle(pool)

    base_cap = n_total // 4
    rem_cap = n_total % 4
    letter_caps = {l: base_cap + (1 if i < rem_cap else 0) for i, l in enumerate(LETTERS)}

    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for it in pool:
        key = f"{it['qa']['domain']}::{it['qa']['task_type']}"
        buckets.setdefault(key, []).append(it)
    keys = sorted(buckets.keys())

    selected: List[Dict[str, Any]] = []
    used_ids: Set[str] = set()
    used_frames: Counter[str] = Counter()
    used_sess_task: Counter[Tuple[str, str, Tuple[int, ...]]] = Counter()
    letter_counts: Counter[str] = Counter()

    def _score_candidate(it: Dict[str, Any]) -> Tuple[int, int, int, int, str]:
        q = it["qa"]
        ch = q["correct_choice"]
        over_cap = 1 if letter_counts[ch] >= letter_caps[ch] else 0
        st_key = (q["scenario_id"], q["task_type"], tuple(sorted(q["evidence_sessions"])))
        same_st = used_sess_task[st_key]
        frame_overlap = sum(used_frames[f] for f in q["evidence_frames"])
        return (over_cap, same_st, frame_overlap, letter_counts[ch], q["question_id"])

    def _add(ch_it: Dict[str, Any]) -> None:
        q = ch_it["qa"]
        selected.append(ch_it)
        used_ids.add(q["question_id"])
        letter_counts[q["correct_choice"]] += 1
        for f in q["evidence_frames"]:
            used_frames[f] += 1
        used_sess_task[(q["scenario_id"], q["task_type"], tuple(sorted(q["evidence_sessions"])))] += 1

    while len(selected) < n_total:
        progressed = False
        for k in keys:
            if len(selected) >= n_total:
                break
            cands = [it for it in buckets[k] if it["qa"]["question_id"] not in used_ids]
            if not cands:
                continue
            cands.sort(key=_score_candidate)
            if _score_candidate(cands[0])[0] == 1:
                continue
            _add(cands[0])
            progressed = True
        if not progressed:
            rem_all = [it for it in pool if it["qa"]["question_id"] not in used_ids]
            if not rem_all:
                break
            rem_all.sort(key=_score_candidate)
            _add(rem_all[0])

    # Interleave cards so consecutive cards NEVER share a scenario or frame!
    rng.shuffle(selected)
    ordered: List[Dict[str, Any]] = []
    remaining = list(selected)
    while remaining:
        if not ordered:
            ordered.append(remaining.pop(0))
            continue
        prev = ordered[-1]["qa"]
        prev_sc = prev["scenario_id"]
        prev_ef = set(prev["evidence_frames"])
        best_i = 0
        for i, cand in enumerate(remaining):
            cq = cand["qa"]
            if cq["scenario_id"] != prev_sc and not (prev_ef & set(cq["evidence_frames"])):
                best_i = i
                break
        ordered.append(remaining.pop(best_i))
    return ordered[:n_total]


# ==============================================================================
# 100-QA Two-Stage Exporter (Opaque IDs + Fresh Permutation + Tamper Lock)
# ==============================================================================

def _build_100qa_blind_and_key(
    selected: List[Dict[str, Any]],
    *,
    selection_seed: int,
    perm_seed: Optional[int],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    perm_rng: Any = random.Random(perm_seed) if perm_seed is not None else secrets.SystemRandom()
    blind_items: List[Dict[str, Any]] = []
    key_items: Dict[str, Dict[str, Any]] = {}

    for idx, it in enumerate(selected, 1):
        q = it["qa"]
        bid = f"QA-{idx:03d}"
        disp_choices, disp_to_canon, canon_to_disp = _permute_choices(q["choices"], perm_rng)
        disp_gold = canon_to_disp[q["correct_choice"]]
        b_sess, b_frames, b_qimg, _, slot_to_rel = _blind_item_image_paths(
            it["evidence_sessions_data"],
            list(q["evidence_frames"]),
            q.get("query_image_rel"),
        )

        blind_items.append(
            {
                "blind_id": bid,
                "domain": q["domain"],
                "horizon_bucket": q["horizon_bucket"],
                "project_name": it.get("project_name") or "",
                "question": q["question"],
                "choices": disp_choices,
                "evidence_frames": b_frames,
                "query_image_rel": b_qimg,
                "evidence_sessions_data": b_sess,
            }
        )
        key_items[bid] = {
            "blind_id": bid,
            "question_id": q["question_id"],
            "scenario_id": q["scenario_id"],
            "domain": q["domain"],
            "task_type": q["task_type"],
            "subtask": q.get("subtask"),
            "canonical_gold": q["correct_choice"],
            "display_gold": disp_gold,
            "gold_answer": q["gold_answer"],
            "display_to_canonical": disp_to_canon,
            "canonical_to_display": canon_to_disp,
            "image_slot_map": slot_to_rel,
        }

    assignment_sha = _compute_assignment_sha256("causalvismem_v21_100qa", blind_items)
    blind_pack = {
        "schema_version": "CausalVisMem-v2.1-BlindPack",
        "workbench": "causalvismem_v21_100qa",
        "stage1_workbench": "causalvismem_v21_100qa_stage1_blind",
        "assignment_sha256": assignment_sha,
        "n_items": len(blind_items),
        "items": blind_items,
    }
    coord_key = {
        "schema_version": "CausalVisMem-v2.1-CoordinatorKey",
        "workbench": "causalvismem_v21_100qa",
        "stage1_workbench": "causalvismem_v21_100qa_stage1_blind",
        "assignment_sha256": assignment_sha,
        "selection_seed": selection_seed,
        "perm_mode": "seeded_prng" if perm_seed is not None else "per_item_csprng",
        "perm_seed": perm_seed,
        "n_items": len(blind_items),
        "items": key_items,
    }
    return blind_pack, coord_key


def _render_100qa_stage1_html(blind_pack: Dict[str, Any], coord_key: Optional[Dict[str, Any]] = None) -> str:
    """Render 100% GOLD-FREE, OPAQUE-ID Stage-1 Blind HTML (ZERO canonical IDs, ZERO gold, ZERO task/subtask)."""
    items = blind_pack["items"]
    key_items = (coord_key or {}).get("items", {})
    assignment_sha = blind_pack["assignment_sha256"]
    cards_html: List[str] = []
    for idx, item in enumerate(items, 1):
        raw_bid = item["blind_id"]
        slot_map = key_items.get(raw_bid, {}).get("image_slot_map", {})
        bid = html.escape(raw_bid)
        proj = html.escape(item.get("project_name") or "")
        proj_badge = f' | <span class="proj-pill">{proj}</span>' if proj else ""
        label_map, _, ordered_frames = _build_neutral_frame_labels(item["evidence_sessions_data"])
        dialogue_html = _render_dialogue_html(item["evidence_sessions_data"], label_map)

        gallery_frames = list(ordered_frames)
        for ef in item["evidence_frames"]:
            if ef not in gallery_frames:
                gallery_frames.append(ef)

        imgs_html = ""
        for i_ef, r in enumerate(gallery_frames, 1):
            lbl = label_map.get(r, f"证据图 / Session Photo #{i_ef}")
            real_r = slot_map.get(r, r)
            imgs_html += (
                f'<figure><img src="{_img_data_uri(real_r)}" onclick="openZoom(this)" title="点击放大查看高清原图 / Click to zoom" />'
                f'<figcaption>历史照片 / Session Photo: {html.escape(lbl)}</figcaption></figure>'
            )
        if item.get("query_image_rel"):
            real_q = slot_map.get(item["query_image_rel"], item["query_image_rel"])
            imgs_html += (
                f'<figure class="query"><img src="{_img_data_uri(real_q)}" onclick="openZoom(this)" title="点击放大查看高清原图 / Click to zoom" />'
                f'<figcaption>未见查询照片 / Unseen Query Photo (Current Test Frame)</figcaption></figure>'
            )

        blind_opts = "".join(
            f'<label class="blind-opt"><input type="radio" name="blind_{idx}" class="blind_choice" value="{k}" onchange="onBlindSelect(this)" /> '
            f'<b>{k}.</b> {html.escape(item["choices"][k])}</label>'
            for k in LETTERS
        )
        blind_opts += (
            f'<label class="blind-opt unsure-opt"><input type="radio" name="blind_{idx}" class="blind_choice" value="UNSURE" onchange="onBlindSelect(this)" /> '
            f'<b>[均不适用 / None of A–D applies]</b>（仅当 A–D 四个选项全部不符合画面事实时才选此项）</label>'
        )

        # Strictly ZERO canonical IDs, ZERO gold fields, ZERO task_type, ZERO subtask!
        cards_html.append(
            f"""
            <div class="card" data-bid="{bid}">
              <div class="meta">#{idx}/{len(items)} | <b>{bid}</b>{proj_badge} | 领域 Domain: {html.escape(item['domain'])} | 跨度 Horizon: {html.escape(item['horizon_bucket'])}</div>
              <details open><summary><b>证据会话对话全文 / Evidence Session Dialogue</b>（请结合下方照片作答；点击任意照片可全屏放大）</summary>{dialogue_html}</details>
              <div class="imgs">{imgs_html}</div>
              <p style="font-size:15px;"><b>问题 Q:</b> {html.escape(item['question'])}</p>

              <div class="stage-box stage1">
                <div class="stage-title">第一阶段：独立盲答 / Stage 1: Blind Answer（本页采用盲化题号与独立乱序选项，不含任何参考答案与任务标签）</div>
                {blind_opts}
                <input class="note-inp" type="text" placeholder="可选盲答备注 / Optional note" oninput="saveDraft()" />
                <div><button class="lock-btn" onclick="lockCard(this)">🔒 锁定本题盲答 / Lock Blind Answer</button></div>
              </div>
            </div>
            """
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>CausalVisMem v2.1 第一阶段：独立盲答工作台 ({len(items)} QA / Stage 1 Blind)</title>
<style>{COMMON_CSS}</style>
</head>
<body>
  <div class="topbar">
    <div>
      <b>CausalVisMem v2.1 Stage 1 盲答 ({len(items)} QA)</b> &nbsp;|&nbsp;
      标注员 ID: <input id="ann_id" value="" placeholder="输入ID (如 sui)" onchange="onAnnotatorChange()" /> &nbsp;|&nbsp;
      <span id="progress">已锁定盲答: 0 / {len(items)} (已选未锁: 0)</span>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;">
      <button class="sec" onclick="document.getElementById('import_file').click()">导入 Stage-1 续填 / Import</button>
      <input type="file" id="import_file" accept=".json" style="display:none" onchange="importBlind(event)" />
      <button class="sec" id="filter_btn" onclick="toggleIncomplete()">仅看未锁定 / Unlocked Only</button>
      <button class="sec" onclick="lockAllSelected()">🔒 一键锁定全部已选 / Lock All Selected</button>
      <button onclick="exportBlind()">导出 Stage-1 盲答 JSON / Export Blind JSON</button>
    </div>
  </div>
  <div id="storage-warn" class="storage-warn"></div>
  <div class="guide">
    <h3>📋 第一阶段：独立盲答说明（Stage 1 — Opaque-ID Blind Response Collection）</h3>
    1. <b>填写 ID 并独立盲答</b>：先在顶部填写你的<b>标注员 ID</b>，阅读会话记录并查看全部照片（<b>点击任意照片可全屏放大</b>），选出你认为正确的选项并点击<b>锁定本题盲答</b>（也可全部选完后点击右上角“一键锁定全部已选”）；<br/>
    2. <b>提交留档后再进入第二阶段</b>：本页面采用完全盲化题号（<code>QA-001 ~ QA-{len(items):03d}</code>）与独立乱序选项，不含参考答案或任务标签。全部锁定后点击右上角<b>导出 Stage-1 盲答 JSON</b>并先保存/提交留档，再导入第二阶段审核页（<code>human_validation_100qa_v21_stage2_audit.html</code>）完成核验。
    <div class="tip-warn">⚠️ <b>关于“无法看出/被遮挡”选项的条件说明</b>：只有当你仔细放大全部照片后，仍无法在画面中确定问题所问细节时，若 A–D 选项中已包含相应的拒答表述（如 <code>Not visible or occluded in the uploaded photo</code>），请选择该对应字母；若画面中可以明确看出答案，请正常选择照片支持的选项。最底部的“均不适用”仅当 A–D 四个选项全部不成立时才选。</div>
  </div>
  {"".join(cards_html)}
  <p style="text-align:center;margin:24px 0;"><button onclick="exportBlind()">导出 Stage-1 盲答 JSON / Export Blind JSON</button></p>
  {LIGHTBOX_HTML}
<script>
const ASSIGNMENT_SHA256 = '{assignment_sha}';
const STORAGE_PREFIX = 'causalvismem_v21_s1_100qa_' + ASSIGNMENT_SHA256.slice(0, 12) + '_ann::';
let currentAnnotator = '';
let onlyIncomplete = false;
{COMMON_UTIL_JS}
function storageKeyFor(annId) {{ return STORAGE_PREFIX + encodeURIComponent((annId || '').trim().toLowerCase()); }}
function ensureAnnotatorId() {{
  const typed = (document.getElementById('ann_id').value || '').trim();
  if (!typed) {{
    alert('请先在顶部输入你的标注员 ID（例如姓名拼音），以独立隔离并自动保存进度！ / Please enter your Annotator ID first.');
    document.getElementById('ann_id').focus();
    return false;
  }}
  if (!currentAnnotator) {{
    let hasSaved = false;
    try {{ hasSaved = !!localStorage.getItem(storageKeyFor(typed)); }} catch (e) {{}}
    if (hasSaved) loadDraftFor(typed);
    else {{ currentAnnotator = typed; saveDraftFor(typed); }}
  }} else if (typed !== currentAnnotator) {{
    saveDraftFor(currentAnnotator);
    loadDraftFor(typed);
  }} else {{
    currentAnnotator = typed;
  }}
  return true;
}}
function getChoice(card, cls) {{
  const el = card.querySelector('input.' + cls + ':checked');
  return el ? el.value : null;
}}
function isCardLocked(c) {{
  return c.dataset.locked === '1' && !!getChoice(c, 'blind_choice');
}}
function applyCardLockUI(card, locked) {{
  card.dataset.locked = locked ? '1' : '0';
  card.querySelectorAll('input.blind_choice').forEach(inp => inp.disabled = locked);
  const btn = card.querySelector('.lock-btn');
  if (btn) {{
    btn.disabled = locked;
    btn.textContent = locked ? '✓ 已锁定盲答 / Blind Answer Locked' : '🔒 锁定本题盲答 / Lock Blind Answer';
  }}
}}
function lockCard(btn) {{
  if (!ensureAnnotatorId()) return;
  const card = btn.closest('.card');
  const blind = getChoice(card, 'blind_choice');
  if (!blind) {{ alert('请先选择一个盲答选项！ / Please select an answer first.'); return; }}
  applyCardLockUI(card, true);
  updateProgress();
  saveDraft();
}}
function lockAllSelected() {{
  if (!ensureAnnotatorId()) return;
  let newlyLocked = 0;
  document.querySelectorAll('.card').forEach(c => {{
    if (c.dataset.locked !== '1' && getChoice(c, 'blind_choice')) {{
      applyCardLockUI(c, true);
      newlyLocked++;
    }}
  }});
  updateProgress();
  saveDraft();
  if (newlyLocked === 0) alert('当前没有可锁定的“已选未锁”题目。 / No newly selected unlocked items to lock.');
}}
function onBlindSelect(inp) {{
  const typed = (document.getElementById('ann_id').value || '').trim();
  if (typed) {{ currentAnnotator = typed; saveDraft(); }}
  updateProgress();
}}
function updateProgress() {{
  let lockedCnt = 0, selectedUnlocked = 0;
  const cards = document.querySelectorAll('.card');
  cards.forEach(c => {{
    const lk = isCardLocked(c);
    c.classList.toggle('done', lk);
    c.classList.toggle('hidden-filter', onlyIncomplete && lk);
    if (lk) lockedCnt++;
    else if (getChoice(c, 'blind_choice')) selectedUnlocked++;
  }});
  document.getElementById('progress').textContent = '已锁定盲答: ' + lockedCnt + ' / ' + cards.length + ' (已选未锁: ' + selectedUnlocked + ')';
}}
function toggleIncomplete() {{
  onlyIncomplete = !onlyIncomplete;
  document.getElementById('filter_btn').textContent = onlyIncomplete ? '显示全部 / Show All' : '仅看未锁定 / Unlocked Only';
  updateProgress();
}}
function resetAllCards() {{
  document.querySelectorAll('.card').forEach(c => {{
    c.classList.remove('done', 'hidden-filter');
    c.querySelectorAll('input[type="radio"]').forEach(inp => {{ inp.checked = false; inp.disabled = false; }});
    applyCardLockUI(c, false);
    const note = c.querySelector('.note-inp');
    if (note) note.value = '';
  }});
}}
function saveDraftFor(annId) {{
  if (!annId) return;
  const data = {{ annotator: annId, assignment_sha256: ASSIGNMENT_SHA256, votes: {{}} }};
  document.querySelectorAll('.card').forEach(c => {{
    data.votes[c.dataset.bid] = {{
      blind_choice: getChoice(c, 'blind_choice'),
      locked: c.dataset.locked === '1',
      note: (c.querySelector('.note-inp') || {{value: ''}}).value,
    }};
  }});
  try {{
    localStorage.setItem(storageKeyFor(annId), JSON.stringify(data));
    clearStorageError();
  }} catch (e) {{
    reportStorageError(e);
  }}
}}
function saveDraft() {{
  if (currentAnnotator) saveDraftFor(currentAnnotator);
}}
function applyDraftObj(data) {{
  document.querySelectorAll('.card').forEach(c => {{
    const v = (data.votes || {{}})[c.dataset.bid];
    if (!v) return;
    if (v.blind_choice && VALID_CHOICES.has(v.blind_choice)) {{
      const b = c.querySelector('input.blind_choice[value="' + v.blind_choice + '"]');
      if (b) b.checked = true;
    }}
    if (v.locked && v.blind_choice && VALID_CHOICES.has(v.blind_choice)) applyCardLockUI(c, true);
    if (v.note && c.querySelector('.note-inp')) c.querySelector('.note-inp').value = v.note;
  }});
  updateProgress();
}}
function loadDraftFor(annId) {{
  resetAllCards();
  currentAnnotator = annId;
  document.getElementById('ann_id').value = annId;
  if (!annId) {{ updateProgress(); return; }}
  try {{
    const raw = localStorage.getItem(storageKeyFor(annId));
    if (raw) applyDraftObj(JSON.parse(raw));
    else updateProgress();
  }} catch (e) {{
    reportStorageError(e);
    updateProgress();
  }}
}}
function onAnnotatorChange() {{
  const nextAnn = (document.getElementById('ann_id').value || '').trim();
  if (!nextAnn) {{
    if (currentAnnotator) saveDraftFor(currentAnnotator);
    loadDraftFor('');
    return;
  }}
  if (!currentAnnotator) {{
    let hasSaved = false;
    try {{ hasSaved = !!localStorage.getItem(storageKeyFor(nextAnn)); }} catch (e) {{}}
    if (hasSaved) loadDraftFor(nextAnn);
    else {{ currentAnnotator = nextAnn; saveDraftFor(nextAnn); }}
    return;
  }}
  if (nextAnn === currentAnnotator) {{
    saveDraftFor(currentAnnotator);
    return;
  }}
  saveDraftFor(currentAnnotator);
  loadDraftFor(nextAnn);
}}
function loadDraft() {{
  const initAnn = (document.getElementById('ann_id').value || '').trim();
  loadDraftFor(initAnn);
}}
function importBlind(ev) {{
  const file = ev.target.files && ev.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {{
    try {{
      const obj = JSON.parse(reader.result);
      if (obj.workbench !== 'causalvismem_v21_100qa_stage1_blind' || obj.stage !== 1 || !Array.isArray(obj.ratings)) {{
        alert('导入失败：JSON 不是 100-QA Stage-1 盲答文件！ / Invalid 100-QA Stage-1 blind JSON.');
        return;
      }}
      if (obj.assignment_sha256 !== ASSIGNMENT_SHA256) {{
        alert('导入失败：assignment_sha256 与当前盲答工作台不匹配（请勿混用旧版导出文件）！ / Assignment fingerprint mismatch.');
        return;
      }}
      const cardIds = new Set(Array.from(document.querySelectorAll('.card')).map(c => c.dataset.bid));
      const votes = {{}};
      const seen = new Set();
      let matched = 0;
      for (const r of obj.ratings) {{
        const bid = r && r.blind_id;
        if (typeof bid !== 'string' || !cardIds.has(bid) || seen.has(bid)) {{
          alert('导入失败：存在未知或重复的 blind_id（' + bid + '）！ / Invalid or duplicate blind_id.');
          return;
        }}
        if ((r.question_id !== undefined && r.question_id !== null) || (r.pair_id !== undefined && r.pair_id !== null)) {{
          alert('导入被拒绝：Stage-1 仅接受盲化 blind_id 记录，拒绝携带外部 canonical ID（' + bid + '）！ / Import rejected: external canonical ID not accepted.');
          return;
        }}
        seen.add(bid);
        matched++;
        const chosen = r.blind_choice || r.draft_blind_choice || null;
        if (chosen !== null && !VALID_CHOICES.has(chosen)) {{
          alert('导入失败：题目 ' + bid + ' 包含非法选项值！ / Invalid choice value.');
          return;
        }}
        votes[bid] = {{
          blind_choice: chosen,
          locked: !!(r.locked === true && chosen),
          note: r.note || ''
        }};
      }}
      if (matched === 0) {{
        alert('导入失败：JSON 中没有任何题号与当前工作台匹配（当前进度已保留）！ / No matching item IDs.');
        return;
      }}
      const impAnn = (obj.annotator || '').trim() || currentAnnotator;
      resetAllCards();
      currentAnnotator = impAnn;
      document.getElementById('ann_id').value = impAnn;
      applyDraftObj({{ annotator: impAnn, votes }});
      saveDraftFor(impAnn);
      alert('已成功导入 ' + matched + ' 题 Stage-1 盲答进度（标注员：' + impAnn + '）！');
    }} catch (err) {{
      alert('JSON 解析失败：' + err);
    }}
    ev.target.value = '';
  }};
  reader.readAsText(file, 'utf-8');
}}
function exportBlind() {{
  if (!ensureAnnotatorId()) return;
  const cards = document.querySelectorAll('.card');
  const out = {{
    workbench: 'causalvismem_v21_100qa_stage1_blind',
    stage: 1,
    assignment_sha256: ASSIGNMENT_SHA256,
    annotator: currentAnnotator,
    ratings: []
  }};
  let unlocked = 0;
  cards.forEach(c => {{
    const isLk = isCardLocked(c);
    if (!isLk) unlocked++;
    const chosen = getChoice(c, 'blind_choice');
    out.ratings.push({{
      blind_id: c.dataset.bid,
      locked: isLk,
      blind_choice: isLk ? chosen : null,
      draft_blind_choice: isLk ? null : chosen,
      note: (c.querySelector('.note-inp') || {{value: ''}}).value.trim()
    }});
  }});
  if (unlocked > 0 && !confirm('还有 ' + unlocked + ' 题未锁定盲答（未锁定题将导出为 locked:false），确定仍要导出吗？ / ' + unlocked + ' items unlocked. Export anyway?')) return;
  const blob = new Blob([JSON.stringify(out, null, 2)], {{type: 'application/json'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = safeFilenameWithHash(out.annotator) + '_v21_100qa_stage1_blind.json';
  a.click();
}}
window.addEventListener('DOMContentLoaded', loadDraft);
</script>
</body>
</html>
"""


def _render_100qa_stage2_html(blind_pack: Dict[str, Any], coord_key: Dict[str, Any]) -> str:
    """Render Coordinator-Held Stage-2 Gold Audit HTML (rejects post-reveal overwriting of locked blind answers!)."""
    items = blind_pack["items"]
    key_items = coord_key["items"]
    assignment_sha = blind_pack["assignment_sha256"]
    cards_html: List[str] = []

    for idx, item in enumerate(items, 1):
        bid = item["blind_id"]
        kmeta = key_items[bid]
        bid_esc = html.escape(bid)
        proj = html.escape(item.get("project_name") or "")
        proj_badge = f' | <span class="proj-pill">{proj}</span>' if proj else ""
        label_map, _, ordered_frames = _build_neutral_frame_labels(item["evidence_sessions_data"])
        dialogue_html = _render_dialogue_html(item["evidence_sessions_data"], label_map)

        gallery_frames = list(ordered_frames)
        for ef in item["evidence_frames"]:
            if ef not in gallery_frames:
                gallery_frames.append(ef)

        imgs_html = ""
        slot_map = kmeta.get("image_slot_map", {})
        for i_ef, r in enumerate(gallery_frames, 1):
            lbl = label_map.get(r, f"证据图 / Session Photo #{i_ef}")
            real_r = slot_map.get(r, r)
            imgs_html += (
                f'<figure><img src="{_img_data_uri(real_r)}" onclick="openZoom(this)" title="点击放大查看高清原图 / Click to zoom" />'
                f'<figcaption>历史照片 / Session Photo: {html.escape(lbl)}</figcaption></figure>'
            )
        if item.get("query_image_rel"):
            real_q = slot_map.get(item["query_image_rel"], item["query_image_rel"])
            imgs_html += (
                f'<figure class="query"><img src="{_img_data_uri(real_q)}" onclick="openZoom(this)" title="点击放大查看高清原图 / Click to zoom" />'
                f'<figcaption>未见查询照片 / Unseen Query Photo (Current Test Frame)</figcaption></figure>'
            )

        opts_ro = "".join(
            f'<div style="margin:3px 0;font-size:13.5px;"><b>{k}.</b> {html.escape(item["choices"][k])}</div>'
            for k in LETTERS
        )
        sub_val = kmeta.get("subtask") or ""
        sub_lbl = f' | 子任务 Subtask: {html.escape(sub_val)}' if sub_val else ""
        stage2_sub_tip = ""
        if sub_val == "visual_unanswerable_abstention":
            stage2_sub_tip = (
                '<br/><span style="color:#166534;font-size:12.5px;">'
                '（视觉拒答题核验提示：勾选“金标清晰无歧义 = 是”即表示你确认照片中确实看不出该细节、应当拒答。）</span>'
            )
        elif sub_val == "loftus_verbal_misinformation":
            stage2_sub_tip = (
                '<br/><span style="color:#166534;font-size:12.5px;">'
                '（言语误导抗干扰题提示：后续对话文本中与原图不符的口头描述为刻意设置的误导干扰项，请以原始照片画面为准核验金标。）</span>'
            )
        disp_gold = kmeta["display_gold"]
        gold_b64 = base64.b64encode(disp_gold.encode("ascii")).decode("ascii")

        def radio_row(cls: str, zh_title: str, en_desc: str) -> str:
            name = f"{cls}_{idx}"
            return (
                f'<div class="q-row"><span class="q-lbl"><b>{zh_title}</b><br/><span style="color:#475569;font-size:12px;">{en_desc}</span></span>'
                f'<span class="q-radios">'
                f'<label><input type="radio" name="{name}" class="{cls}" value="yes" onchange="onVote()" disabled /> 是 Yes</label>'
                f'<label><input type="radio" name="{name}" class="{cls}" value="no" onchange="onVote()" disabled /> 否 No</label>'
                f'</span></div>'
            )

        cards_html.append(
            f"""
            <div class="card" data-bid="{bid_esc}" data-g="{gold_b64}" data-locked="0" data-blind="">
              <div class="meta">#{idx}/{len(items)} | <b>{bid_esc}</b>{proj_badge} | 领域 Domain: {html.escape(item['domain'])} | 任务 Task: {html.escape(kmeta['task_type'])} | 跨度 Horizon: {html.escape(item['horizon_bucket'])}</div>
              <details><summary><b>证据会话对话全文 / Evidence Session Dialogue</b>（点击展开查看；点击任意照片可放大）</summary>{dialogue_html}</details>
              <div class="imgs">{imgs_html}</div>
              <p style="font-size:15px;"><b>问题 Q:</b> {html.escape(item['question'])}</p>
              <div class="sess-box">{opts_ro}</div>

              <div class="stage-box audit-box waiting-import">
                <div class="stage-title">第二阶段：官方金标与三项质量核验 / Stage 2: Gold Reveal &amp; Quality Audit <span class="blind-status blind-pending">等待导入 Stage-1 盲答 JSON</span></div>
                <div class="imported-blind-box"><b>导入的 Stage-1 锁定盲答 / Imported Locked Blind Answer:</b> <span class="imported-blind-val">（未导入 / Not imported）</span></div>
                <div class="ref-banner">
                  <b>官方正确答案 / Gold Answer:</b> 选项 <b>{disp_gold}</b> — {html.escape(item['choices'][disp_gold])}{sub_lbl}{stage2_sub_tip}
                </div>
                {radio_row(
                    "vis_req",
                    "1. 视觉不可替代性（只看上面对话文字无法答出，必须看图才能判断）",
                    "Visually Indispensable: unsolvable from the dialogue text alone; inspecting the photo(s) is strictly required.",
                )}
                {radio_row(
                    "gt_ok",
                    "2. 金标清晰无歧义（结合图文，官方答案唯一正确且有充分画面依据）",
                    "Ground Truth Unambiguous & Visually Grounded: the official answer is clearly supported by the image(s) without ambiguity.",
                )}
                {radio_row(
                    "nat_ok",
                    "3. 题目自然合理（题干与四个选项表述流畅、逻辑自洽、无明显硬伤）",
                    "Natural & Internally Consistent: question and distractors read naturally with no logical contradiction or artifacts.",
                )}
                <input class="note-inp" type="text" placeholder="可选审核备注 / Optional audit note (导入 Stage-1 后可填写)" oninput="saveDraft()" disabled />
              </div>
            </div>
            """
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>CausalVisMem v2.1 第二阶段：100-QA 金标核验工作台 (Coordinator Stage 2 Audit)</title>
<style>{COMMON_CSS}</style>
</head>
<body>
  <div class="topbar stage2-bar">
    <div>
      <b>CausalVisMem v2.1 Stage 2 金标核验 ({len(items)} QA)</b> &nbsp;|&nbsp;
      标注员 ID: <input id="ann_id" value="" placeholder="导入后自动填充" readonly /> &nbsp;|&nbsp;
      <span id="progress">已导入锁定盲答: 0 / {len(items)} | 已完成审核: 0 / {len(items)} | 盲答正确: --</span>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;">
      <button onclick="document.getElementById('import_file').click()">📥 导入 Stage-1 盲答 / 续填 Stage-2 JSON</button>
      <input type="file" id="import_file" accept=".json" style="display:none" onchange="importJson(event)" />
      <button class="sec" id="filter_btn" onclick="toggleIncomplete()">仅看未完成 / Incomplete Only</button>
      <button onclick="exportRatings()">📤 导出最终审核 JSON / Export Final Ratings</button>
    </div>
  </div>
  <div id="storage-warn" class="storage-warn"></div>
  <div class="guide">
    <h3>📋 第二阶段：官方金标对照与三项质量核验（Stage 2 — Tamper-Locked Post-Blind Audit）</h3>
    1. <b>仅在提交留档 Stage-1 盲答后使用</b>：点击顶部<b>导入 Stage-1 盲答 JSON</b>（<code>*_v21_100qa_stage1_blind.json</code>，或导入之前导出的 Stage-2 半成品继续审核）；<br/>
    2. <b>永久锁定盲答（防事后覆盖）</b>：一旦某道题在 Stage 2 为该标注员载入锁定盲答，后续重新导入若试图修改或解锁该盲答，将被系统直接拒绝；评分脚本还会与协调者留档的原始 Stage-1 文件逐题比对。<br/>
    3. <b>导出最终结果</b>：完成后点击<b>导出最终审核 JSON</b>（<code>*_v21_100qa_ratings.json</code>），连同原始 Stage-1 文件一并交给 <code>scripts/human_validation.py score</code> / <code>score-combined</code> 计算 IAA。
  </div>
  {"".join(cards_html)}
  <p style="text-align:center;margin:24px 0;"><button onclick="exportRatings()">📤 导出最终审核 JSON / Export Final Ratings</button></p>
  {LIGHTBOX_HTML}
<script>
const ASSIGNMENT_SHA256 = '{assignment_sha}';
const STORAGE_PREFIX = 'causalvismem_v21_s2_100qa_' + ASSIGNMENT_SHA256.slice(0, 12) + '_ann::';
let currentAnnotator = '';
let onlyIncomplete = false;
{COMMON_UTIL_JS}
function storageKeyFor(annId) {{ return STORAGE_PREFIX + encodeURIComponent((annId || '').trim().toLowerCase()); }}
function getChoice(card, cls) {{
  const el = card.querySelector('input.' + cls + ':checked');
  return el ? el.value : null;
}}
function getGold(c) {{ return atob(c.dataset.g); }}
function isCardLocked(c) {{ return c.dataset.locked === '1' && !!c.dataset.blind; }}
function isCardDone(c) {{
  return !!(isCardLocked(c) && getChoice(c, 'vis_req') && getChoice(c, 'gt_ok') && getChoice(c, 'nat_ok'));
}}
function syncCardAuditUI(c) {{
  const lk = isCardLocked(c);
  const blind = c.dataset.blind || '';
  const gold = getGold(c);
  const box = c.querySelector('.audit-box');
  const valSpan = c.querySelector('.imported-blind-val');
  const badge = c.querySelector('.blind-status');
  box.classList.toggle('waiting-import', !lk);
  c.querySelectorAll('input[type="radio"], .note-inp').forEach(el => el.disabled = !lk);
  if (!lk) {{
    valSpan.textContent = '（Stage 1 未锁定 / Not locked in Stage 1）';
    badge.textContent = '未锁定盲答 / Unlocked';
    badge.className = 'blind-status blind-pending';
  }} else {{
    valSpan.textContent = blind;
    if (blind === gold) {{
      badge.textContent = '✓ 盲答命中金标 / Blind Correct (' + blind + ')';
      badge.className = 'blind-status blind-hit';
    }} else {{
      badge.textContent = '✗ 盲答=' + blind + ' vs 金标=' + gold;
      badge.className = 'blind-status blind-miss';
    }}
  }}
}}
function updateProgress() {{
  let lockedCnt = 0, done = 0, blindHits = 0;
  const cards = document.querySelectorAll('.card');
  cards.forEach(c => {{
    const lk = isCardLocked(c);
    const ok = isCardDone(c);
    c.classList.toggle('done', ok);
    c.classList.toggle('hidden-filter', onlyIncomplete && ok);
    if (lk) {{
      lockedCnt++;
      if (c.dataset.blind === getGold(c)) blindHits++;
    }}
    if (ok) done++;
  }});
  const pct = lockedCnt > 0 ? (blindHits * 100 / lockedCnt).toFixed(1) + '%' : '--';
  document.getElementById('progress').textContent = '已导入锁定盲答: ' + lockedCnt + ' / ' + cards.length + ' | 已完成审核: ' + done + ' / ' + cards.length + ' | 盲答正确: ' + blindHits + '/' + lockedCnt + ' (' + pct + ')';
}}
function toggleIncomplete() {{
  onlyIncomplete = !onlyIncomplete;
  document.getElementById('filter_btn').textContent = onlyIncomplete ? '显示全部 / Show All' : '仅看未完成 / Incomplete Only';
  updateProgress();
}}
function resetAllCards() {{
  document.querySelectorAll('.card').forEach(c => {{
    c.dataset.locked = '0';
    c.dataset.blind = '';
    c.classList.remove('done', 'hidden-filter');
    c.querySelectorAll('input[type="radio"]').forEach(inp => {{ inp.checked = false; inp.disabled = true; }});
    const note = c.querySelector('.note-inp');
    if (note) {{ note.value = ''; note.disabled = true; }}
    syncCardAuditUI(c);
  }});
}}
function saveDraftFor(annId) {{
  if (!annId) return;
  const data = {{ annotator: annId, assignment_sha256: ASSIGNMENT_SHA256, votes: {{}} }};
  document.querySelectorAll('.card').forEach(c => {{
    data.votes[c.dataset.bid] = {{
      locked: c.dataset.locked === '1',
      blind_choice: c.dataset.blind || null,
      vis_req: getChoice(c, 'vis_req'),
      gt_ok: getChoice(c, 'gt_ok'),
      nat_ok: getChoice(c, 'nat_ok'),
      note: (c.querySelector('.note-inp') || {{value: ''}}).value,
    }};
  }});
  try {{
    localStorage.setItem(storageKeyFor(annId), JSON.stringify(data));
    clearStorageError();
  }} catch (e) {{
    reportStorageError(e);
  }}
}}
function saveDraft() {{ if (currentAnnotator) saveDraftFor(currentAnnotator); }}
function onVote() {{ updateProgress(); saveDraft(); }}
function applyDraftObj(data) {{
  document.querySelectorAll('.card').forEach(c => {{
    const v = (data.votes || {{}})[c.dataset.bid];
    if (!v) return;
    c.dataset.locked = (v.locked && v.blind_choice) ? '1' : '0';
    c.dataset.blind = (v.locked && v.blind_choice) ? String(v.blind_choice) : '';
    syncCardAuditUI(c);
    if (isCardLocked(c)) {{
      ['vis_req', 'gt_ok', 'nat_ok'].forEach(cls => {{
        if (v[cls]) {{
          const inp = c.querySelector('input.' + cls + '[value="' + v[cls] + '"]');
          if (inp) inp.checked = true;
        }}
      }});
      if (v.note && c.querySelector('.note-inp')) c.querySelector('.note-inp').value = v.note;
    }}
  }});
  updateProgress();
}}
function boolToYesNo(v) {{ return v === true ? 'yes' : (v === false ? 'no' : null); }}
function importJson(ev) {{
  const file = ev.target.files && ev.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {{
    try {{
      const obj = JSON.parse(reader.result);
      const isStage1 = obj.workbench === 'causalvismem_v21_100qa_stage1_blind' && obj.stage === 1;
      const isStage2 = obj.workbench === 'causalvismem_v21_100qa' && obj.stage === 2;
      if ((!isStage1 && !isStage2) || !Array.isArray(obj.ratings)) {{
        alert('导入失败：请导入 100-QA 的 Stage-1 盲答 JSON 或 Stage-2 审核 JSON！ / Invalid 100-QA JSON.');
        return;
      }}
      if (obj.assignment_sha256 !== ASSIGNMENT_SHA256) {{
        alert('导入失败：assignment_sha256 与当前审核工作台不匹配！ / Assignment fingerprint mismatch.');
        return;
      }}
      const impAnn = (obj.annotator || '').trim();
      if (!impAnn) {{
        alert('导入失败：JSON 中缺少有效的 annotator ID！ / Missing annotator ID in JSON.');
        return;
      }}
      const cardIds = new Set(Array.from(document.querySelectorAll('.card')).map(c => c.dataset.bid));
      // Collect existing permanently locked blind answers from localStorage AND active DOM (if same annotator)
      let prevVotes = {{}};
      try {{
        const prevRaw = localStorage.getItem(storageKeyFor(impAnn));
        if (prevRaw) prevVotes = (JSON.parse(prevRaw).votes) || {{}};
      }} catch (e) {{}}
      if (currentAnnotator && currentAnnotator.toLowerCase() === impAnn.toLowerCase()) {{
        document.querySelectorAll('.card').forEach(c => {{
          if (isCardLocked(c)) {{
            const bid = c.dataset.bid;
            prevVotes[bid] = Object.assign({{}}, prevVotes[bid] || {{}}, {{
              locked: true,
              blind_choice: c.dataset.blind
            }});
          }}
        }});
      }}

      const votes = {{}};
      const seen = new Set();
      let matched = 0, lockedCnt = 0;
      for (const r of obj.ratings) {{
        const bid = r && r.blind_id;
        if (typeof bid !== 'string' || !cardIds.has(bid) || seen.has(bid)) {{
          alert('导入失败：存在未知或重复的 blind_id（' + bid + '）！ / Invalid or duplicate blind_id.');
          return;
        }}
        if ((r.question_id !== undefined && r.question_id !== null) || (r.pair_id !== undefined && r.pair_id !== null)) {{
          alert('导入被拒绝：Stage-2 仅接受盲化 blind_id 记录，拒绝携带外部 canonical ID（' + bid + '）！ / Import rejected: external canonical ID not accepted.');
          return;
        }}
        seen.add(bid);
        matched++;
        const lk = isStage1 ? (r.locked === true && typeof r.blind_choice === 'string') : (r.revealed === true && typeof r.blind_choice === 'string');
        if (lk && !VALID_CHOICES.has(r.blind_choice)) {{
          alert('导入失败：题目 ' + bid + ' 的盲答选项无效！ / Invalid blind choice.');
          return;
        }}
        const prev = prevVotes[bid] || {{}};
        const prevLocked = !!(prev.locked && prev.blind_choice);
        // IMMUTABILITY GUARD: NEVER allow overwriting or unlocking a previously locked blind answer after gold reveal!
        if (prevLocked && (!lk || r.blind_choice !== prev.blind_choice)) {{
          alert('导入被拒绝：题目 ' + bid + ' 已锁定盲答（' + prev.blind_choice + '），严禁在揭晓金标后替换或解锁盲答！ / Import rejected: locked blind answer cannot be overwritten after gold reveal.');
          return;
        }}
        if (lk) lockedCnt++;
        votes[bid] = {{
          locked: lk,
          blind_choice: lk ? r.blind_choice : null,
          vis_req: isStage1 ? (prev.vis_req || null) : boolToYesNo(r.visual_indispensable),
          gt_ok: isStage1 ? (prev.gt_ok || null) : boolToYesNo(r.gt_correct),
          nat_ok: isStage1 ? (prev.nat_ok || null) : boolToYesNo(r.natural),
          note: (r.note || prev.note || '')
        }};
      }}
      // Also guard against omitting a previously locked card in a partial re-import
      for (const [bid, prev] of Object.entries(prevVotes)) {{
        if (prev && prev.locked && prev.blind_choice && !votes[bid]) {{
          alert('导入被拒绝：缺少本机已锁定盲答的题目 ' + bid + '！ / Import rejected: missing previously locked item ' + bid + '.');
          return;
        }}
      }}
      if (matched === 0) {{
        alert('导入失败：JSON 中没有任何题号与当前工作台匹配！ / No matching item IDs.');
        return;
      }}
      resetAllCards();
      currentAnnotator = impAnn;
      document.getElementById('ann_id').value = impAnn;
      applyDraftObj({{ annotator: impAnn, votes }});
      saveDraftFor(impAnn);
      alert('已成功导入 ' + matched + ' 题（其中已锁定盲答 ' + lockedCnt + ' 题，标注员：' + impAnn + '）！');
    }} catch (err) {{
      alert('JSON 解析失败：' + err);
    }}
    ev.target.value = '';
  }};
  reader.readAsText(file, 'utf-8');
}}
function toBoolOrNull(v) {{ return v === null ? null : (v === 'yes'); }}
function exportRatings() {{
  if (!currentAnnotator) {{
    alert('请先点击顶部“导入 Stage-1 盲答 JSON”导入你的盲答文件！ / Please import your Stage-1 blind JSON first.');
    return;
  }}
  const cards = document.querySelectorAll('.card');
  const out = {{
    workbench: 'causalvismem_v21_100qa',
    stage: 2,
    assignment_sha256: ASSIGNMENT_SHA256,
    annotator: currentAnnotator,
    ratings: []
  }};
  let missing = 0;
  cards.forEach(c => {{
    const isRev = isCardLocked(c);
    const blind = isRev ? c.dataset.blind : null;
    const gold = getGold(c);
    if (!isCardDone(c)) missing++;
    const vis = isRev ? toBoolOrNull(getChoice(c, 'vis_req')) : null;
    const gt = isRev ? toBoolOrNull(getChoice(c, 'gt_ok')) : null;
    const nat = isRev ? toBoolOrNull(getChoice(c, 'nat_ok')) : null;
    const approved = (!isRev || vis === null || gt === null || nat === null) ? null : (vis && gt && nat);
    out.ratings.push({{
      blind_id: c.dataset.bid,
      has_cf_overlap: false,
      revealed: isRev,
      gold_choice: isRev ? gold : null,
      blind_choice: isRev ? blind : null,
      draft_blind_choice: null,
      blind_correct: (isRev && blind !== null) ? (blind === gold) : null,
      visual_indispensable: vis,
      gt_correct: gt,
      natural: nat,
      cf_valid: null,
      approved: approved,
      note: isRev ? (c.querySelector('.note-inp') || {{value: ''}}).value.trim() : ''
    }});
  }});
  if (missing > 0 && !confirm('还有 ' + missing + ' 题未完成审核（未锁定/未评项将导出为 null），确定仍要导出吗？ / ' + missing + ' items incomplete. Export anyway?')) return;
  const blob = new Blob([JSON.stringify(out, null, 2)], {{type: 'application/json'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = safeFilenameWithHash(out.annotator) + '_v21_100qa_ratings.json';
  a.click();
}}
window.addEventListener('DOMContentLoaded', () => {{ resetAllCards(); updateProgress(); }});
</script>
</body>
</html>
"""


def export_validation_pack(
    release_dir: Path,
    out_dir: Path,
    n_total: int = 100,
    seed: int = 42,
    perm_seed: Optional[int] = None,
) -> Path:
    """Export strictly Non-CF `n_total`-QA workbenches: Opaque-ID Stage-1 Blind HTML + Stage-2 Audit HTML + Zero-Leak Blind Pack + Coordinator Key."""
    all_items = _load_all_items(release_dir)
    if not all_items:
        raise FileNotFoundError(f"No verified QA items found in {release_dir}")

    non_cf_items = [it for it in all_items if it["cf"] is None]
    if len(non_cf_items) < n_total:
        raise ValueError(f"Requested {n_total} Non-CF items, but only {len(non_cf_items)} Non-CF items exist in {release_dir}.")

    selected = _select_stratified_unique_frames(non_cf_items, n_total, seed)
    blind_pack, coord_key = _build_100qa_blind_and_key(selected, selection_seed=seed, perm_seed=perm_seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    pack_json = out_dir / "human_validation_100qa_v21_pack.json"
    pack_json.write_text(json.dumps(blind_pack, indent=2, ensure_ascii=False), encoding="utf-8")

    key_json = out_dir / "coordinator_key_100qa_v21.json"
    key_json.write_text(json.dumps(coord_key, indent=2, ensure_ascii=False), encoding="utf-8")

    stage1_path = out_dir / "human_validation_100qa_v21.html"
    stage1_path.write_text(_render_100qa_stage1_html(blind_pack, coord_key), encoding="utf-8")

    stage2_path = out_dir / "human_validation_100qa_v21_stage2_audit.html"
    stage2_path.write_text(_render_100qa_stage2_html(blind_pack, coord_key), encoding="utf-8")
    return stage1_path


# ==============================================================================
# CF Two-Stage Exporter (Opaque IDs + Fresh Permutation + Tamper Lock)
# ==============================================================================

def _build_cf_blind_and_key(
    ordered_items: List[Dict[str, Any]],
    *,
    selection_seed: int,
    perm_seed: Optional[int],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    perm_rng: Any = random.Random(perm_seed) if perm_seed is not None else secrets.SystemRandom()
    blind_items: List[Dict[str, Any]] = []
    key_items: Dict[str, Dict[str, Any]] = {}

    for idx, it in enumerate(ordered_items, 1):
        q = it["qa"]
        cf = it["cf"]
        bid = f"CF-{idx:03d}"
        itype = cf.get("intervention_type", "image_swap")
        disp_choices, disp_to_canon, canon_to_disp = _permute_choices(q["choices"], perm_rng)
        disp_go = canon_to_disp[cf["original_choice"]]
        disp_gc = canon_to_disp[cf["counterfactual_choice"]]

        cf_view: Dict[str, Any] = {
            "intervention_type": itype,
            "target_session_id": cf.get("target_session_id"),
            "original_image_rel": cf.get("original_image_rel") if itype == "image_swap" else None,
            "counterfactual_image_rel": cf.get("counterfactual_image_rel") if itype == "image_swap" else None,
        }
        if itype == "feedback_flip":
            cf_view["flipped_sessions_data"] = _compute_flipped_sessions_data(
                q["scenario_id"], it["evidence_sessions_data"], cf
            )
        b_sess, b_frames, b_qimg, b_cf_view, slot_to_rel = _blind_item_image_paths(
            it["evidence_sessions_data"],
            list(q["evidence_frames"]),
            q.get("query_image_rel"),
            cf_view=cf_view,
        )

        blind_items.append(
            {
                "blind_id": bid,
                "domain": q["domain"],
                "project_name": it.get("project_name") or "",
                "intervention_type": itype,
                "question": q["question"],
                "choices": disp_choices,
                "evidence_frames": b_frames,
                "query_image_rel": b_qimg,
                "evidence_sessions_data": b_sess,
                "cf_view": b_cf_view,
            }
        )
        key_items[bid] = {
            "blind_id": bid,
            "pair_id": cf["pair_id"],
            "question_id": q["question_id"],
            "scenario_id": q["scenario_id"],
            "domain": q["domain"],
            "task_type": q["task_type"],
            "subtask": q.get("subtask"),
            "intervention_type": itype,
            "canonical_gold_orig": cf["original_choice"],
            "canonical_gold_cf": cf["counterfactual_choice"],
            "display_gold_orig": disp_go,
            "display_gold_cf": disp_gc,
            "display_to_canonical": disp_to_canon,
            "canonical_to_display": canon_to_disp,
            "image_slot_map": slot_to_rel,
        }

    assignment_sha = _compute_assignment_sha256("causalvismem_v21_cf", blind_items)
    blind_pack = {
        "schema_version": "CausalVisMem-v2.1-BlindPack",
        "workbench": "causalvismem_v21_cf",
        "stage1_workbench": "causalvismem_v21_cf_stage1_blind",
        "assignment_sha256": assignment_sha,
        "n_items": len(blind_items),
        "items": blind_items,
    }
    coord_key = {
        "schema_version": "CausalVisMem-v2.1-CoordinatorKey",
        "workbench": "causalvismem_v21_cf",
        "stage1_workbench": "causalvismem_v21_cf_stage1_blind",
        "assignment_sha256": assignment_sha,
        "selection_seed": selection_seed,
        "perm_mode": "seeded_prng" if perm_seed is not None else "per_item_csprng",
        "perm_seed": perm_seed,
        "n_items": len(blind_items),
        "items": key_items,
    }
    return blind_pack, coord_key


def _build_cf_card_media(item: Dict[str, Any], slot_map: Optional[Dict[str, str]] = None) -> Tuple[str, str, str]:
    smap = slot_map or {}
    cf_view = item["cf_view"]
    itype = cf_view.get("intervention_type", "image_swap")
    label_map, _, ordered_frames = _build_neutral_frame_labels(item["evidence_sessions_data"])
    dialogue_html = _render_dialogue_html(item["evidence_sessions_data"], label_map)

    gallery_frames = list(ordered_frames)
    for ef in item["evidence_frames"]:
        if ef not in gallery_frames:
            gallery_frames.append(ef)

    swap_orig_rel = cf_view.get("original_image_rel") if itype == "image_swap" else None
    orig_imgs = ""
    for i_ef, r in enumerate(gallery_frames, 1):
        lbl = label_map.get(r, f"证据图 / Photo #{i_ef}")
        real_r = smap.get(r, r)
        if swap_orig_rel and r == swap_orig_rel:
            orig_imgs += (
                f'<figure class="swap-target"><img src="{_img_data_uri(real_r)}" onclick="openZoom(this)" title="点击放大查看高清原图 / Click to zoom" />'
                f'<figcaption>【将被替换的原图 / TARGET TO REPLACE】{html.escape(lbl)}</figcaption></figure>'
            )
        else:
            orig_imgs += (
                f'<figure><img src="{_img_data_uri(real_r)}" onclick="openZoom(this)" title="点击放大查看高清原图 / Click to zoom" />'
                f'<figcaption>原历史照片 / Orig: {html.escape(lbl)}</figcaption></figure>'
            )
    if item.get("query_image_rel"):
        real_q = smap.get(item["query_image_rel"], item["query_image_rel"])
        orig_imgs += (
            f'<figure class="query"><img src="{_img_data_uri(real_q)}" onclick="openZoom(this)" title="点击放大查看高清原图 / Click to zoom" />'
            f'<figcaption>未见查询照片 / Unseen Query Photo (Current Test Frame)</figcaption></figure>'
        )

    if itype == "feedback_flip":
        flipped_html = _render_flipped_sessions_html_from_resolved(cf_view["flipped_sessions_data"], label_map)
        cf_blind_panel = (
            f'<div class="cf-box"><b>【反事实干预：用户历史反馈翻转 / Counterfactual Intervention: Feedback Flip】</b>'
            f'（以下为与模型评测 100% 一致的翻转后完整会话——含同步改写的助手确认轮；橙色高亮为变化回合）'
            f'{flipped_html}</div>'
        )
    else:
        tgt_lbl = label_map.get(swap_orig_rel or "", f"Session {cf_view.get('target_session_id')} Photo")
        real_cf = smap.get(cf_view["counterfactual_image_rel"], cf_view["counterfactual_image_rel"])
        cf_blind_panel = (
            f'<div class="cf-box"><b>【反事实干预：单帧图片替换 / Counterfactual Intervention: Image Swap】</b>'
            f'（仅将上方红框标出的 <b>{html.escape(tgt_lbl)}</b> 替换为下方这张照片，其他照片、对话文字与问题完全不变）'
            f'<div class="imgs"><figure class="cf"><img src="{_img_data_uri(real_cf)}" onclick="openZoom(this)" title="点击放大查看高清原图 / Click to zoom" />'
            f'<figcaption>替换后新照片 / Swapped Replacement for {html.escape(tgt_lbl)}</figcaption></figure></div></div>'
        )
    return dialogue_html, orig_imgs, cf_blind_panel


def _render_cf_stage1_html(blind_pack: Dict[str, Any], coord_key: Optional[Dict[str, Any]] = None) -> str:
    """Render 100% GOLD-FREE, OPAQUE-ID Stage-1 Blind CF HTML."""
    items = blind_pack["items"]
    key_items = (coord_key or {}).get("items", {})
    assignment_sha = blind_pack["assignment_sha256"]
    n_sw = sum(1 for it in items if it["intervention_type"] == "image_swap")
    n_fl = sum(1 for it in items if it["intervention_type"] == "feedback_flip")
    cards_html: List[str] = []

    for idx, item in enumerate(items, 1):
        raw_bid = item["blind_id"]
        bid = html.escape(raw_bid)
        proj = html.escape(item.get("project_name") or "")
        proj_badge = f' | <span class="proj-pill">{proj}</span>' if proj else ""
        itype = item["intervention_type"]
        dialogue_html, orig_imgs, cf_blind_panel = _build_cf_card_media(
            item, key_items.get(raw_bid, {}).get("image_slot_map")
        )

        opts_orig = "".join(
            f'<label class="blind-opt"><input type="radio" name="orig_{idx}" class="blind_orig" value="{k}" onchange="onBlindSelect()" /> '
            f'<b>{k}.</b> {html.escape(item["choices"][k])}</label>'
            for k in LETTERS
        ) + (
            f'<label class="blind-opt unsure-opt"><input type="radio" name="orig_{idx}" class="blind_orig" value="UNSURE" onchange="onBlindSelect()" /> '
            f'<b>[均不适用 / None of A–D applies]</b>（仅当 A–D 全部不成立时选）</label>'
        )
        opts_cf = "".join(
            f'<label class="blind-opt"><input type="radio" name="cf_{idx}" class="blind_cf" value="{k}" onchange="onBlindSelect()" /> '
            f'<b>{k}.</b> {html.escape(item["choices"][k])}</label>'
            for k in LETTERS
        ) + (
            f'<label class="blind-opt unsure-opt"><input type="radio" name="cf_{idx}" class="blind_cf" value="UNSURE" onchange="onBlindSelect()" /> '
            f'<b>[均不适用 / None of A–D applies]</b>（仅当 A–D 全部不成立时选）</label>'
        )

        # Strictly ZERO canonical IDs, ZERO gold fields, ZERO task_type, ZERO subtask!
        cards_html.append(
            f"""
            <div class="card" data-bid="{bid}" data-itype="{html.escape(itype)}">
              <div class="meta">#{idx}/{len(items)} | <b>{bid}</b>{proj_badge} | 干预类型: <b>{html.escape(itype)}</b> | 领域: {html.escape(item['domain'])}</div>
              <details open><summary><b>原证据会话对话 / Original Evidence Dialogue</b>（点击任意照片可全屏放大）</summary>{dialogue_html}</details>
              <div class="imgs">{orig_imgs}</div>
              {cf_blind_panel}
              <p style="font-size:15px;"><b>问题 Q:</b> {html.escape(item['question'])}</p>

              <div class="stage-box stage1">
                <div class="stage-title">第一阶段：成对盲答 / Stage 1: Paired Blind Answers（本页采用盲化题号与独立乱序选项，不含任何参考答案）</div>
                <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">
                  <div><b>A. 原场景下你的盲答 / Blind Answer (Original):</b>{opts_orig}</div>
                  <div><b>B. 反事实干预后你的盲答 / Blind Answer (Counterfactual):</b>{opts_cf}</div>
                </div>
                <input class="note-inp" type="text" placeholder="可选盲答备注 / Optional note" oninput="saveDraft()" />
                <div><button class="lock-btn" onclick="lockCard(this)">🔒 锁定本对成对盲答 / Lock Paired Blind Answers</button></div>
              </div>
            </div>
            """
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>CausalVisMem v2.1 第一阶段：反事实成对盲答工作台 ({len(items)} Pairs / Stage 1 Blind)</title>
<style>{COMMON_CSS}</style>
</head>
<body>
  <div class="topbar">
    <div>
      <b>CausalVisMem v2.1 Stage 1 反事实盲答 ({len(items)} Pairs)</b> &nbsp;|&nbsp;
      标注员 ID: <input id="ann_id" value="" placeholder="输入ID (如 sui)" onchange="onAnnotatorChange()" /> &nbsp;|&nbsp;
      <span id="progress">已锁定盲答: 0 / {len(items)} (已选未锁: 0)</span>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;">
      <button class="sec" onclick="document.getElementById('import_file').click()">导入 Stage-1 续填 / Import</button>
      <input type="file" id="import_file" accept=".json" style="display:none" onchange="importBlind(event)" />
      <button class="sec" id="filter_btn" onclick="toggleIncomplete()">仅看未锁定 / Unlocked Only</button>
      <button class="sec" onclick="lockAllSelected()">🔒 一键锁定全部已选 / Lock All Selected</button>
      <button onclick="exportBlind()">导出 Stage-1 盲答 JSON / Export Blind JSON</button>
    </div>
  </div>
  <div id="storage-warn" class="storage-warn"></div>
  <div class="guide">
    <h3>📋 第一阶段：全量 {len(items)} 对反事实（{n_sw} Image-Swap + {n_fl} Feedback-Flip）成对盲答说明</h3>
    1. <b>填写 ID 并独立成对盲答</b>：先在顶部填写你的<b>标注员 ID</b>；红框标出了图片替换对中的被替换照片，橙色高亮标出了反馈翻转对中的变化回合（<b>点击任意照片可全屏放大</b>）。请先在左侧选择<b>原场景答案</b>、右侧选择<b>反事实干预后的答案</b>，点击<b>锁定本对成对盲答</b>；<br/>
    2. <b>提交留档后再进入第二阶段</b>：本页采用盲化编号（<code>CF-001 ~ CF-{len(items):03d}</code>）与独立乱序选项，完全不含参考答案与任务标签。全部锁定后点击右上角<b>导出 Stage-1 盲答 JSON</b>并先保存留档，随后导入第二阶段审核页（<code>human_validation_cf_v21_stage2_audit.html</code>）完成四项质量核验。
  </div>
  {"".join(cards_html)}
  <p style="text-align:center;margin:24px 0;"><button onclick="exportBlind()">导出 Stage-1 盲答 JSON / Export Blind JSON</button></p>
  {LIGHTBOX_HTML}
<script>
const ASSIGNMENT_SHA256 = '{assignment_sha}';
const STORAGE_PREFIX = 'causalvismem_v21_s1_cf_' + ASSIGNMENT_SHA256.slice(0, 12) + '_ann::';
let currentAnnotator = '';
let onlyIncomplete = false;
{COMMON_UTIL_JS}
function storageKeyFor(annId) {{ return STORAGE_PREFIX + encodeURIComponent((annId || '').trim().toLowerCase()); }}
function ensureAnnotatorId() {{
  const typed = (document.getElementById('ann_id').value || '').trim();
  if (!typed) {{
    alert('请先在顶部输入你的标注员 ID（例如姓名拼音），以独立隔离并自动保存进度！ / Please enter your Annotator ID first.');
    document.getElementById('ann_id').focus();
    return false;
  }}
  if (!currentAnnotator) {{
    let hasSaved = false;
    try {{ hasSaved = !!localStorage.getItem(storageKeyFor(typed)); }} catch (e) {{}}
    if (hasSaved) loadDraftFor(typed);
    else {{ currentAnnotator = typed; saveDraftFor(typed); }}
  }} else if (typed !== currentAnnotator) {{
    saveDraftFor(currentAnnotator);
    loadDraftFor(typed);
  }} else {{
    currentAnnotator = typed;
  }}
  return true;
}}
function getChoice(card, cls) {{
  const el = card.querySelector('input.' + cls + ':checked');
  return el ? el.value : null;
}}
function isCardLocked(c) {{
  return c.dataset.locked === '1' && !!getChoice(c, 'blind_orig') && !!getChoice(c, 'blind_cf');
}}
function applyCardLockUI(card, locked) {{
  card.dataset.locked = locked ? '1' : '0';
  card.querySelectorAll('input.blind_orig, input.blind_cf').forEach(inp => inp.disabled = locked);
  const btn = card.querySelector('.lock-btn');
  if (btn) {{
    btn.disabled = locked;
    btn.textContent = locked ? '✓ 已锁定成对盲答 / Paired Blind Answers Locked' : '🔒 锁定本对成对盲答 / Lock Paired Blind Answers';
  }}
}}
function lockCard(btn) {{
  if (!ensureAnnotatorId()) return;
  const card = btn.closest('.card');
  if (!getChoice(card, 'blind_orig') || !getChoice(card, 'blind_cf')) {{
    alert('请先完成左右两边的盲答选择！ / Please select both Original and Counterfactual blind answers first.');
    return;
  }}
  applyCardLockUI(card, true);
  updateProgress();
  saveDraft();
}}
function lockAllSelected() {{
  if (!ensureAnnotatorId()) return;
  let newlyLocked = 0;
  document.querySelectorAll('.card').forEach(c => {{
    if (c.dataset.locked !== '1' && getChoice(c, 'blind_orig') && getChoice(c, 'blind_cf')) {{
      applyCardLockUI(c, true);
      newlyLocked++;
    }}
  }});
  updateProgress();
  saveDraft();
  if (newlyLocked === 0) alert('当前没有可锁定的“左右均已选但未锁”的对。 / No newly selected unlocked pairs to lock.');
}}
function onBlindSelect() {{
  const typed = (document.getElementById('ann_id').value || '').trim();
  if (typed) {{ currentAnnotator = typed; saveDraft(); }}
  updateProgress();
}}
function updateProgress() {{
  let lockedCnt = 0, selectedUnlocked = 0;
  const cards = document.querySelectorAll('.card');
  cards.forEach(c => {{
    const lk = isCardLocked(c);
    c.classList.toggle('done', lk);
    c.classList.toggle('hidden-filter', onlyIncomplete && lk);
    if (lk) lockedCnt++;
    else if (getChoice(c, 'blind_orig') && getChoice(c, 'blind_cf')) selectedUnlocked++;
  }});
  document.getElementById('progress').textContent = '已锁定盲答: ' + lockedCnt + ' / ' + cards.length + ' (已选未锁: ' + selectedUnlocked + ')';
}}
function toggleIncomplete() {{
  onlyIncomplete = !onlyIncomplete;
  document.getElementById('filter_btn').textContent = onlyIncomplete ? '显示全部 / Show All' : '仅看未锁定 / Unlocked Only';
  updateProgress();
}}
function resetAllCards() {{
  document.querySelectorAll('.card').forEach(c => {{
    c.classList.remove('done', 'hidden-filter');
    c.querySelectorAll('input[type="radio"]').forEach(inp => {{ inp.checked = false; inp.disabled = false; }});
    applyCardLockUI(c, false);
    const note = c.querySelector('.note-inp');
    if (note) note.value = '';
  }});
}}
function saveDraftFor(annId) {{
  if (!annId) return;
  const data = {{ annotator: annId, assignment_sha256: ASSIGNMENT_SHA256, votes: {{}} }};
  document.querySelectorAll('.card').forEach(c => {{
    data.votes[c.dataset.bid] = {{
      blind_orig: getChoice(c, 'blind_orig'),
      blind_cf: getChoice(c, 'blind_cf'),
      locked: c.dataset.locked === '1',
      note: (c.querySelector('.note-inp') || {{value: ''}}).value,
    }};
  }});
  try {{
    localStorage.setItem(storageKeyFor(annId), JSON.stringify(data));
    clearStorageError();
  }} catch (e) {{
    reportStorageError(e);
  }}
}}
function saveDraft() {{ if (currentAnnotator) saveDraftFor(currentAnnotator); }}
function applyDraftObj(data) {{
  document.querySelectorAll('.card').forEach(c => {{
    const v = (data.votes || {{}})[c.dataset.bid];
    if (!v) return;
    if (v.blind_orig && VALID_CHOICES.has(v.blind_orig)) {{ const el = c.querySelector('input.blind_orig[value="' + v.blind_orig + '"]'); if (el) el.checked = true; }}
    if (v.blind_cf && VALID_CHOICES.has(v.blind_cf)) {{ const el = c.querySelector('input.blind_cf[value="' + v.blind_cf + '"]'); if (el) el.checked = true; }}
    if (v.locked && v.blind_orig && v.blind_cf && VALID_CHOICES.has(v.blind_orig) && VALID_CHOICES.has(v.blind_cf)) applyCardLockUI(c, true);
    if (v.note && c.querySelector('.note-inp')) c.querySelector('.note-inp').value = v.note;
  }});
  updateProgress();
}}
function loadDraftFor(annId) {{
  resetAllCards();
  currentAnnotator = annId;
  document.getElementById('ann_id').value = annId;
  if (!annId) {{ updateProgress(); return; }}
  try {{
    const raw = localStorage.getItem(storageKeyFor(annId));
    if (raw) applyDraftObj(JSON.parse(raw));
    else updateProgress();
  }} catch (e) {{
    reportStorageError(e);
    updateProgress();
  }}
}}
function onAnnotatorChange() {{
  const nextAnn = (document.getElementById('ann_id').value || '').trim();
  if (!nextAnn) {{
    if (currentAnnotator) saveDraftFor(currentAnnotator);
    loadDraftFor('');
    return;
  }}
  if (!currentAnnotator) {{
    let hasSaved = false;
    try {{ hasSaved = !!localStorage.getItem(storageKeyFor(nextAnn)); }} catch (e) {{}}
    if (hasSaved) loadDraftFor(nextAnn);
    else {{ currentAnnotator = nextAnn; saveDraftFor(nextAnn); }}
    return;
  }}
  if (nextAnn === currentAnnotator) {{
    saveDraftFor(currentAnnotator);
    return;
  }}
  saveDraftFor(currentAnnotator);
  loadDraftFor(nextAnn);
}}
function loadDraft() {{
  const initAnn = (document.getElementById('ann_id').value || '').trim();
  loadDraftFor(initAnn);
}}
function importBlind(ev) {{
  const file = ev.target.files && ev.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {{
    try {{
      const obj = JSON.parse(reader.result);
      if (obj.workbench !== 'causalvismem_v21_cf_stage1_blind' || obj.stage !== 1 || !Array.isArray(obj.ratings)) {{
        alert('导入失败：JSON 不是 CF Stage-1 盲答文件！ / Invalid CF Stage-1 blind JSON.');
        return;
      }}
      if (obj.assignment_sha256 !== ASSIGNMENT_SHA256) {{
        alert('导入失败：assignment_sha256 与当前盲答工作台不匹配！ / Assignment fingerprint mismatch.');
        return;
      }}
      const cardMap = new Map(Array.from(document.querySelectorAll('.card')).map(c => [c.dataset.bid, c]));
      const votes = {{}};
      const seen = new Set();
      let matched = 0;
      for (const r of obj.ratings) {{
        const bid = r && r.blind_id;
        if (typeof bid !== 'string' || !cardMap.has(bid) || seen.has(bid)) {{
          alert('导入失败：存在未知或重复的 blind_id（' + bid + '）！ / Invalid or duplicate blind_id.');
          return;
        }}
        if ((r.question_id !== undefined && r.question_id !== null) || (r.pair_id !== undefined && r.pair_id !== null)) {{
          alert('导入被拒绝：CF Stage-1 仅接受盲化 blind_id 记录，拒绝携带外部 canonical ID（' + bid + '）！ / Import rejected: external canonical ID not accepted.');
          return;
        }}
        const card = cardMap.get(bid);
        if (r.intervention_type && r.intervention_type !== card.dataset.itype) {{
          alert('导入失败：' + bid + ' 的 intervention_type 不匹配！ / Intervention type mismatch.');
          return;
        }}
        seen.add(bid);
        matched++;
        const bo = r.blind_orig || r.draft_blind_orig || null;
        const bc = r.blind_cf || r.draft_blind_cf || null;
        if ((bo !== null && !VALID_CHOICES.has(bo)) || (bc !== null && !VALID_CHOICES.has(bc))) {{
          alert('导入失败：' + bid + ' 包含非法选项值！ / Invalid choice value.');
          return;
        }}
        votes[bid] = {{
          blind_orig: bo,
          blind_cf: bc,
          locked: !!(r.locked === true && bo && bc),
          note: r.note || ''
        }};
      }}
      if (matched === 0) {{
        alert('导入失败：JSON 中没有任何题号与当前工作台匹配（当前进度已保留）！ / No matching pair IDs.');
        return;
      }}
      const impAnn = (obj.annotator || '').trim() || currentAnnotator;
      resetAllCards();
      currentAnnotator = impAnn;
      document.getElementById('ann_id').value = impAnn;
      applyDraftObj({{ annotator: impAnn, votes }});
      saveDraftFor(impAnn);
      alert('已成功导入 ' + matched + ' 对 Stage-1 盲答进度（标注员：' + impAnn + '）！');
    }} catch (err) {{
      alert('JSON 解析失败：' + err);
    }}
    ev.target.value = '';
  }};
  reader.readAsText(file, 'utf-8');
}}
function exportBlind() {{
  if (!ensureAnnotatorId()) return;
  const cards = document.querySelectorAll('.card');
  const out = {{
    workbench: 'causalvismem_v21_cf_stage1_blind',
    stage: 1,
    assignment_sha256: ASSIGNMENT_SHA256,
    annotator: currentAnnotator,
    ratings: []
  }};
  let unlocked = 0;
  cards.forEach(c => {{
    const isLk = isCardLocked(c);
    if (!isLk) unlocked++;
    const bo = getChoice(c, 'blind_orig');
    const bc = getChoice(c, 'blind_cf');
    out.ratings.push({{
      blind_id: c.dataset.bid,
      intervention_type: c.dataset.itype,
      locked: isLk,
      blind_orig: isLk ? bo : null,
      blind_cf: isLk ? bc : null,
      draft_blind_orig: isLk ? null : bo,
      draft_blind_cf: isLk ? null : bc,
      note: (c.querySelector('.note-inp') || {{value: ''}}).value.trim()
    }});
  }});
  if (unlocked > 0 && !confirm('还有 ' + unlocked + ' 对未锁定盲答（未锁定对将导出为 locked:false），确定仍要导出吗？ / ' + unlocked + ' pairs unlocked. Export anyway?')) return;
  const blob = new Blob([JSON.stringify(out, null, 2)], {{type: 'application/json'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = safeFilenameWithHash(out.annotator) + '_v21_cf_stage1_blind.json';
  a.click();
}}
window.addEventListener('DOMContentLoaded', loadDraft);
</script>
</body>
</html>
"""


def _render_cf_stage2_html(blind_pack: Dict[str, Any], coord_key: Dict[str, Any]) -> str:
    """Render Coordinator-Held Stage-2 CF Gold Audit HTML (rejects post-reveal overwrite & mismatched IDs!)."""
    items = blind_pack["items"]
    key_items = coord_key["items"]
    assignment_sha = blind_pack["assignment_sha256"]
    cards_html: List[str] = []

    for idx, item in enumerate(items, 1):
        bid = item["blind_id"]
        kmeta = key_items[bid]
        bid_esc = html.escape(bid)
        proj = html.escape(item.get("project_name") or "")
        proj_badge = f' | <span class="proj-pill">{proj}</span>' if proj else ""
        itype = item["intervention_type"]
        dialogue_html, orig_imgs, cf_blind_panel = _build_cf_card_media(item, kmeta.get("image_slot_map"))
        opts_ro = "".join(
            f'<div style="margin:3px 0;font-size:13.5px;"><b>{k}.</b> {html.escape(item["choices"][k])}</div>'
            for k in LETTERS
        )

        def radio_row(cls: str, zh_title: str, en_desc: str) -> str:
            name = f"{cls}_{idx}"
            return (
                f'<div class="q-row"><span class="q-lbl"><b>{zh_title}</b><br/><span style="color:#475569;font-size:12px;">{en_desc}</span></span>'
                f'<span class="q-radios">'
                f'<label><input type="radio" name="{name}" class="{cls}" value="yes" onchange="onVote()" disabled /> 是 Yes</label>'
                f'<label><input type="radio" name="{name}" class="{cls}" value="no" onchange="onVote()" disabled /> 否 No</label>'
                f'</span></div>'
            )

        disp_go = kmeta["display_gold_orig"]
        disp_gc = kmeta["display_gold_cf"]
        go_b64 = base64.b64encode(disp_go.encode("ascii")).decode("ascii")
        gc_b64 = base64.b64encode(disp_gc.encode("ascii")).decode("ascii")
        cards_html.append(
            f"""
            <div class="card" data-bid="{bid_esc}" data-itype="{html.escape(itype)}" data-go="{go_b64}" data-gc="{gc_b64}" data-locked="0" data-bo="" data-bc="">
              <div class="meta">#{idx}/{len(items)} | <b>{bid_esc}</b>{proj_badge} | 干预类型: <b>{html.escape(itype)}</b> | 领域: {html.escape(item['domain'])} | 任务: {html.escape(kmeta['task_type'])}</div>
              <details><summary><b>原证据会话对话 / Original Evidence Dialogue</b>（点击展开查看；点击任意照片可全屏放大）</summary>{dialogue_html}</details>
              <div class="imgs">{orig_imgs}</div>
              {cf_blind_panel}
              <p style="font-size:15px;"><b>问题 Q:</b> {html.escape(item['question'])}</p>
              <div class="sess-box">{opts_ro}</div>

              <div class="stage-box audit-box waiting-import">
                <div class="stage-title">第二阶段：反事实金标与四项质量核验 / Stage 2: CF Gold Reveal &amp; Full Audit <span class="blind-status blind-pending">等待导入 Stage-1 盲答 JSON</span></div>
                <div class="imported-blind-box"><b>导入的 Stage-1 锁定成对盲答 / Imported Paired Blind Answers:</b> <span class="imported-blind-val">（未导入 / Not imported）</span></div>
                <div class="ref-banner">
                  <b>官方原金标 Orig GT:</b> <b>{disp_go}</b> ({html.escape(item['choices'].get(disp_go, ''))}) &nbsp;&rarr;&nbsp;
                  <b>官方反事实新金标 CF GT:</b> <b>{disp_gc}</b> ({html.escape(item['choices'].get(disp_gc, ''))})
                </div>
                {radio_row(
                    "vis_req",
                    "1. 视觉不可替代性（只看上面对话文字无法答出，必须看图才能判断）",
                    "Visually Indispensable: unsolvable from dialogue text alone; inspecting the photo(s) is strictly required.",
                )}
                {radio_row(
                    "orig_ok",
                    "2. 原场景金标准确无歧义（原图/原反馈确实唯一支持原金标）",
                    "Original GT Valid: the original evidence unambiguously supports the original choice.",
                )}
                {radio_row(
                    "nat_ok",
                    "3. 题目自然合理（题干与四个选项表述流畅、逻辑自洽、无明显硬伤）",
                    "Natural & Internally Consistent: question and options read naturally with no contradiction or artifacts.",
                )}
                {radio_row(
                    "cf_ok",
                    "4. 反事实翻转严格有效（干预后答案确实应当变为新金标，无视觉或文本冲突）",
                    "Counterfactual Flip Valid: the intervention cleanly flips the true answer to the counterfactual choice with no visual/text contradiction.",
                )}
                <input class="note-inp" type="text" placeholder="可选审核备注 / Optional audit note (如发现任何视觉冲突请直接写明)" oninput="saveDraft()" disabled />
              </div>
            </div>
            """
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>CausalVisMem v2.1 第二阶段：反事实四项金标核验工作台 ({len(items)} Pairs / Coordinator Stage 2 Audit)</title>
<style>{COMMON_CSS}</style>
</head>
<body>
  <div class="topbar stage2-bar">
    <div>
      <b>CausalVisMem v2.1 Stage 2 反事实金标核验 ({len(items)} Pairs)</b> &nbsp;|&nbsp;
      标注员 ID: <input id="ann_id" value="" placeholder="导入后自动填充" readonly /> &nbsp;|&nbsp;
      <span id="progress">已导入锁定盲答: 0 / {len(items)} | 已完成审核: 0 / {len(items)} | 人类配对 CVC: --</span>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;">
      <button onclick="document.getElementById('import_file').click()">📥 导入 Stage-1 盲答 / 续填 Stage-2 JSON</button>
      <input type="file" id="import_file" accept=".json" style="display:none" onchange="importJson(event)" />
      <button class="sec" id="filter_btn" onclick="toggleIncomplete()">仅看未完成 / Incomplete Only</button>
      <button onclick="exportRatings()">📤 导出最终审核 JSON / Export Final CF Ratings</button>
    </div>
  </div>
  <div id="storage-warn" class="storage-warn"></div>
  <div class="guide">
    <h3>📋 第二阶段：反事实金标对照与四项质量核验（Stage 2 — Tamper-Locked Post-Blind CF Audit）</h3>
    1. <b>仅在提交留档 Stage-1 成对盲答后使用</b>：点击顶部<b>导入 Stage-1 盲答 JSON</b>（<code>*_v21_cf_stage1_blind.json</code>，或导入之前的 Stage-2 半成品续填）；<br/>
    2. <b>永久锁定成对盲答（防事后覆盖）</b>：一旦某对题在 Stage 2 载入锁定盲答，后续重新导入若试图修改或解锁该成对盲答，将被系统直接拒绝；评分脚本还会与协调者留档的原始 Stage-1 文件逐题比对。<br/>
    3. <b>导出最终结果</b>：完成后点击<b>导出最终审核 JSON</b>（<code>*_v21_cf_ratings.json</code>）。
  </div>
  {"".join(cards_html)}
  <p style="text-align:center;margin:24px 0;"><button onclick="exportRatings()">📤 导出最终审核 JSON / Export Final CF Ratings</button></p>
  {LIGHTBOX_HTML}
<script>
const ASSIGNMENT_SHA256 = '{assignment_sha}';
const STORAGE_PREFIX = 'causalvismem_v21_s2_cf_' + ASSIGNMENT_SHA256.slice(0, 12) + '_ann::';
let currentAnnotator = '';
let onlyIncomplete = false;
{COMMON_UTIL_JS}
function storageKeyFor(annId) {{ return STORAGE_PREFIX + encodeURIComponent((annId || '').trim().toLowerCase()); }}
function getChoice(card, cls) {{
  const el = card.querySelector('input.' + cls + ':checked');
  return el ? el.value : null;
}}
function getGo(c) {{ return atob(c.dataset.go); }}
function getGc(c) {{ return atob(c.dataset.gc); }}
function isCardLocked(c) {{ return c.dataset.locked === '1' && !!c.dataset.bo && !!c.dataset.bc; }}
function isCardDone(c) {{
  return !!(isCardLocked(c) && getChoice(c, 'vis_req') && getChoice(c, 'orig_ok') && getChoice(c, 'nat_ok') && getChoice(c, 'cf_ok'));
}}
function syncCardAuditUI(c) {{
  const lk = isCardLocked(c);
  const bo = c.dataset.bo || '';
  const bc = c.dataset.bc || '';
  const go = getGo(c);
  const gc = getGc(c);
  const box = c.querySelector('.audit-box');
  const valSpan = c.querySelector('.imported-blind-val');
  const badge = c.querySelector('.blind-status');
  box.classList.toggle('waiting-import', !lk);
  c.querySelectorAll('input[type="radio"], .note-inp').forEach(el => el.disabled = !lk);
  if (!lk) {{
    valSpan.textContent = '（Stage 1 未锁定 / Not locked in Stage 1）';
    badge.textContent = '未锁定盲答 / Unlocked';
    badge.className = 'blind-status blind-pending';
  }} else {{
    valSpan.textContent = 'Orig=' + bo + ' → CF=' + bc;
    if (bo === go && bc === gc) {{
      badge.textContent = '✓ 人类双对 / Blind Paired CVC Hit (' + bo + '→' + bc + ')';
      badge.className = 'blind-status blind-hit';
    }} else {{
      badge.textContent = '✗ 盲答(' + bo + '→' + bc + ') vs 金标(' + go + '→' + gc + ')';
      badge.className = 'blind-status blind-miss';
    }}
  }}
}}
function updateProgress() {{
  let lockedCnt = 0, done = 0, pairedHits = 0;
  const cards = document.querySelectorAll('.card');
  cards.forEach(c => {{
    const lk = isCardLocked(c);
    const ok = isCardDone(c);
    c.classList.toggle('done', ok);
    c.classList.toggle('hidden-filter', onlyIncomplete && ok);
    if (lk) {{
      lockedCnt++;
      if (c.dataset.bo === getGo(c) && c.dataset.bc === getGc(c)) pairedHits++;
    }}
    if (ok) done++;
  }});
  const pct = lockedCnt > 0 ? (pairedHits * 100 / lockedCnt).toFixed(1) + '%' : '--';
  document.getElementById('progress').textContent = '已导入锁定盲答: ' + lockedCnt + ' / ' + cards.length + ' | 已完成审核: ' + done + ' / ' + cards.length + ' | 人类配对 CVC: ' + pairedHits + '/' + lockedCnt + ' (' + pct + ')';
}}
function toggleIncomplete() {{
  onlyIncomplete = !onlyIncomplete;
  document.getElementById('filter_btn').textContent = onlyIncomplete ? '显示全部 / Show All' : '仅看未完成 / Incomplete Only';
  updateProgress();
}}
function resetAllCards() {{
  document.querySelectorAll('.card').forEach(c => {{
    c.dataset.locked = '0';
    c.dataset.bo = '';
    c.dataset.bc = '';
    c.classList.remove('done', 'hidden-filter');
    c.querySelectorAll('input[type="radio"]').forEach(inp => {{ inp.checked = false; inp.disabled = true; }});
    const note = c.querySelector('.note-inp');
    if (note) {{ note.value = ''; note.disabled = true; }}
    syncCardAuditUI(c);
  }});
}}
function saveDraftFor(annId) {{
  if (!annId) return;
  const data = {{ annotator: annId, assignment_sha256: ASSIGNMENT_SHA256, votes: {{}} }};
  document.querySelectorAll('.card').forEach(c => {{
    data.votes[c.dataset.bid] = {{
      locked: c.dataset.locked === '1',
      blind_orig: c.dataset.bo || null,
      blind_cf: c.dataset.bc || null,
      vis_req: getChoice(c, 'vis_req'),
      orig_ok: getChoice(c, 'orig_ok'),
      nat_ok: getChoice(c, 'nat_ok'),
      cf_ok: getChoice(c, 'cf_ok'),
      note: (c.querySelector('.note-inp') || {{value: ''}}).value,
    }};
  }});
  try {{
    localStorage.setItem(storageKeyFor(annId), JSON.stringify(data));
    clearStorageError();
  }} catch (e) {{
    reportStorageError(e);
  }}
}}
function saveDraft() {{ if (currentAnnotator) saveDraftFor(currentAnnotator); }}
function onVote() {{ updateProgress(); saveDraft(); }}
function applyDraftObj(data) {{
  document.querySelectorAll('.card').forEach(c => {{
    const v = (data.votes || {{}})[c.dataset.bid];
    if (!v) return;
    const lk = !!(v.locked && v.blind_orig && v.blind_cf);
    c.dataset.locked = lk ? '1' : '0';
    c.dataset.bo = lk ? String(v.blind_orig) : '';
    c.dataset.bc = lk ? String(v.blind_cf) : '';
    syncCardAuditUI(c);
    if (lk) {{
      ['vis_req', 'orig_ok', 'nat_ok', 'cf_ok'].forEach(cls => {{
        if (v[cls]) {{ const inp = c.querySelector('input.' + cls + '[value="' + v[cls] + '"]'); if (inp) inp.checked = true; }}
      }});
      if (v.note && c.querySelector('.note-inp')) c.querySelector('.note-inp').value = v.note;
    }}
  }});
  updateProgress();
}}
function boolToYesNo(v) {{ return v === true ? 'yes' : (v === false ? 'no' : null); }}
function importJson(ev) {{
  const file = ev.target.files && ev.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {{
    try {{
      const obj = JSON.parse(reader.result);
      const isStage1 = obj.workbench === 'causalvismem_v21_cf_stage1_blind' && obj.stage === 1;
      const isStage2 = obj.workbench === 'causalvismem_v21_cf' && obj.stage === 2;
      if ((!isStage1 && !isStage2) || !Array.isArray(obj.ratings)) {{
        alert('导入失败：请导入 CF 的 Stage-1 盲答 JSON 或 Stage-2 审核 JSON！ / Invalid CF JSON.');
        return;
      }}
      if (obj.assignment_sha256 !== ASSIGNMENT_SHA256) {{
        alert('导入失败：assignment_sha256 与当前审核工作台不匹配！ / Assignment fingerprint mismatch.');
        return;
      }}
      const impAnn = (obj.annotator || '').trim();
      if (!impAnn) {{
        alert('导入失败：JSON 中缺少有效的 annotator ID！ / Missing annotator ID in JSON.');
        return;
      }}
      const cardMap = new Map(Array.from(document.querySelectorAll('.card')).map(c => [c.dataset.bid, c]));
      let prevVotes = {{}};
      try {{
        const prevRaw = localStorage.getItem(storageKeyFor(impAnn));
        if (prevRaw) prevVotes = (JSON.parse(prevRaw).votes) || {{}};
      }} catch (e) {{}}
      if (currentAnnotator && currentAnnotator.toLowerCase() === impAnn.toLowerCase()) {{
        document.querySelectorAll('.card').forEach(c => {{
          if (isCardLocked(c)) {{
            const bid = c.dataset.bid;
            prevVotes[bid] = Object.assign({{}}, prevVotes[bid] || {{}}, {{
              locked: true,
              blind_orig: c.dataset.bo,
              blind_cf: c.dataset.bc
            }});
          }}
        }});
      }}

      const votes = {{}};
      const seen = new Set();
      let matched = 0, lockedCnt = 0;
      for (const r of obj.ratings) {{
        const bid = r && r.blind_id;
        if (typeof bid !== 'string' || !cardMap.has(bid) || seen.has(bid)) {{
          alert('导入失败：存在未知或重复的 blind_id（' + bid + '）！ / Invalid or duplicate blind_id.');
          return;
        }}
        const card = cardMap.get(bid);
        if (!r.intervention_type || r.intervention_type !== card.dataset.itype) {{
          alert('导入失败：' + bid + ' 的 intervention_type 与工作台不匹配！ / Intervention type mismatch.');
          return;
        }}
        if ((r.question_id !== undefined && r.question_id !== null) || (r.pair_id !== undefined && r.pair_id !== null)) {{
          alert('导入被拒绝：CF Stage-2 仅接受盲化 blind_id 记录，拒绝携带外部 question_id 或 pair_id（' + bid + '）！ / Import rejected: unexpected external canonical ID field.');
          return;
        }}
        seen.add(bid);
        matched++;
        const lk = isStage1
          ? (r.locked === true && typeof r.blind_orig === 'string' && typeof r.blind_cf === 'string')
          : (r.revealed === true && typeof r.blind_orig === 'string' && typeof r.blind_cf === 'string');
        if (lk && (!VALID_CHOICES.has(r.blind_orig) || !VALID_CHOICES.has(r.blind_cf))) {{
          alert('导入失败：' + bid + ' 包含非法盲答选项！ / Invalid blind choice.');
          return;
        }}
        const prev = prevVotes[bid] || {{}};
        const prevLocked = !!(prev.locked && prev.blind_orig && prev.blind_cf);
        // IMMUTABILITY GUARD: NEVER allow overwriting or unlocking a previously locked paired blind answer!
        if (prevLocked && (!lk || r.blind_orig !== prev.blind_orig || r.blind_cf !== prev.blind_cf)) {{
          alert('导入被拒绝：' + bid + ' 已锁定成对盲答（' + prev.blind_orig + '→' + prev.blind_cf + '），严禁在揭晓金标后修改或解锁！ / Import rejected: locked paired blind answers cannot be overwritten after gold reveal.');
          return;
        }}
        if (lk) lockedCnt++;
        votes[bid] = {{
          locked: lk,
          blind_orig: lk ? r.blind_orig : null,
          blind_cf: lk ? r.blind_cf : null,
          vis_req: isStage1 ? (prev.vis_req || null) : boolToYesNo(r.visual_indispensable),
          orig_ok: isStage1 ? (prev.orig_ok || null) : boolToYesNo(r.orig_valid),
          nat_ok: isStage1 ? (prev.nat_ok || null) : boolToYesNo(r.natural),
          cf_ok: isStage1 ? (prev.cf_ok || null) : boolToYesNo(r.cf_valid),
          note: (r.note || prev.note || '')
        }};
      }}
      for (const [bid, prev] of Object.entries(prevVotes)) {{
        if (prev && prev.locked && prev.blind_orig && prev.blind_cf && !votes[bid]) {{
          alert('导入被拒绝：缺少本机已锁定盲答的对 ' + bid + '！ / Import rejected: missing previously locked pair ' + bid + '.');
          return;
        }}
      }}
      if (matched === 0) {{
        alert('导入失败：JSON 中没有任何题号与当前工作台匹配！ / No matching pair IDs.');
        return;
      }}
      resetAllCards();
      currentAnnotator = impAnn;
      document.getElementById('ann_id').value = impAnn;
      applyDraftObj({{ annotator: impAnn, votes }});
      saveDraftFor(impAnn);
      alert('已成功导入 ' + matched + ' 对（其中已锁定成对盲答 ' + lockedCnt + ' 对，标注员：' + impAnn + '）！');
    }} catch (err) {{
      alert('JSON 解析失败：' + err);
    }}
    ev.target.value = '';
  }};
  reader.readAsText(file, 'utf-8');
}}
function toBoolOrNull(v) {{ return v === null ? null : (v === 'yes'); }}
function exportRatings() {{
  if (!currentAnnotator) {{
    alert('请先点击顶部“导入 Stage-1 盲答 JSON”导入你的盲答文件！ / Please import your Stage-1 blind JSON first.');
    return;
  }}
  const cards = document.querySelectorAll('.card');
  const out = {{
    workbench: 'causalvismem_v21_cf',
    stage: 2,
    assignment_sha256: ASSIGNMENT_SHA256,
    annotator: currentAnnotator,
    ratings: []
  }};
  let missing = 0;
  cards.forEach(c => {{
    const isRev = isCardLocked(c);
    const bo = isRev ? c.dataset.bo : null;
    const bc = isRev ? c.dataset.bc : null;
    const go = getGo(c);
    const gc = getGc(c);
    if (!isCardDone(c)) missing++;
    const vis = isRev ? toBoolOrNull(getChoice(c, 'vis_req')) : null;
    const ook = isRev ? toBoolOrNull(getChoice(c, 'orig_ok')) : null;
    const nat = isRev ? toBoolOrNull(getChoice(c, 'nat_ok')) : null;
    const cok = isRev ? toBoolOrNull(getChoice(c, 'cf_ok')) : null;
    out.ratings.push({{
      blind_id: c.dataset.bid,
      intervention_type: c.dataset.itype,
      revealed: isRev,
      gold_orig: isRev ? go : null,
      gold_cf: isRev ? gc : null,
      blind_orig: isRev ? bo : null,
      blind_cf: isRev ? bc : null,
      draft_blind_orig: null,
      draft_blind_cf: null,
      blind_orig_correct: (isRev && bo !== null) ? (bo === go) : null,
      blind_cf_correct: (isRev && bc !== null) ? (bc === gc) : null,
      blind_paired_cvc: (isRev && bo !== null && bc !== null) ? (bo === go && bc === gc) : null,
      visual_indispensable: vis,
      orig_valid: ook,
      gt_correct: ook,
      natural: nat,
      cf_valid: cok,
      approved: (!isRev || vis === null || ook === null || nat === null || cok === null) ? null : (vis && ook && nat && cok),
      note: isRev ? (c.querySelector('.note-inp') || {{value: ''}}).value.trim() : ''
    }});
  }});
  if (missing > 0 && !confirm('还有 ' + missing + ' 对未完成审核（未锁定/未评项将导出为 null），确定仍要导出吗？ / ' + missing + ' pairs incomplete. Export anyway?')) return;
  const blob = new Blob([JSON.stringify(out, null, 2)], {{type: 'application/json'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = safeFilenameWithHash(out.annotator) + '_v21_cf_ratings.json';
  a.click();
}}
window.addEventListener('DOMContentLoaded', () => {{ resetAllCards(); updateProgress(); }});
</script>
</body>
</html>
"""


def export_cf_workbench(
    release_dir: Path,
    out_dir: Path,
    seed: int = 42,
    perm_seed: Optional[int] = None,
) -> Path:
    """Export ALL unique counterfactual pairs in v2.1: Opaque-ID Stage-1 Blind HTML + Stage-2 Audit HTML + Zero-Leak Blind Pack + Coordinator Key."""
    rng = random.Random(seed)
    all_items = [it for it in _load_all_items(release_dir) if it["cf"] is not None]
    if not all_items:
        raise FileNotFoundError(f"No counterfactual pairs found in {release_dir}")

    # Interleave so consecutive cards alternate intervention type and NEVER share a scenario!
    rng.shuffle(all_items)
    ordered: List[Dict[str, Any]] = []
    remaining = list(all_items)
    while remaining:
        if not ordered:
            ordered.append(remaining.pop(0))
            continue
        prev = ordered[-1]
        prev_sc = prev["qa"]["scenario_id"]
        prev_it = prev["cf"]["intervention_type"]
        best_i = 0
        for i, cand in enumerate(remaining):
            if cand["qa"]["scenario_id"] != prev_sc and cand["cf"]["intervention_type"] != prev_it:
                best_i = i
                break
        else:
            for i, cand in enumerate(remaining):
                if cand["qa"]["scenario_id"] != prev_sc:
                    best_i = i
                    break
        ordered.append(remaining.pop(best_i))

    blind_pack, coord_key = _build_cf_blind_and_key(ordered, selection_seed=seed, perm_seed=perm_seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("human_validation_*cf_v21*"):
        old.unlink(missing_ok=True)

    pack_json = out_dir / "human_validation_cf_v21_pack.json"
    pack_json.write_text(json.dumps(blind_pack, indent=2, ensure_ascii=False), encoding="utf-8")

    key_json = out_dir / "coordinator_key_cf_v21.json"
    key_json.write_text(json.dumps(coord_key, indent=2, ensure_ascii=False), encoding="utf-8")

    stage1_path = out_dir / "human_validation_cf_v21.html"
    stage1_path.write_text(_render_cf_stage1_html(blind_pack, coord_key), encoding="utf-8")

    stage2_path = out_dir / "human_validation_cf_v21_stage2_audit.html"
    stage2_path.write_text(_render_cf_stage2_html(blind_pack, coord_key), encoding="utf-8")
    return stage1_path


# ==============================================================================
# Hardened Fail-Closed Validation & IAA Scoring (Zero Silent Corruption!)
# ==============================================================================

def _require_bool(val: Any, field: str, row_id: str, path: Path) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"Field '{field}' for '{row_id}' in {path.name} must be boolean, got {type(val).__name__}: {val!r}.")
    return val


def _require_opt_bool(val: Any, field: str, row_id: str, path: Path) -> Optional[bool]:
    if val is None:
        return None
    if not isinstance(val, bool):
        raise ValueError(f"Field '{field}' for '{row_id}' in {path.name} must be boolean or null, got {type(val).__name__}: {val!r}.")
    return val


def _require_opt_choice(val: Any, field: str, row_id: str, path: Path) -> Optional[str]:
    if val is None:
        return None
    if not isinstance(val, str) or val not in VALID_CHOICES:
        raise ValueError(f"Field '{field}' for '{row_id}' in {path.name} has invalid choice token: {val!r}.")
    return val


def _normalize_annotator_id(data: Dict[str, Any], path: Path) -> Tuple[str, str]:
    raw = str(data.get("annotator") or "").strip()
    if not raw:
        raise ValueError(f"Missing or blank annotator ID in {path.name}.")
    return raw, raw.lower()


def _validate_stage2_workbench(data: Dict[str, Any], path: Path, expected_role: Optional[str] = None) -> Tuple[str, bool]:
    wb = data.get("workbench")
    if not isinstance(wb, str) or not wb.strip():
        raise ValueError(f"Missing workbench identifier in {path.name}.")
    wb = wb.strip()
    if wb in VALID_STAGE1_WORKBENCHES or "stage1" in wb.lower() or data.get("stage") == 1:
        raise ValueError(
            f"File {path.name} is a Stage-1 blind export ('{wb}'). Import it into the Stage-2 Audit HTML first before scoring."
        )
    if wb not in VALID_STAGE2_WORKBENCHES:
        raise ValueError(f"Unknown or unsupported workbench identifier '{wb}' in {path.name}. Expected one of {sorted(VALID_STAGE2_WORKBENCHES)}.")
    if "stage" in data and data["stage"] != 2:
        raise ValueError(f"Expected stage=2 in Stage-2 export {path.name}, got {data['stage']!r}.")
    is_cf = wb == "causalvismem_v21_cf"
    if expected_role == "qa" and is_cf:
        raise ValueError(f"Expected a Non-CF QA ratings file for --qa, got CF workbench '{wb}' in {path.name}.")
    if expected_role == "cf" and not is_cf:
        raise ValueError(f"Expected a CF ratings file for --cf, got QA workbench '{wb}' in {path.name}.")
    return wb, is_cf


def _load_release_reference(release_dir: Path) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Load canonical released QA & CF maps from `release_dir` for fail-closed ID and pair verification."""
    items = _load_all_items(release_dir)
    qa_map: Dict[str, Dict[str, Any]] = {}
    cf_map: Dict[str, Dict[str, Any]] = {}
    for it in items:
        q = it["qa"]
        qa_map[q["question_id"]] = q
        if it["cf"] is not None:
            cf_map[it["cf"]["pair_id"]] = it["cf"]
    return qa_map, cf_map


def _discover_coordinator_key(
    data: Dict[str, Any],
    ann_path: Path,
    *,
    is_cf: bool,
    explicit_key: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Find and validate the matching coordinator key for blinded exports."""
    fname = "coordinator_key_cf_v21.json" if is_cf else "coordinator_key_100qa_v21.json"
    candidates: List[Path] = []
    if explicit_key is not None:
        candidates.append(explicit_key)
    else:
        for base in (ann_path.parent, DEFAULT_HV_DIR):
            cand = base / fname
            if cand.exists() and cand not in candidates:
                candidates.append(cand)
    want_sha = data.get("assignment_sha256")
    for p in candidates:
        if not p.exists():
            raise FileNotFoundError(f"Coordinator key file not found: {p}")
        kobj = json.loads(p.read_text(encoding="utf-8"))
        if want_sha and kobj.get("assignment_sha256") != want_sha:
            if explicit_key is not None:
                raise ValueError(
                    f"assignment_sha256 mismatch between {ann_path.name} ({want_sha}) and coordinator key {p.name} ({kobj.get('assignment_sha256')})."
                )
            continue
        return kobj
    if explicit_key is not None:
        raise FileNotFoundError(f"Coordinator key file not found: {explicit_key}")
    return None


def _normalize_and_validate_rows(
    data: Dict[str, Any],
    *,
    is_cf: bool,
    path: Path,
    coord_key: Optional[Dict[str, Any]] = None,
    release_dir: Optional[Path] = DEFAULT_RELEASE_DIR,
) -> Dict[str, Dict[str, Any]]:
    """Fail-closed validation, canonical resolution, and truth recomputation for every row in a Stage-2 export."""
    rows = data.get("ratings")
    if not isinstance(rows, list):
        raise ValueError(f"Expected 'ratings' list in {path.name}.")

    uses_blind = bool(data.get("assignment_sha256")) or any(isinstance(r, dict) and "blind_id" in r for r in rows)
    key_items: Optional[Dict[str, Dict[str, Any]]] = None
    qa_ref_map: Dict[str, Dict[str, Any]] = {}
    cf_ref_map: Dict[str, Dict[str, Any]] = {}

    if uses_blind:
        if coord_key is None:
            raise ValueError(
                f"Blinded export {path.name} requires a matching coordinator key (--key / coordinator_key_*_v21.json)."
            )
        if data.get("assignment_sha256") != coord_key.get("assignment_sha256"):
            raise ValueError(
                f"assignment_sha256 mismatch in {path.name}: expected {coord_key.get('assignment_sha256')}, got {data.get('assignment_sha256')}."
            )
        key_items = coord_key.get("items") or {}
    elif release_dir is not None:
        qa_ref_map, cf_ref_map = _load_release_reference(release_dir)

    indexed: Dict[str, Dict[str, Any]] = {}
    seen_qids: Set[str] = set()
    seen_bids: Set[str] = set()

    for idx, r in enumerate(rows):
        if not isinstance(r, dict):
            raise ValueError(f"Row {idx} in {path.name} is not a JSON object.")

        if uses_blind:
            bid = r.get("blind_id")
            if not isinstance(bid, str) or not bid:
                raise ValueError(f"Row {idx} in {path.name} is missing string 'blind_id'.")
            if bid in seen_bids:
                raise ValueError(f"Duplicate blind_id '{bid}' found within {path.name}.")
            if key_items is None or bid not in key_items:
                raise ValueError(f"Unknown blind_id '{bid}' in {path.name} (not in coordinator key).")
            seen_bids.add(bid)
            kmeta = key_items[bid]
            qid = kmeta["question_id"]
            pid = kmeta.get("pair_id") if is_cf else None
            # If canonical IDs were also written, verify exact match
            if r.get("question_id") is not None and r.get("question_id") != qid:
                raise ValueError(f"Row {bid} in {path.name} has mismatched question_id {r.get('question_id')!r} (expected {qid!r}).")
            if is_cf and r.get("pair_id") is not None and r.get("pair_id") != pid:
                raise ValueError(f"Row {bid} in {path.name} has mismatched pair_id {r.get('pair_id')!r} (expected {pid!r}).")
            row_id_label = bid
            canonical_key = pid if is_cf else qid
            assert canonical_key is not None
            itype = kmeta.get("intervention_type") if is_cf else None
            if is_cf and r.get("intervention_type") != itype:
                raise ValueError(
                    f"Intervention type mismatch for {bid} in {path.name}: got {r.get('intervention_type')!r}, expected {itype!r}."
                )
            exp_gold = kmeta.get("display_gold") if not is_cf else None
            exp_go = kmeta.get("display_gold_orig") if is_cf else None
            exp_gc = kmeta.get("display_gold_cf") if is_cf else None
        else:
            id_key = "pair_id" if is_cf else "question_id"
            canonical_key = r.get(id_key)
            qid = r.get("question_id")
            if not isinstance(canonical_key, str) or not canonical_key:
                raise ValueError(f"Row {idx} in {path.name} is missing string '{id_key}'.")
            if not isinstance(qid, str) or not qid:
                raise ValueError(f"Row {idx} in {path.name} is missing string 'question_id'.")
            if canonical_key in indexed:
                raise ValueError(f"Duplicate {id_key} '{canonical_key}' found within {path.name}.")
            row_id_label = canonical_key
            bid = None
            itype = r.get("intervention_type") if is_cf else None
            exp_gold = exp_go = exp_gc = None
            if is_cf:
                if release_dir is not None:
                    if canonical_key not in cf_ref_map:
                        raise ValueError(f"Unknown CF pair_id '{canonical_key}' in {path.name} (not in {release_dir}).")
                    cref = cf_ref_map[canonical_key]
                    if qid != cref["question_id"]:
                        raise ValueError(
                            f"Invalid pair-to-question mapping for '{canonical_key}' in {path.name}: got '{qid}', expected '{cref['question_id']}'."
                        )
                    if itype != cref["intervention_type"]:
                        raise ValueError(
                            f"Invalid intervention_type for '{canonical_key}' in {path.name}: got {itype!r}, expected {cref['intervention_type']!r}."
                        )
                    exp_go = cref["original_choice"]
                    exp_gc = cref["counterfactual_choice"]
            else:
                if release_dir is not None:
                    if qid not in qa_ref_map:
                        raise ValueError(f"Unknown question_id '{qid}' in {path.name} (not in {release_dir}).")
                    exp_gold = qa_ref_map[qid]["correct_choice"]

        if qid in seen_qids:
            raise ValueError(f"Duplicate question_id '{qid}' found within {path.name}.")
        seen_qids.add(qid)

        # FAIL CLOSED: 'revealed' MUST be explicitly present and a strict bool!
        if "revealed" not in r:
            raise ValueError(f"Missing required boolean field 'revealed' for '{row_id_label}' in {path.name}.")
        revealed = _require_bool(r["revealed"], "revealed", row_id_label, path)

        vis = _require_opt_bool(r.get("visual_indispensable"), "visual_indispensable", row_id_label, path)
        nat = _require_opt_bool(r.get("natural"), "natural", row_id_label, path)
        app_raw = _require_opt_bool(r.get("approved"), "approved", row_id_label, path)
        note = str(r.get("note") or "")

        if is_cf:
            bo = _require_opt_choice(r.get("blind_orig"), "blind_orig", row_id_label, path)
            bc = _require_opt_choice(r.get("blind_cf"), "blind_cf", row_id_label, path)
            ook = _require_opt_bool(r.get("orig_valid"), "orig_valid", row_id_label, path)
            cok = _require_opt_bool(r.get("cf_valid"), "cf_valid", row_id_label, path)
            boc_raw = _require_opt_bool(r.get("blind_orig_correct"), "blind_orig_correct", row_id_label, path)
            bcc_raw = _require_opt_bool(r.get("blind_cf_correct"), "blind_cf_correct", row_id_label, path)
            cvc_raw = _require_opt_bool(r.get("blind_paired_cvc"), "blind_paired_cvc", row_id_label, path)

            if revealed:
                if bo is None or bc is None:
                    raise ValueError(f"Revealed CF row '{row_id_label}' in {path.name} is missing locked blind_orig / blind_cf.")
                boc = (bo == exp_go) if exp_go is not None else boc_raw
                bcc = (bc == exp_gc) if exp_gc is not None else bcc_raw
                cvc = (bo == exp_go and bc == exp_gc) if (exp_go is not None and exp_gc is not None) else cvc_raw
                if exp_go is not None and boc_raw is not None and boc_raw != boc:
                    raise ValueError(f"Tampered blind_orig_correct on '{row_id_label}' in {path.name}: claimed {boc_raw}, truth is {boc}.")
                if exp_gc is not None and bcc_raw is not None and bcc_raw != bcc:
                    raise ValueError(f"Tampered blind_cf_correct on '{row_id_label}' in {path.name}: claimed {bcc_raw}, truth is {bcc}.")
                if exp_go is not None and exp_gc is not None and cvc_raw is not None and cvc_raw != cvc:
                    raise ValueError(f"Tampered blind_paired_cvc on '{row_id_label}' in {path.name}: claimed {cvc_raw}, truth is {cvc}.")
                if None not in (vis, ook, nat, cok):
                    derived_app = bool(vis and ook and nat and cok)
                    if app_raw is not None and app_raw != derived_app:
                        raise ValueError(f"Inconsistent approved flag on '{row_id_label}' in {path.name}: claimed {app_raw}, votes imply {derived_app}.")
                    approved: Optional[bool] = derived_app
                else:
                    if app_raw is not None:
                        raise ValueError(
                            f"Partial-vote approved forgery rejected on '{row_id_label}' in {path.name}: "
                            f"approved={app_raw} supplied while audit criteria are incomplete ({vis}, {ook}, {nat}, {cok})."
                        )
                    approved = None
            else:
                boc = bcc = cvc = None
                approved = None

            indexed[canonical_key] = {
                "pair_id": canonical_key,
                "question_id": qid,
                "blind_id": bid,
                "intervention_type": itype,
                "revealed": revealed,
                "blind_orig": bo if revealed else None,
                "blind_cf": bc if revealed else None,
                "blind_orig_correct": boc,
                "blind_cf_correct": bcc,
                "blind_paired_cvc": cvc,
                "visual_indispensable": vis if revealed else None,
                "orig_valid": ook if revealed else None,
                "gt_correct": ook if revealed else None,
                "natural": nat if revealed else None,
                "cf_valid": cok if revealed else None,
                "approved": approved,
                "note": note if revealed else "",
            }
        else:
            bch = _require_opt_choice(r.get("blind_choice"), "blind_choice", row_id_label, path)
            gt = _require_opt_bool(r.get("gt_correct"), "gt_correct", row_id_label, path)
            bc_raw = _require_opt_bool(r.get("blind_correct"), "blind_correct", row_id_label, path)

            if revealed:
                if bch is None:
                    raise ValueError(f"Revealed QA row '{row_id_label}' in {path.name} is missing locked blind_choice.")
                b_corr = (bch == exp_gold) if exp_gold is not None else bc_raw
                if exp_gold is not None and bc_raw is not None and bc_raw != b_corr:
                    raise ValueError(f"Tampered blind_correct on '{row_id_label}' in {path.name}: claimed {bc_raw}, truth is {b_corr}.")
                if None not in (vis, gt, nat):
                    derived_app = bool(vis and gt and nat)
                    if app_raw is not None and app_raw != derived_app:
                        raise ValueError(f"Inconsistent approved flag on '{row_id_label}' in {path.name}: claimed {app_raw}, votes imply {derived_app}.")
                    approved = derived_app
                else:
                    if app_raw is not None:
                        raise ValueError(
                            f"Partial-vote approved forgery rejected on '{row_id_label}' in {path.name}: "
                            f"approved={app_raw} supplied while audit criteria are incomplete ({vis}, {gt}, {nat})."
                        )
                    approved = None
            else:
                b_corr = None
                approved = None

            indexed[canonical_key] = {
                "question_id": qid,
                "blind_id": bid,
                "revealed": revealed,
                "blind_choice": bch if revealed else None,
                "blind_correct": b_corr,
                "visual_indispensable": vis if revealed else None,
                "gt_correct": gt if revealed else None,
                "natural": nat if revealed else None,
                "approved": approved,
                "note": note if revealed else "",
            }

    return indexed


def _verify_against_retained_stage1(
    stage2_rows: Dict[str, Dict[str, Any]],
    stage2_data: Dict[str, Any],
    stage1_path: Path,
    *,
    is_cf: bool,
    coord_key: Optional[Dict[str, Any]],
) -> None:
    """Verify Stage-2 blind answers match the coordinator-retained original Stage-1 blind export 100% identically."""
    s1 = json.loads(stage1_path.read_text(encoding="utf-8"))
    exp_wb = "causalvismem_v21_cf_stage1_blind" if is_cf else "causalvismem_v21_100qa_stage1_blind"
    if s1.get("workbench") != exp_wb or s1.get("stage") != 1:
        raise ValueError(f"Retained Stage-1 file {stage1_path.name} is not a valid '{exp_wb}' Stage-1 export.")
    _, s2_ann = _normalize_annotator_id(stage2_data, stage1_path)
    _, s1_ann = _normalize_annotator_id(s1, stage1_path)
    if s1_ann != s2_ann:
        raise ValueError(f"Annotator mismatch between Stage-1 ({s1_ann}) and Stage-2 ({s2_ann}).")
    if stage2_data.get("assignment_sha256") != s1.get("assignment_sha256"):
        raise ValueError(f"assignment_sha256 mismatch between Stage-1 {stage1_path.name} and Stage-2 export.")

    s1_by_bid: Dict[str, Dict[str, Any]] = {}
    for r in s1.get("ratings", []):
        bid = r.get("blind_id")
        if not isinstance(bid, str) or bid in s1_by_bid:
            raise ValueError(f"Invalid or duplicate blind_id in Stage-1 export {stage1_path.name}.")
        s1_by_bid[bid] = r

    s2_bids = {row.get("blind_id") for row in stage2_rows.values() if row.get("blind_id")}
    missing_locked = sorted(
        bid for bid, r1 in s1_by_bid.items() if (r1.get("locked") is True) and (bid not in s2_bids)
    )
    if missing_locked:
        raise ValueError(
            f"Stage-2 tampering detected: {len(missing_locked)} locked Stage-1 item(s) omitted from Stage-2 export "
            f"(first 5: {missing_locked[:5]})."
        )

    for canon_id, row in stage2_rows.items():
        bid = row.get("blind_id")
        if not bid or bid not in s1_by_bid:
            raise ValueError(f"Stage-2 item '{canon_id}' ({bid}) not found in retained Stage-1 export {stage1_path.name}.")
        r1 = s1_by_bid[bid]
        s1_locked = r1.get("locked") is True
        if row["revealed"] != s1_locked:
            raise ValueError(
                f"Stage-2 lock-state tampering on {bid}: retained Stage-1 locked={s1_locked}, Stage-2 revealed={row['revealed']}."
            )
        if s1_locked:
            if is_cf:
                if row["blind_orig"] != r1.get("blind_orig") or row["blind_cf"] != r1.get("blind_cf"):
                    raise ValueError(
                        f"Stage-2 blind answer tampered on {bid}: Stage-1=({r1.get('blind_orig')},{r1.get('blind_cf')}), "
                        f"Stage-2=({row['blind_orig']},{row['blind_cf']})."
                    )
            else:
                if row["blind_choice"] != r1.get("blind_choice"):
                    raise ValueError(
                        f"Stage-2 blind answer tampered on {bid}: Stage-1={r1.get('blind_choice')}, Stage-2={row['blind_choice']}."
                    )


def _load_prior_revealed(
    prior_paths: Optional[List[Path]],
    *,
    release_dir: Optional[Path] = DEFAULT_RELEASE_DIR,
) -> Dict[str, Set[str]]:
    """Map normalized annotator ID -> set of canonical question_ids already revealed in another workbench."""
    by_ann: Dict[str, Set[str]] = {}
    for p in prior_paths or []:
        d = json.loads(p.read_text(encoding="utf-8"))
        _, is_cf = _validate_stage2_workbench(d, p)
        _, ann = _normalize_annotator_id(d, p)
        ck = _discover_coordinator_key(d, p, is_cf=is_cf)
        idx_rows = _normalize_and_validate_rows(d, is_cf=is_cf, path=p, coord_key=ck, release_dir=release_dir)
        qset = by_ann.setdefault(ann, set())
        for r in idx_rows.values():
            if r["revealed"]:
                qset.add(r["question_id"])
    return by_ann


def _score_binary_pair(
    pairs: List[Tuple[bool, bool]],
    *,
    include_person_rates: bool = True,
    include_cohens_kappa: bool = True,
) -> Dict[str, Any]:
    v1 = [bool(x) for x, _ in pairs]
    v2 = [bool(y) for _, y in pairs]
    agree = sum(1 for x, y in zip(v1, v2) if x == y) / len(pairs)
    out: Dict[str, Any] = {
        "n": len(pairs),
    }
    if include_person_rates:
        out["annotator1_rate"] = round(sum(v1) / len(pairs), 4)
        out["annotator2_rate"] = round(sum(v2) / len(pairs), 4)
    out.update(
        {
            "mean_rate": round((sum(v1) + sum(v2)) / (2.0 * len(pairs)), 4),
            "joint_approval_rate": round(sum(1 for x, y in zip(v1, v2) if x and y) / len(pairs), 4),
            "raw_agreement": round(agree, 4),
        }
    )
    if include_cohens_kappa:
        ck = binary_cohens_kappa(v1, v2)
        out["cohens_kappa"] = round(ck, 4) if ck is not None else None
        if ck is None:
            out["cohens_kappa_note"] = "undefined (pe=1.0 single-category unanimity; use gwets_ac1)"
    else:
        out["cohens_kappa"] = None
        out["cohens_kappa_note"] = (
            "omitted for distinct_rater_pools (pooled two-column kappa depends on rater pairing order; "
            "report per-pool cohens_kappa and order-invariant raw_agreement / gwets_ac1)"
        )
    out["gwets_ac1"] = round(gwets_ac1(v1, v2), 4)
    return out


def score_single_annotator(
    ann_path: Path,
    prior_paths: Optional[List[Path]] = None,
    *,
    key_path: Optional[Path] = None,
    stage1_path: Optional[Path] = None,
    allow_unverified_stage2: bool = False,
    release_dir: Optional[Path] = DEFAULT_RELEASE_DIR,
) -> Dict[str, Any]:
    """Summarize a single annotator's Stage-2 exported JSON with fail-closed validation and mandatory Stage-1 binding."""
    d = json.loads(ann_path.read_text(encoding="utf-8"))
    wb, is_cf = _validate_stage2_workbench(d, ann_path)
    ann_raw, ann_norm = _normalize_annotator_id(d, ann_path)
    ck = _discover_coordinator_key(d, ann_path, is_cf=is_cf, explicit_key=key_path)
    indexed = _normalize_and_validate_rows(d, is_cf=is_cf, path=ann_path, coord_key=ck, release_dir=release_dir)
    if stage1_path is None:
        if not allow_unverified_stage2:
            raise ValueError(
                f"Fail-closed scoring requires retained Stage-1 blind export for {ann_path.name} "
                f"(pass --stage1 / stage1_path, or explicitly opt into allow_unverified_stage2=True)."
            )
    else:
        _verify_against_retained_stage1(indexed, d, stage1_path, is_cf=is_cf, coord_key=ck)

    id_key = "pair_id" if is_cf else "question_id"
    rows = list(indexed.values())
    locked_rows = [r for r in rows if r["revealed"]]
    prior_map = _load_prior_revealed(prior_paths, release_dir=release_dir)
    prior_qids = prior_map.get(ann_norm, set())

    fields = (
        ("blind_orig_correct", "blind_cf_correct", "blind_paired_cvc", "visual_indispensable", "orig_valid", "natural", "cf_valid", "approved")
        if is_cf
        else ("blind_correct", "visual_indispensable", "gt_correct", "natural", "approved")
    )
    metrics: Dict[str, Any] = {}
    for field in fields:
        vals = [r[field] for r in locked_rows if r.get(field) is not None]
        if vals:
            metrics[field] = {"n": len(vals), "hits": sum(vals), "rate": round(sum(vals) / len(vals), 4)}
    flagged = [
        {"id": r.get(id_key), "blind_id": r.get("blind_id"), "note": r.get("note", "")}
        for r in locked_rows
        if r.get("approved") is False or (r.get("note") or "").strip()
    ]
    out: Dict[str, Any] = {
        "workbench": wb,
        "annotator": ann_raw,
        "stage1_verified": stage1_path is not None,
        "n_total": len(rows),
        "n_locked": len(locked_rows),
        "n_completed": sum(1 for r in locked_rows if r.get("approved") is not None),
        "metrics": metrics,
        "flagged_or_noted": flagged,
    }
    if prior_paths:
        contam = sorted({r["question_id"] for r in locked_rows if r["question_id"] in prior_qids})
        clean_rows = [r for r in locked_rows if r["question_id"] not in prior_qids]
        clean_blind: Dict[str, Any] = {}
        blind_fields = ("blind_orig_correct", "blind_cf_correct", "blind_paired_cvc") if is_cf else ("blind_correct",)
        for bf in blind_fields:
            vals = [r[bf] for r in clean_rows if r.get(bf) is not None]
            if vals:
                clean_blind[bf] = {"n": len(vals), "hits": sum(vals), "rate": round(sum(vals) / len(vals), 4)}
        out["cross_workbench_audit"] = {
            "n_contaminated": len(contam),
            "contaminated_qids": contam,
            "uncontaminated_blind_metrics": clean_blind,
        }
    if is_cf:
        by_itype: Dict[str, Any] = {}
        for itype in ("image_swap", "feedback_flip"):
            sub = [r for r in locked_rows if r.get("intervention_type") == itype]
            if not sub:
                continue
            by_itype[itype] = {}
            for field in ("blind_orig_correct", "blind_cf_correct", "blind_paired_cvc", "approved"):
                vals = [r[field] for r in sub if r.get(field) is not None]
                if vals:
                    by_itype[itype][field] = {"n": len(vals), "hits": sum(vals), "rate": round(sum(vals) / len(vals), 4)}
        out["by_intervention_type"] = by_itype
    return out


def score_annotations(
    ann1_path: Path,
    ann2_path: Optional[Path] = None,
    prior_paths: Optional[List[Path]] = None,
    *,
    key_path: Optional[Path] = None,
    stage1_paths: Optional[Sequence[Optional[Path]]] = None,
    allow_unverified_stage2: bool = False,
    release_dir: Optional[Path] = DEFAULT_RELEASE_DIR,
) -> Dict[str, Any]:
    s1_1 = stage1_paths[0] if stage1_paths and len(stage1_paths) >= 1 else None
    s1_2 = stage1_paths[1] if stage1_paths and len(stage1_paths) >= 2 else None
    if ann2_path is None:
        return score_single_annotator(
            ann1_path,
            prior_paths=prior_paths,
            key_path=key_path,
            stage1_path=s1_1,
            allow_unverified_stage2=allow_unverified_stage2,
            release_dir=release_dir,
        )

    d1 = json.loads(ann1_path.read_text(encoding="utf-8"))
    d2 = json.loads(ann2_path.read_text(encoding="utf-8"))
    wb1, is_cf1 = _validate_stage2_workbench(d1, ann1_path)
    wb2, is_cf2 = _validate_stage2_workbench(d2, ann2_path)
    if wb1 != wb2 or is_cf1 != is_cf2:
        raise ValueError(f"Workbench mismatch: {ann1_path.name} has '{wb1}', while {ann2_path.name} has '{wb2}'.")
    ann1_raw, ann1_norm = _normalize_annotator_id(d1, ann1_path)
    ann2_raw, ann2_norm = _normalize_annotator_id(d2, ann2_path)
    if ann1_norm == ann2_norm:
        raise ValueError(
            f"Self-agreement rejected: both files belong to the same annotator '{ann1_raw}' ({ann1_path.name}, {ann2_path.name})."
        )

    is_cf = is_cf1
    ck1 = _discover_coordinator_key(d1, ann1_path, is_cf=is_cf, explicit_key=key_path)
    ck2 = _discover_coordinator_key(d2, ann2_path, is_cf=is_cf, explicit_key=key_path)
    a1 = _normalize_and_validate_rows(d1, is_cf=is_cf, path=ann1_path, coord_key=ck1, release_dir=release_dir)
    a2 = _normalize_and_validate_rows(d2, is_cf=is_cf, path=ann2_path, coord_key=ck2, release_dir=release_dir)
    if (s1_1 is None or s1_2 is None) and not allow_unverified_stage2:
        raise ValueError(
            f"Fail-closed dual scoring requires retained Stage-1 blind exports for BOTH annotators "
            f"({ann1_path.name}, {ann2_path.name}); pass --stage1 S1_ANN1 S1_ANN2 (or allow_unverified_stage2=True)."
        )
    if s1_1 is not None:
        _verify_against_retained_stage1(a1, d1, s1_1, is_cf=is_cf, coord_key=ck1)
    if s1_2 is not None:
        _verify_against_retained_stage1(a2, d2, s1_2, is_cf=is_cf, coord_key=ck2)

    id_key = "pair_id" if is_cf else "question_id"
    common = sorted(set(a1.keys()) & set(a2.keys()))
    if not common:
        raise ValueError(f"No overlapping {id_key}s between annotator files.")

    if is_cf:
        for pid in common:
            if a1[pid]["question_id"] != a2[pid]["question_id"]:
                raise ValueError(
                    f"Pair-to-question mismatch for {pid}: {ann1_path.name} maps to {a1[pid]['question_id']}, "
                    f"{ann2_path.name} maps to {a2[pid]['question_id']}."
                )

    both_locked = [q for q in common if a1[q]["revealed"] and a2[q]["revealed"]]

    fields = (
        ("blind_orig_correct", "blind_cf_correct", "blind_paired_cvc", "visual_indispensable", "orig_valid", "natural", "cf_valid", "approved")
        if is_cf
        else ("blind_correct", "visual_indispensable", "gt_correct", "natural", "approved")
    )
    metrics: Dict[str, Any] = {}
    for field in fields:
        pairs = [
            (a1[q][field], a2[q][field])
            for q in both_locked
            if a1[q].get(field) is not None and a2[q].get(field) is not None
        ]
        if pairs:
            metrics[field] = _score_binary_pair(pairs)

    # Canonicalize displayed choices before cross-annotator choice IAA (safe even if annotators had different option permutations!)
    choice_fields = ("blind_orig", "blind_cf") if is_cf else ("blind_choice",)
    blind_choice_iaa: Dict[str, Any] = {}
    for cfld in choice_fields:
        cpairs: List[Tuple[str, str]] = []
        for q in both_locked:
            v1 = a1[q].get(cfld)
            v2 = a2[q].get(cfld)
            if v1 is None or v2 is None:
                continue
            if ck1 and a1[q].get("blind_id") and v1 in LETTERS:
                v1 = ck1["items"][a1[q]["blind_id"]]["display_to_canonical"][v1]
            if ck2 and a2[q].get("blind_id") and v2 in LETTERS:
                v2 = ck2["items"][a2[q]["blind_id"]]["display_to_canonical"][v2]
            cpairs.append((str(v1), str(v2)))
        if cpairs:
            c1 = [x for x, _ in cpairs]
            c2 = [y for _, y in cpairs]
            mk = multiclass_cohens_kappa(c1, c2)
            entry: Dict[str, Any] = {
                "n": len(cpairs),
                "exact_agreement": round(sum(1 for x, y in cpairs if x == y) / len(cpairs), 4),
                "multiclass_cohens_kappa": round(mk, 4) if mk is not None else None,
                "ann1_unsure_rate": round(sum(1 for x in c1 if x == "UNSURE") / len(cpairs), 4),
                "ann2_unsure_rate": round(sum(1 for y in c2 if y == "UNSURE") / len(cpairs), 4),
            }
            if mk is None:
                entry["multiclass_cohens_kappa_note"] = "undefined (pe=1.0 single-category unanimity)"
            blind_choice_iaa[cfld] = entry

    out: Dict[str, Any] = {
        "workbench": wb1,
        "annotators": [ann1_raw, ann2_raw],
        "stage1_verified": (s1_1 is not None and s1_2 is not None),
        "n_common_items": len(common),
        "n_both_locked": len(both_locked),
        "n_items": len(both_locked),
        "metrics": metrics,
        "blind_choice_iaa": blind_choice_iaa,
    }

    if prior_paths:
        prior_map = _load_prior_revealed(prior_paths, release_dir=release_dir)
        ann1_prior = prior_map.get(ann1_norm, set())
        ann2_prior = prior_map.get(ann2_norm, set())
        contam_ids = [
            q for q in both_locked
            if a1[q]["question_id"] in ann1_prior or a2[q]["question_id"] in ann2_prior
        ]
        clean_ids = [q for q in both_locked if q not in set(contam_ids)]
        clean_blind: Dict[str, Any] = {}
        blind_fields = ("blind_orig_correct", "blind_cf_correct", "blind_paired_cvc") if is_cf else ("blind_correct",)
        for bf in blind_fields:
            pairs = [
                (a1[q][bf], a2[q][bf])
                for q in clean_ids
                if a1[q].get(bf) is not None and a2[q].get(bf) is not None
            ]
            if pairs:
                clean_blind[bf] = _score_binary_pair(pairs)
        out["cross_workbench_audit"] = {
            "n_contaminated": len(contam_ids),
            "contaminated_ids": contam_ids,
            "uncontaminated_blind_metrics": clean_blind,
        }

    if is_cf:
        by_itype: Dict[str, Any] = {}
        for itype in ("image_swap", "feedback_flip"):
            sub_ids = [q for q in both_locked if a1[q].get("intervention_type") == itype]
            if not sub_ids:
                continue
            by_itype[itype] = {}
            for field in ("blind_orig_correct", "blind_cf_correct", "blind_paired_cvc", "approved"):
                pairs = [
                    (a1[q][field], a2[q][field])
                    for q in sub_ids
                    if a1[q].get(field) is not None and a2[q].get(field) is not None
                ]
                if pairs:
                    by_itype[itype][field] = _score_binary_pair(pairs)
        out["by_intervention_type"] = by_itype
    return out


def score_combined(
    qa_ann1: Path,
    qa_ann2: Path,
    cf_ann1: Path,
    cf_ann2: Path,
    *,
    qa_key_path: Optional[Path] = None,
    cf_key_path: Optional[Path] = None,
    qa_stage1_paths: Optional[Sequence[Optional[Path]]] = None,
    cf_stage1_paths: Optional[Sequence[Optional[Path]]] = None,
    allow_unverified_stage2: bool = False,
    release_dir: Optional[Path] = DEFAULT_RELEASE_DIR,
) -> Dict[str, Any]:
    """Combine disjoint 100-QA + 44-CF dual-annotator exports into unified full-benchmark IAA (fail-closed & order-invariant!)."""
    dq1 = json.loads(qa_ann1.read_text(encoding="utf-8"))
    dq2 = json.loads(qa_ann2.read_text(encoding="utf-8"))
    dc1 = json.loads(cf_ann1.read_text(encoding="utf-8"))
    dc2 = json.loads(cf_ann2.read_text(encoding="utf-8"))

    _validate_stage2_workbench(dq1, qa_ann1, expected_role="qa")
    _validate_stage2_workbench(dq2, qa_ann2, expected_role="qa")
    _validate_stage2_workbench(dc1, cf_ann1, expected_role="cf")
    _validate_stage2_workbench(dc2, cf_ann2, expected_role="cf")

    qa1_raw, qa1_norm = _normalize_annotator_id(dq1, qa_ann1)
    qa2_raw, qa2_norm = _normalize_annotator_id(dq2, qa_ann2)
    cf1_raw, cf1_norm = _normalize_annotator_id(dc1, cf_ann1)
    cf2_raw, cf2_norm = _normalize_annotator_id(dc2, cf_ann2)

    cf_s1 = list(cf_stage1_paths) if cf_stage1_paths else [None, None]
    same_pair = {qa1_norm, qa2_norm} == {cf1_norm, cf2_norm}
    if same_pair and (qa1_norm == cf2_norm and qa2_norm == cf1_norm):
        cf_ann1, cf_ann2 = cf_ann2, cf_ann1
        dc1, dc2 = dc2, dc1
        cf1_raw, cf2_raw = cf2_raw, cf1_raw
        cf1_norm, cf2_norm = cf2_norm, cf1_norm
        if len(cf_s1) >= 2:
            cf_s1[0], cf_s1[1] = cf_s1[1], cf_s1[0]

    res_qa = score_annotations(
        qa_ann1,
        qa_ann2,
        key_path=qa_key_path,
        stage1_paths=qa_stage1_paths,
        allow_unverified_stage2=allow_unverified_stage2,
        release_dir=release_dir,
    )
    res_cf = score_annotations(
        cf_ann1,
        cf_ann2,
        key_path=cf_key_path,
        stage1_paths=cf_s1,
        allow_unverified_stage2=allow_unverified_stage2,
        release_dir=release_dir,
    )

    ck_q1 = _discover_coordinator_key(dq1, qa_ann1, is_cf=False, explicit_key=qa_key_path)
    ck_q2 = _discover_coordinator_key(dq2, qa_ann2, is_cf=False, explicit_key=qa_key_path)
    ck_c1 = _discover_coordinator_key(dc1, cf_ann1, is_cf=True, explicit_key=cf_key_path)
    ck_c2 = _discover_coordinator_key(dc2, cf_ann2, is_cf=True, explicit_key=cf_key_path)

    q1_idx = _normalize_and_validate_rows(dq1, is_cf=False, path=qa_ann1, coord_key=ck_q1, release_dir=release_dir)
    q2_idx = _normalize_and_validate_rows(dq2, is_cf=False, path=qa_ann2, coord_key=ck_q2, release_dir=release_dir)
    c1_idx = _normalize_and_validate_rows(dc1, is_cf=True, path=cf_ann1, coord_key=ck_c1, release_dir=release_dir)
    c2_idx = _normalize_and_validate_rows(dc2, is_cf=True, path=cf_ann2, coord_key=ck_c2, release_dir=release_dir)

    qids_qa = set(q1_idx.keys()) | set(q2_idx.keys())
    qids_cf = {r["question_id"] for r in c1_idx.values()} | {r["question_id"] for r in c2_idx.values()}
    overlap = sorted(qids_qa & qids_cf)
    if overlap:
        raise ValueError(f"Non-disjoint workbenches: {len(overlap)} overlapping question_ids ({overlap[:5]}).")

    def _norm_row(r: Dict[str, Any], is_cf: bool) -> Dict[str, Any]:
        return {
            "question_id": r["question_id"],
            "revealed": r["revealed"],
            "blind_correct": r["blind_orig_correct"] if is_cf else r["blind_correct"],
            "visual_indispensable": r["visual_indispensable"],
            "gt_correct": r["orig_valid"] if is_cf else r["gt_correct"],
            "natural": r["natural"],
            "approved": r["approved"],
        }

    m1 = {qid: _norm_row(r, False) for qid, r in q1_idx.items()}
    m1.update({r["question_id"]: _norm_row(r, True) for r in c1_idx.values()})
    m2 = {qid: _norm_row(r, False) for qid, r in q2_idx.items()}
    m2.update({r["question_id"]: _norm_row(r, True) for r in c2_idx.values()})
    common = sorted(set(m1.keys()) & set(m2.keys()))
    both_locked = [q for q in common if m1[q]["revealed"] and m2[q]["revealed"]]

    combined_metrics: Dict[str, Any] = {}
    for field in ("blind_correct", "visual_indispensable", "gt_correct", "natural", "approved"):
        pairs = [
            (m1[q][field], m2[q][field])
            for q in both_locked
            if m1[q].get(field) is not None and m2[q].get(field) is not None
        ]
        if pairs:
            combined_metrics[field] = _score_binary_pair(
                pairs,
                include_person_rates=same_pair,
                include_cohens_kappa=same_pair,
            )

    out: Dict[str, Any] = {
        "rater_pool_design": "same_rater_pair" if same_pair else "distinct_rater_pools",
        "qa_annotators": [qa1_raw, qa2_raw],
        "cf_annotators": [cf1_raw, cf2_raw],
        "combined_n_common_items": len(common),
        "combined_n_both_locked": len(both_locked),
        "combined_n_items": len(both_locked),
        "cross_file_overlap": 0,
        "combined_metrics": combined_metrics,
        "non_cf_100qa": res_qa,
        "all_cf": res_cf,
    }
    if same_pair:
        out["annotators"] = [qa1_raw, qa2_raw]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="CausalVisMem v2.1 Opaque-ID Two-Stage Human Validation Tool.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--release-dir", default=str(DEFAULT_RELEASE_DIR))
    p_exp.add_argument("--out-dir", default=str(DEFAULT_HV_DIR))
    p_exp.add_argument("--n", type=int, default=100)
    p_exp.add_argument("--seed", type=int, default=42)
    p_exp.add_argument("--perm-seed", type=int, default=None, help="Optional explicit permutation seed (default: fresh 64-bit CSPRNG).")

    p_cf = sub.add_parser("export-cf")
    p_cf.add_argument("--release-dir", default=str(DEFAULT_RELEASE_DIR))
    p_cf.add_argument("--out-dir", default=str(DEFAULT_HV_DIR))
    p_cf.add_argument("--seed", type=int, default=42)
    p_cf.add_argument("--perm-seed", type=int, default=None, help="Optional explicit permutation seed (default: fresh 64-bit CSPRNG).")

    p_sc = sub.add_parser("score")
    p_sc.add_argument("ann1", type=Path)
    p_sc.add_argument("ann2", type=Path, nargs="?", default=None)
    p_sc.add_argument("--key", type=Path, default=None, help="Coordinator key JSON (auto-discovered if omitted).")
    p_sc.add_argument("--stage1", type=Path, nargs="*", default=None, help="Retained original Stage-1 blind export(s) for tamper verification (required by default).")
    p_sc.add_argument("--allow-unverified-stage2-unsafe", action="store_true", help="Explicitly bypass mandatory retained Stage-1 cross-check (debug only; sets stage1_verified=False).")
    p_sc.add_argument("--release-dir", type=Path, default=DEFAULT_RELEASE_DIR)
    p_sc.add_argument("--prior-ratings", type=Path, nargs="*", default=None)

    p_comb = sub.add_parser("score-combined")
    p_comb.add_argument("--qa", type=Path, nargs=2, required=True, metavar=("QA_ANN1", "QA_ANN2"))
    p_comb.add_argument("--cf", type=Path, nargs=2, required=True, metavar=("CF_ANN1", "CF_ANN2"))
    p_comb.add_argument("--qa-key", type=Path, default=None)
    p_comb.add_argument("--cf-key", type=Path, default=None)
    p_comb.add_argument("--qa-stage1", type=Path, nargs=2, default=None)
    p_comb.add_argument("--cf-stage1", type=Path, nargs=2, default=None)
    p_comb.add_argument("--allow-unverified-stage2-unsafe", action="store_true", help="Explicitly bypass mandatory retained Stage-1 cross-check (debug only).")
    p_comb.add_argument("--release-dir", type=Path, default=DEFAULT_RELEASE_DIR)

    args = parser.parse_args()
    if args.cmd == "export":
        hp = export_validation_pack(Path(args.release_dir), Path(args.out_dir), n_total=args.n, seed=args.seed, perm_seed=args.perm_seed)
        print(f"Exported opaque-ID zero-gold Stage-1 + Stage-2 Audit {args.n}-QA v2.1 workbenches -> {hp}")
    elif args.cmd == "export-cf":
        hp = export_cf_workbench(Path(args.release_dir), Path(args.out_dir), seed=args.seed, perm_seed=args.perm_seed)
        print(f"Exported opaque-ID zero-gold Stage-1 + Stage-2 Audit CF v2.1 workbenches -> {hp}")
    elif args.cmd == "score":
        res = score_annotations(
            args.ann1,
            args.ann2,
            prior_paths=args.prior_ratings,
            key_path=args.key,
            stage1_paths=args.stage1,
            allow_unverified_stage2=args.allow_unverified_stage2_unsafe,
            release_dir=args.release_dir,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "score-combined":
        res = score_combined(
            args.qa[0],
            args.qa[1],
            args.cf[0],
            args.cf[1],
            qa_key_path=args.qa_key,
            cf_key_path=args.cf_key,
            qa_stage1_paths=args.qa_stage1,
            cf_stage1_paths=args.cf_stage1,
            allow_unverified_stage2=args.allow_unverified_stage2_unsafe,
            release_dir=args.release_dir,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
