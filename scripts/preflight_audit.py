"""CausalVisMem v2.1 Unbypassable 20-Check Preflight Hard-Assertion Suite & Full-Closure SHA-256 Locker.

Hardened after multi-round independent full-repository adversarial audits (Gate 1 + Gate 2 + Gate 3):
  - Supports `--no-write` for strictly read-only audit runs (does not touch results/preflight_audit_report.txt).
  - Check #01/#02 read REAL upstream YouCook2/COIN `video_id`s from `metadata.json` (never circular folder names).
  - Check #05 verifies 30/30 unseen EVI-CF query frames, 0 duplicate `(scenario, ref_session_pair)` groups,
    and exact `15 Approved / 15 Flagged` balance!
  - Check #07 exhaustively scans ALL standalone A-D choice letters in `swap_rationale`, `original_gold_answer`,
    and `counterfactual_gold_answer` across all 44 CFs (0 stale/double-permuted letters allowed!).
  - Check #08 verifies 159 unique QA, 44 unique CFs (14 image_swap + 30 feedback_flip), 0 Session-11
    project-photo mismatches, 0 wrong project names, all pruned QAs/CFs removed, 0 duplicate paraphrases,
    0 non-recipe `snake_case` / `FRAME_1` dialogue tokens, and clean word-boundary atomic nuggets.
  - Check #10 imports ALL 22 `ABSTENTION_STEM_TELLS` directly from `src/leak_gates.py`.
  - Check #12 tests exact integer-binned `compute_ece([0.4, 0.6], [True, False]) == 0.6` plus all Markdown/prose parsers.
  - Check #14 dry-runs ALL 10 reader architectures on an EVI-CF item for exact `CANONICAL_READER_SYSTEM_PROMPT`
    AND neutral `[Current Unseen Query Photo from User]:` user label parity!
  - Check #16 verifies ZERO cross-file overlap between `100qa` (100 Non-CF QA, `QA-001`..`QA-100`) and
    `44cf` (44 CF pairs, `CF-001`..`CF-044`, 60 resolved flipped sessions matching `_resolve_session_turns()`),
    zero Stage-1 / blind-pack canonical-ID, `subtask`, semantic-filename, or raw-gold leaks, tamper-locked Stage-2
    importers rejecting external canonical IDs, AND 100% synced zero-leak Chinese companion manuals!
  - Check #17 performs EXHAUSTIVE cell-by-cell numeric reconciliation of EVERY data row in ALL 5 LaTeX tables
    (`table1..5.tex`) + IR diagnostics (`ir_behavior_diagnostics_v21.json`) against `master_metrics_v21.json` AND
    directly cross-checks raw `records.jsonl`, BM25 ranking, `64x64` Pixel-L1, and zero spurious `CaptionRAG` errors!
  - Check #18 verifies `exact_sha256_missed == 0`, `external_sig_ambiguous == 0`, and integer-binned ECE values.
  - Check #19 verifies SIGIR 2027 metadata + compiled `tex_build_receipt_v21.json` (`<=6` body pages, 0 errors).
  - Check #20 verifies BOTH core full-closure SHA-256 lock (`675+` files) AND raw experiment `raw_records_sha256` (`46` files, `37,853` rows).

Usage:
    python scripts/preflight_audit.py --write-lock   # Generate full-closure results/preregistration_v21.json, then run all 20 checks
    python scripts/preflight_audit.py                # Run all 20 hard assertions and write report
    python scripts/preflight_audit.py --no-write     # Strictly read-only verification (0 disk writes)
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import types
from typing import Any, Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval_harness import compute_ece, is_abstention_choice_text  # noqa: E402
from src.leak_gates import (  # noqa: E402
    ABSTENTION_STEM_TELLS,
    parse_choice_and_confidence,
    parse_choice_letter,
)
from src.memory_agents import (  # noqa: E402
    CANONICAL_READER_SYSTEM_PROMPT,
    CaptionRAGAgent,
    FullContextMLLM,
    OracleCeilingAgent,
    RawPixelDeliveryAgent,
    StructuredUpdateMemoryAgent,
    VisStateMemAgent,
)
from src.external_baselines import (  # noqa: E402
    DenseMultimodalRetriever,
    DenseRawPixelAgent,
    DenseVisStateMemAgent,
    LLMConsolidatedMem0Agent,
    RealMem0LibraryAgent,
    mask_explicit_session_hints,
)
from src.schemas import QAItem, RenderedSession  # noqa: E402

RELEASE_V21 = ROOT / "data" / "release_v21"
DEV_DIR = ROOT / "data" / "release_dev"
LOCK_PATH = ROOT / "results" / "preregistration_v21.json"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_scenario_frames(base_dir: Path) -> Dict[str, Set[str]]:
    by_sc: Dict[str, Set[str]] = {}
    for sc_dir in sorted(p for p in base_dir.iterdir() if p.is_dir() and (p / "sessions.json").exists()):
        rels: Set[str] = set()
        for s in json.loads((sc_dir / "sessions.json").read_text(encoding="utf-8")):
            for t in s.get("turns", []):
                if t.get("image_rel"):
                    rels.add(t["image_rel"])
        for q in json.loads((sc_dir / "qa_verified.json").read_text(encoding="utf-8")):
            rels.update(q.get("evidence_frames", []))
            if q.get("query_image_rel"):
                rels.add(q["query_image_rel"])
        for c in json.loads((sc_dir / "counterfactuals.json").read_text(encoding="utf-8")):
            if c.get("original_image_rel"):
                rels.add(c["original_image_rel"])
            if c.get("counterfactual_image_rel"):
                rels.add(c["counterfactual_image_rel"])
        cm = json.loads((sc_dir / "caption_map.json").read_text(encoding="utf-8"))
        rels.update(cm.keys())
        by_sc[sc_dir.name] = rels
    return by_sc


def collect_closure_files() -> List[Path]:
    """Full execution + release closure: code, tests, secret-free configs, LICENSE, paper, tables, workbenches, v2.1/dev JSONs, and referenced frames."""
    forbidden = {".env", "providers.yaml"}
    files: List[Path] = []
    for rel in (
        "LICENSE",
        "DATASHEET.md",
        "REPRODUCIBILITY.md",
        "requirements.txt",
        "pyproject.toml",
        "configs/default.yaml",
        "configs/prompts.yaml",
        "configs/providers.example.yaml",
        "paper/main.tex",
        "paper/references.bib",
    ):
        p = ROOT / rel
        if p.exists():
            files.append(p)
    for folder in ("src", "scripts", "tests", "data/release_v21", "data/release_dev"):
        base = ROOT / folder
        if not base.exists():
            continue
        for f in sorted(base.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc" and f.name not in forbidden:
                files.append(f)
    for folder in ("results/human_validation_v21", "results/paper_assets_v21"):
        base = ROOT / folder
        if not base.exists():
            continue
        for f in sorted(base.rglob("*")):
            if f.is_file() and f.suffix not in (".png", ".pdf"):
                files.append(f)
    frame_rels: Set[str] = set()
    for d in (RELEASE_V21, DEV_DIR):
        for rels in collect_scenario_frames(d).values():
            frame_rels.update(rels)
    for rel in sorted(frame_rels):
        fp = ROOT / rel
        if fp.exists():
            files.append(fp)
    return sorted({f.resolve() for f in files}, key=lambda x: x.relative_to(ROOT).as_posix())


def collect_raw_record_files() -> List[Path]:
    """Collect all raw frozen, GPU, and v2.1 bridge `records.jsonl` + `summary.json` files."""
    files: Set[Path] = set()
    res_root = ROOT / "results"
    if not res_root.exists():
        return []
    for pat in (
        "frozen_test_*/records.jsonl",
        "frozen_test_*/summary.json",
        "v21_bridge_*/*/records.jsonl",
        "v21_bridge_*/*/summary.json",
    ):
        for p in res_root.glob(pat):
            if p.is_file():
                files.add(p.resolve())
    return sorted(files, key=lambda x: x.relative_to(ROOT).as_posix())


def write_full_closure_lock() -> Path:
    files = collect_closure_files()
    hashes = {f.relative_to(ROOT).as_posix(): sha256_file(f) for f in files}
    raw_files = collect_raw_record_files()
    raw_hashes: Dict[str, Dict[str, Any]] = {}
    total_raw_rows = 0
    for rf in raw_files:
        rel = rf.relative_to(ROOT).as_posix()
        n_lines = sum(1 for ln in rf.read_text(encoding="utf-8").splitlines() if ln.strip()) if rf.suffix == ".jsonl" else None
        if n_lines is not None:
            total_raw_rows += n_lines
        raw_hashes[rel] = {
            "sha256": sha256_file(rf),
            "bytes": rf.stat().st_size,
            **({"rows": n_lines} if n_lines is not None else {}),
        }
    payload = {
        "schema_version": "CausalVisMem-v2.1-FullClosureLock",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_locked_files": len(hashes),
        "total_raw_record_files": len(raw_hashes),
        "total_raw_jsonl_rows": total_raw_rows,
        "notes": (
            "Full execution closure covering src/, scripts/, tests/, secret-free configs/, LICENSE, requirements.txt, "
            "data/release_v21/, data/release_dev/, ALL referenced video keyframes, PLUS raw_records_sha256 locking every "
            "frozen/GPU/bridge records.jsonl and summary.json. Historical v2.0 remains untouched under data/release/ and results/preregistration.json."
        ),
        "sha256_manifest": hashes,
        "raw_records_sha256": raw_hashes,
    }
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOCK_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return LOCK_PATH


def _upstream_video_ids(sc_dir: Path) -> Set[str]:
    """Read REAL upstream YouCook2/COIN video_ids from scenario metadata.json (fail-closed if missing)."""
    mp = sc_dir / "metadata.json"
    if not mp.exists():
        return set()
    obj = json.loads(mp.read_text(encoding="utf-8"))
    if isinstance(obj.get("video_ids"), list):
        return {str(v) for v in obj["video_ids"] if v}
    if isinstance(obj.get("videos"), list):
        return {str(v.get("video_id") or v) for v in obj["videos"] if v}
    return set()


def _clean_tex_cell(cell: str) -> str:
    s = cell.strip()
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\quad\s*", "", s)
    return s.strip()


def _parse_tex_table_sections(tex_text: str) -> List[Tuple[str, List[List[str]]]]:
    """Parse LaTeX tabular rows grouped by `Backbone: <model>` section headers."""
    sections: List[Tuple[str, List[List[str]]]] = []
    cur_model = ""
    cur_rows: List[List[str]] = []
    for line in tex_text.splitlines():
        m_hdr = re.search(r"Backbone:\s*([^}]+)\}", line)
        if m_hdr:
            if cur_model:
                sections.append((cur_model, cur_rows))
            cur_model = m_hdr.group(1).strip()
            cur_rows = []
            continue
        if not cur_model:
            continue
        # Header rows occur BEFORE the first `Backbone:` line, so EVERY `& ... \\` row here is a real data row (incl. \textbf{VisStateMem...}!)
        if "&" in line and r"\\" in line and not line.strip().startswith(r"\multicolumn"):
            raw = line.split(r"\\")[0]
            cells = [_clean_tex_cell(c) for c in raw.split("&")]
            cur_rows.append(cells)
    if cur_model:
        sections.append((cur_model, cur_rows))
    return sections


def _reconcile_all_4_tables(mm: Dict[str, Any], assets_dir: Path) -> Tuple[int, int]:
    """Exhaustively compare EVERY numeric cell across table1..4.tex against master_metrics_v21.json."""
    mismatches = 0
    checked_cells = 0

    def _fmt_ratio(d: Any) -> str:
        if not d or d.get("n", 0) == 0:
            return "--"
        return f"{d['hits'] * 100.0 / d['n']:.1f}"

    # 1. Table 1 (all backbones, all 11 numeric columns)
    t1_map = {
        "Memory-Blind": ("full_context", "memory_blind"),
        "Text-Blind": ("full_context", "text_blind"),
        "Caption-Only": ("full_context", "caption_only"),
        "Mem0-Text (LLM)": ("fair_mem0_text", "full"),
        "Mem0 (Official SDK)": ("mem0ai_official", "full"),
        "CaptionRAG": ("caption_rag", "full"),
        "Mem0-Pixels (LLM)": ("fair_mem0_pixels", "full"),
        "FullContext (20 img)": ("full_context", "full"),
        "RawPixelDelivery": ("rawpixel_delivery", "full"),
        "VisStateMem v3 (Ours)": ("visstatemem", "full"),
        "Oracle Retrieval (Gold Sess.)": ("oracle", "oracle"),
    }
    t1_secs = _parse_tex_table_sections((assets_dir / "table1_main_results.tex").read_text(encoding="utf-8"))
    if not t1_secs:
        return 1, 0
    expected_t1 = {
        "gpt-4.1-mini", "gpt-5.4-mini", "gpt-5.4",
        "gemini-3.1-flash-lite", "gemini-3.5-flash-lite",
        "Qwen3-VL-8B-Instruct", "InternVL3-8B",
    }
    if not expected_t1.issubset({m for m, _ in t1_secs}):
        mismatches += len(expected_t1 - {m for m, _ in t1_secs})
    for model, rows in t1_secs:
        md = mm["models"].get(model)
        if not md:
            mismatches += 1
            continue
        for cells in rows:
            lbl = cells[0]
            spec = t1_map.get(lbl)
            if not spec or len(cells) != 12:
                mismatches += 1
                continue
            arch, arm = spec
            sn = f"{arch}_{model}"
            e = md["summary"].get(f"{sn}::{arm}")
            if not e:
                mismatches += 1
                continue
            bt = e["by_task"]
            cf = md["cf_exact"].get(sn) if arm in ("full", "oracle") else None
            ece_raw = e.get("metamemory_ece_raw")
            if not isinstance(ece_raw, (int, float)):
                ece_raw = e.get("metamemory_ece")
            expected = [
                _fmt_ratio(bt.get("VER")),
                _fmt_ratio(bt.get("ESB")),
                _fmt_ratio(bt.get("DVU")),
                _fmt_ratio(bt.get("EVI-CF")),
                _fmt_ratio(bt.get("CMC-ABS")),
                f"{e['hits'] * 100.0 / e['n']:.1f}",
                f"{cf['orig_on_cf_hits'] * 100.0 / cf['n_pairs']:.1f}" if cf else "--",
                f"{cf['cvc_hits'] * 100.0 / cf['n_pairs']:.1f}" if cf else "--",
                f"{cf['mpfr_hits'] * 100.0 / max(1, cf['mpfr_n']):.1f}" if cf else "--",
                f"{ece_raw:.3f}" if isinstance(ece_raw, (int, float)) else "--",
                f"{e['avg_input_tokens'] / 1000.0:.1f}K",
            ]
            for got, exp in zip(cells[1:], expected):
                checked_cells += 1
                if got != exp:
                    mismatches += 1

    # 2. Table 2 (ablation: all 8 numeric columns)
    t2_map = {
        "VisStateMem v3 (Full)": "visstatemem",
        "w/o Native Visual Units": "visstatemem_u0b1e1",
        "w/o Bi-Temporal Tracking": "visstatemem_u1b0e1",
        "w/o Contrastive EVI Delivery": "visstatemem_u1b1e0",
    }
    t2_secs = _parse_tex_table_sections((assets_dir / "table2_ablation.tex").read_text(encoding="utf-8"))
    if not t2_secs:
        return mismatches + 1, checked_cells
    if not {"gpt-4.1-mini", "gpt-5.4-mini"}.issubset({m for m, _ in t2_secs}):
        mismatches += 1
    for model, rows in t2_secs:
        md = mm["models"].get(model)
        if not md:
            mismatches += 1
            continue
        for cells in rows:
            arch = t2_map.get(cells[0])
            if not arch or len(cells) != 9:
                mismatches += 1
                continue
            sn = f"{arch}_{model}"
            e = md["summary"][f"{sn}::full"]
            cf = md["cf_exact"].get(sn, {})
            bt = e["by_task"]
            expected = [
                f"{e['hits']*100.0/e['n']:.1f}",
                _fmt_ratio(bt["DVU"]),
                _fmt_ratio(bt["ESB"]),
                _fmt_ratio(bt["EVI-CF"]),
                f"{cf.get('cvc_hits',0)*100.0/max(1,cf.get('n_pairs',1)):.1f}",
                f"{cf.get('swap_hits',0)*100.0/max(1,cf.get('swap_n',1)):.1f}",
                f"{cf.get('mpfr_hits',0)*100.0/max(1,cf.get('mpfr_n',1)):.1f}",
                f"{e['avg_input_tokens']/1000.0:.2f}K",
            ]
            for got, exp in zip(cells[1:], expected):
                checked_cells += 1
                if got != exp:
                    mismatches += 1

    # 3. Table 3 (open-ended RRG: all 6 numeric columns)
    t3_map = {
        "FullContext (20 img)": ("full_context", "full"),
        "RawPixelDelivery": ("rawpixel_delivery", "full"),
        "VisStateMem v3 (Ours)": ("visstatemem", "full"),
        "Oracle Retrieval (Gold Sess.)": ("oracle", "oracle"),
    }
    t3_secs = _parse_tex_table_sections((assets_dir / "table3_open_rrg.tex").read_text(encoding="utf-8"))
    if not t3_secs:
        return mismatches + 1, checked_cells
    if not {"gpt-4.1-mini", "gpt-5.4"}.issubset({m for m, _ in t3_secs}):
        mismatches += 1
    for model, rows in t3_secs:
        od = mm["open_rrg"].get(model, {}).get("systems", {})
        for cells in rows:
            spec = t3_map.get(cells[0])
            if not spec or len(cells) != 7:
                mismatches += 1
                continue
            arch, arm = spec
            d = od.get(f"{arch}_{model}::{arm}")
            if not d:
                mismatches += 1
                continue
            mcq = d["mcq"]["hits"] * 100.0 / d["mcq"]["n"]
            j2 = d["open_j2_primary"]["hits"] * 100.0 / d["open_j2_primary"]["n"]
            j1 = d["open_j1_strict_same_rubric"]["hits"] * 100.0 / d["open_j1_strict_same_rubric"]["n"]
            evi_j2 = d["evi_j2"]["hits"] * 100.0 / max(1, d["evi_j2"]["n"])
            expected = [f"{mcq:.1f}", f"{j2:.1f}", f"{mcq-j2:+.1f}", f"{j1:.1f}", f"{mcq-j1:+.1f}", f"{evi_j2:.1f}"]
            for got, exp in zip(cells[1:], expected):
                checked_cells += 1
                if got != exp:
                    mismatches += 1

    # 4. Table 4 (dense & no-hint: all 7 numeric columns)
    t4_map = {
        "BM25 Hybrid + RawPixel (Standard)": "rawpixel_delivery",
        "BM25 Hybrid + VisStateMem v3 (Standard)": "visstatemem",
        "Dense Embed + RawPixel (Standard)": "dense_rawpixel",
        "Dense Embed + VisStateMem v3 (Standard)": "dense_visstatemem",
        "Dense Embed + RawPixel (No-Session-Hint)": "dense_rawpixel_nohint",
        "Dense Embed + VisStateMem v3 (No-Session-Hint)": "dense_visstatemem_nohint",
    }
    t4_secs = _parse_tex_table_sections((assets_dir / "table4_dense_nohint.tex").read_text(encoding="utf-8"))
    if not t4_secs:
        return mismatches + 1, checked_cells
    if not {"gpt-4.1-mini", "Qwen3-VL-8B-Instruct"}.issubset({m for m, _ in t4_secs}):
        mismatches += 1
    for model, rows in t4_secs:
        md = mm["models"].get(model)
        if not md:
            mismatches += 1
            continue
        recalls = md["retrieval_recall"]
        for cells in rows:
            arch = t4_map.get(cells[0])
            if not arch or len(cells) != 8:
                mismatches += 1
                continue
            sn = f"{arch}_{model}"
            e = md["summary"][f"{sn}::full"]
            cf = md["cf_exact"].get(sn, {})
            rk = recalls.get(sn)
            expected = [
                f"{rk['hits']*100.0/rk['n']:.1f}" if rk and rk["n"] > 0 else "--",
                f"{e['hits']*100.0/e['n']:.1f}",
                _fmt_ratio(e["by_task"]["VER"]),
                _fmt_ratio(e["by_task"]["DVU"]),
                f"{cf.get('cvc_hits',0)*100.0/max(1,cf.get('n_pairs',1)):.1f}",
                f"{cf.get('swap_hits',0)*100.0/max(1,cf.get('swap_n',1)):.1f}",
                f"{cf.get('mpfr_hits',0)*100.0/max(1,cf.get('mpfr_n',1)):.1f}",
            ]
            for got, exp in zip(cells[1:], expected):
                checked_cells += 1
                if got != exp:
                    mismatches += 1

    return mismatches, checked_cells


def _reconcile_table5_and_ir(
    mm: Dict[str, Any],
    assets_dir: Path,
    *,
    gpu_bundle_mode: bool = False,
) -> Tuple[int, int]:
    """Exhaustively compare table5_v21_bridge.tex & ir_behavior_diagnostics_v21.json against recomputed & raw records."""
    mismatches = 0
    checked_cells = 0

    def _fmt_ratio(d: Any) -> str:
        if not d or d.get("n", 0) == 0:
            return "--"
        return f"{d['hits'] * 100.0 / d['n']:.1f}"

    t5_path = assets_dir / "table5_v21_bridge.tex"
    ir_path = assets_dir / "ir_behavior_diagnostics_v21.json"
    if not t5_path.exists() or not ir_path.exists():
        return 1, 0
    if not ((assets_dir / "fig7_ir_and_flip_asymmetry.pdf").exists() and (assets_dir / "fig7_ir_and_flip_asymmetry.png").exists()):
        mismatches += 1

    t5_map = {
        "Memory-Blind": ("full_context", "memory_blind"),
        "Text-Blind": ("full_context", "text_blind"),
        "Caption-Only": ("full_context", "caption_only"),
        "Mem0-Text (LLM)": ("fair_mem0_text", "full"),
        "CaptionRAG": ("caption_rag", "full"),
        "Mem0-Pixels (LLM)": ("fair_mem0_pixels", "full"),
        "FullContext (20 img)": ("full_context", "full"),
        "RawPixelDelivery": ("rawpixel_delivery", "full"),
        "VisStateMem v3 (Ours)": ("visstatemem", "full"),
        "w/o Native Visual Units": ("visstatemem_u0b1e1", "full"),
        "w/o Bi-Temporal Tracking": ("visstatemem_u1b0e1", "full"),
        "w/o Contrastive EVI": ("visstatemem_u1b1e0", "full"),
        "Oracle Retrieval (Gold Sess.)": ("oracle", "oracle"),
    }
    t5_secs = _parse_tex_table_sections(t5_path.read_text(encoding="utf-8"))
    if not t5_secs:
        return mismatches + 1, checked_cells
    bridge_models = mm.get("v21_unified_bridge") or {}
    open_v21 = mm.get("open_rrg_v21") or {}
    required_backbones = {"gpt-4.1-mini", "gemini-3.5-flash-lite"}
    required_labels = {
        "Memory-Blind", "Text-Blind", "Caption-Only", "CaptionRAG",
        "FullContext (20 img)", "RawPixelDelivery", "VisStateMem v3 (Ours)",
        "w/o Native Visual Units", "w/o Bi-Temporal Tracking", "w/o Contrastive EVI",
        "Oracle Retrieval (Gold Sess.)",
    }
    seen_backbones: Set[str] = set()
    for hdr, rows in t5_secs:
        bm = hdr.split()[0].strip()
        seen_backbones.add(bm)
        seen_labels = {c[0] for c in rows if c}
        if not required_labels.issubset(seen_labels):
            mismatches += len(required_labels - seen_labels)
        bd = bridge_models.get(bm)
        if not bd:
            mismatches += 1
            continue
        bs = bd.get("summary", {})
        bcf = bd.get("cf_exact", {})
        bod = (open_v21.get(bm) or {}).get("systems", {})
        for cells in rows:
            spec = t5_map.get(cells[0])
            if not spec or len(cells) != 10:
                mismatches += 1
                continue
            arch, arm = spec
            sn = f"{arch}_{bm}"
            key = f"{sn}::{arm}"
            e = bs.get(key)
            if not e or int(e.get("n", 0)) != 159:
                mismatches += 1
                continue
            cf = bcf.get(sn) if arm in ("full", "oracle") else None
            if cf and int(cf.get("n_pairs", 0)) != 44:
                mismatches += 1
                continue
            bt = e["by_task"]
            od_item = bod.get(key)
            ece_raw = e.get("metamemory_ece_raw")
            expected = [
                f"{e['hits']*100.0/e['n']:.1f}",
                _fmt_ratio(bt.get("DVU")),
                _fmt_ratio(bt.get("EVI-CF")),
                f"{cf['cvc_hits']*100.0/cf['n_pairs']:.1f}" if cf else "--",
                f"{cf['mpfr_hits']*100.0/max(1,cf['mpfr_n']):.1f}" if cf else "--",
                f"{ece_raw:.3f}" if isinstance(ece_raw, (int, float)) else "--",
                f"{od_item['open_j2_primary']['hits']*100.0/od_item['open_j2_primary']['n']:.1f}" if od_item else "--",
                f"{od_item['open_j1_strict_same_rubric']['hits']*100.0/od_item['open_j1_strict_same_rubric']['n']:.1f}" if od_item else "--",
                f"{e['avg_input_tokens']/1000.0:.1f}K",
            ]
            for got, exp in zip(cells[1:], expected):
                checked_cells += 1
                if got != exp:
                    mismatches += 1
    if not required_backbones.issubset(seen_backbones):
        mismatches += len(required_backbones - seen_backbones)

    from scripts.analyze_ir_and_behavior import compute_ir_ranking, compute_pixel_l1_baseline  # noqa: E402
    ir = json.loads(ir_path.read_text(encoding="utf-8"))
    bm25_live = compute_ir_ranking(RELEASE_V21)
    bm25_ship = ir.get("bm25_ir_ranking") or {}
    for mode in ("std", "nohint"):
        for field in ("evhit4_hits", "hit1_pct", "rec4_pct", "mrr", "ndcg4"):
            checked_cells += 1
            if bm25_ship.get("modes", {}).get(mode, {}).get(field) != bm25_live["modes"][mode][field]:
                mismatches += 1
    checked_cells += 1
    if bm25_ship.get("n") != 159:
        mismatches += 1

    # Recompute BOTH unrestricted & ev_sessions_scoped 64x64 Pixel-L1 directly (hits, pcts, and miss lists!)
    px_live = compute_pixel_l1_baseline(RELEASE_V21)
    px = ir.get("pixel_l1_64x64_baseline") or {}
    px_ev = px.get("ev_sessions_scoped") or {}
    px_ev_live = px_live["ev_sessions_scoped"]
    for ship_obj, live_obj in ((px, px_live), (px_ev, px_ev_live)):
        for kf in ("n_evi_cf", "orig_hits", "orig_pct", "flip_hits", "flip_pct", "mpfr_hits", "mpfr_pct", "misses_orig", "misses_flip"):
            checked_cells += 1
            if ship_obj.get(kf) != live_obj.get(kf):
                mismatches += 1

    # Direct raw records.jsonl cross-check on unified bridges & InternVL asymmetry (fail-closed unless gpu_bundle_mode!)
    qa_ids = {
        q["question_id"]
        for sc in RELEASE_V21.iterdir()
        if sc.is_dir() and (sc / "qa_verified.json").exists()
        for q in json.loads((sc / "qa_verified.json").read_text(encoding="utf-8"))
    }
    cf_meta = {
        c["pair_id"]: c
        for sc in RELEASE_V21.iterdir()
        if sc.is_dir() and (sc / "counterfactuals.json").exists()
        for c in json.loads((sc / "counterfactuals.json").read_text(encoding="utf-8"))
    }
    iv = ((ir.get("feedback_flip_asymmetry") or {}).get("InternVL3-8B") or {}).get("visstatemem_InternVL3-8B") or {}
    if not gpu_bundle_mode:
        internvl_rp = ROOT / "results" / "frozen_test_v21_InternVL3-8B_core5" / "records.jsonl"
        if not internvl_rp.exists():
            mismatches += 1
        else:
            iv_recs = [json.loads(ln) for ln in internvl_rp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            iv_orig = {r["question_id"]: r for r in iv_recs if r.get("system_name") == "visstatemem_InternVL3-8B" and r.get("arm") == "full" and r.get("question_id") in qa_ids}
            iv_cf = {r["question_id"]: r for r in iv_recs if r.get("system_name") == "visstatemem_InternVL3-8B" and r.get("arm") == "counterfactual_swap" and r.get("question_id") in cf_meta}
            ar_b = ra_b = ra_rej = 0
            for pid, cm in cf_meta.items():
                if cm.get("intervention_type") != "feedback_flip" or pid not in iv_cf or cm["question_id"] not in iv_orig:
                    continue
                o_r, c_r = iv_orig[cm["question_id"]], iv_cf[pid]
                o_ok, c_ok = bool(o_r.get("mcq_correct")), bool(c_r.get("mcq_correct"))
                if "approv" in (cm.get("original_gold_answer") or "").lower():
                    ar_b += int(o_ok and c_ok)
                else:
                    ra_b += int(o_ok and c_ok)
                    if o_ok and not c_ok and c_r.get("pred_choice") == o_r.get("pred_choice"):
                        ra_rej += 1
            for kf, live_v in (("app_to_rej_both", ar_b), ("rej_to_app_both", ra_b), ("rej_to_app_always_rej_err", ra_rej)):
                checked_cells += 1
                if iv.get(kf) != live_v:
                    mismatches += 1

        raw_checks = [
            ("results/v21_bridge_gpt41mini_core/v21_bridge_gpt41mini_ret/records.jsonl", "visstatemem_gpt-4.1-mini", "full", 143),
            ("results/v21_bridge_gpt41mini_core/v21_bridge_gpt41mini_fc/records.jsonl", "full_context_gpt-4.1-mini", "full", 134),
            ("results/v21_bridge_gpt41mini_core/v21_bridge_gpt41mini_abl/records.jsonl", "visstatemem_u0b1e1_gpt-4.1-mini", "full", 108),
            ("results/v21_bridge_gpt41mini_open_rrg/v21_bridge_gpt41mini_open_rrg/records.jsonl", "visstatemem_gpt-4.1-mini", "full", 143),
            ("results/v21_bridge_gemini35_core/v21_bridge_gemini35_core/records.jsonl", "visstatemem_gemini-3.5-flash-lite", "full", 145),
            ("results/v21_bridge_gemini35_fc/v21_bridge_gemini35_fc/records.jsonl", "full_context_gemini-3.5-flash-lite", "full", 145),
            ("results/v21_bridge_gemini35_abl/v21_bridge_gemini35_abl/records.jsonl", "visstatemem_u0b1e1_gemini-3.5-flash-lite", "full", 121),
        ]
        for rel_rp, sname, arm, exp_hits in raw_checks:
            rp = ROOT / rel_rp
            checked_cells += 1
            if not rp.exists():
                mismatches += 1
                continue
            recs_s = [json.loads(ln) for ln in rp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            m_hits = sum(1 for r in recs_s if r.get("system_name") == sname and r.get("arm") == arm and r.get("question_id") in qa_ids and r.get("mcq_correct"))
            if m_hits != exp_hits:
                mismatches += 1
    else:
        for kf, ev in (("app_to_rej_both", 9), ("rej_to_app_both", 0), ("rej_to_app_always_rej_err", 10)):
            checked_cells += 1
            if iv.get(kf) != ev:
                mismatches += 1

    for m, sys_map in (ir.get("stored_evhit4_by_task") or {}).items():
        rk_all = mm.get("models", {}).get(m, {}).get("retrieval_recall", {})
        for sn, info in sys_map.items():
            ref = rk_all.get(sn)
            checked_cells += 1
            if not ref or int(info.get("hits", -1)) != int(ref.get("hits", -2)) or int(info.get("n", -1)) != int(ref.get("n", -2)):
                mismatches += 1
    return mismatches, checked_cells


def run_all_20_checks(*, gpu_bundle_mode: bool = False) -> Tuple[bool, List[Tuple[int, str, bool, str]]]:
    results: List[Tuple[int, str, bool, str]] = []

    def record(idx: int, name: str, ok: bool, detail: str) -> None:
        results.append((idx, name, ok, detail))

    test_scs = sorted(p for p in RELEASE_V21.iterdir() if p.is_dir() and (p / "qa_verified.json").exists())
    dev_scs = sorted(p for p in DEV_DIR.iterdir() if p.is_dir() and (p / "qa_verified.json").exists())

    # Check 1: 36 REAL upstream YouCook2/COIN video_ids & 0 cross-scenario frame MD5 overlap
    all_vid_lists = [(sc.name, _upstream_video_ids(sc)) for sc in (test_scs + dev_scs)]
    total_vids = sum(len(v) for _, v in all_vid_lists)
    uniq_vids = set().union(*(v for _, v in all_vid_lists)) if all_vid_lists else set()
    sc_md5s: Dict[str, Set[str]] = {}
    for d in (RELEASE_V21, DEV_DIR):
        for sc_name, rels in collect_scenario_frames(d).items():
            sc_md5s[sc_name] = {md5_file(ROOT / r) for r in rels if (ROOT / r).exists()}
    md5_seen: Dict[str, str] = {}
    cross_md5_dups = 0
    for sc_name, mset in sc_md5s.items():
        for h in mset:
            if h in md5_seen and md5_seen[h] != sc_name:
                cross_md5_dups += 1
            md5_seen[h] = sc_name
    record(
        1,
        "36 unique upstream video_ids (metadata.json) & 0 cross-scenario frame MD5 overlap",
        total_vids == 36 and len(uniq_vids) == 36 and cross_md5_dups == 0,
        f"total_upstream_vids={total_vids}, unique={len(uniq_vids)}, cross_sc_md5_dups={cross_md5_dups}",
    )

    # Check 2: Strict Dev/Test isolation
    test_vids = set().union(*(_upstream_video_ids(s) for s in test_scs))
    dev_vids = set().union(*(_upstream_video_ids(s) for s in dev_scs))
    test_qids = {q["question_id"] for s in test_scs for q in json.loads((s / "qa_verified.json").read_text(encoding="utf-8"))}
    dev_qids = {q["question_id"] for s in dev_scs for q in json.loads((s / "qa_verified.json").read_text(encoding="utf-8"))}
    test_pids = {c["pair_id"] for s in test_scs for c in json.loads((s / "counterfactuals.json").read_text(encoding="utf-8"))}
    dev_pids = {c["pair_id"] for s in dev_scs for c in json.loads((s / "counterfactuals.json").read_text(encoding="utf-8"))}
    test_fsha = {sha256_file(ROOT / r) for rels in collect_scenario_frames(RELEASE_V21).values() for r in rels if (ROOT / r).exists()}
    dev_fsha = {sha256_file(ROOT / r) for rels in collect_scenario_frames(DEV_DIR).values() for r in rels if (ROOT / r).exists()}
    ok2 = len(test_vids) == 27 and len(dev_vids) == 9 and not (test_vids & dev_vids) and not (test_qids & dev_qids) and not (test_pids & dev_pids) and not (test_fsha & dev_fsha)
    record(
        2,
        "Strict Dev/Test isolation (27/9 upstream videos, IDs, frame SHA-256)",
        ok2,
        f"test_v={len(test_vids)}, dev_v={len(dev_vids)}, vid_ov={len(test_vids&dev_vids)}, q_ov={len(test_qids&dev_qids)}, sha_ov={len(test_fsha&dev_fsha)}",
    )

    # Check 3: Zero missing referenced images
    missing_imgs = [
        r
        for d in (RELEASE_V21, DEV_DIR)
        for rels in collect_scenario_frames(d).values()
        for r in rels
        if not (ROOT / r).exists()
    ]
    record(3, "Zero missing referenced frame images", len(missing_imgs) == 0, f"missing={len(missing_imgs)}")

    # Checks 4-11
    missing_ev_sess = 0
    ev_frame_not_in_sess = 0
    stem_sid_mismatch = 0
    evi_leaked_query = 0
    evi_query_frames: List[str] = []
    evi_ref_pairs: List[Tuple[str, Tuple[int, ...]]] = []
    evi_verdicts: Counter[str] = Counter()
    s11_items = 0
    s11_video2_frames = 0
    snake_leaks = 0
    frame1_leaks = 0
    bad_abs_flags = 0
    wrong_proj_mentions = 0
    dvu_bad_order = 0
    cf_noop = 0
    stale_cf_letters = 0
    dropped_flip_clauses = 0
    swap_longest_hits = 0
    swap_total_n = 0
    all_qas: List[Dict[str, Any]] = []
    all_cfs: List[Dict[str, Any]] = []
    loftus_total = 0
    loftus_verified = 0
    stem_tell_leaks = 0
    bad_unans_gates = 0
    truncated_nuggets = 0
    snake_re = re.compile(r"\b(?!recipe_\d+\b)[a-z][a-z0-9]*_[a-z0-9_]+\b")

    for sc_dir in test_scs:
        meta_obj = json.loads((sc_dir / "metadata.json").read_text(encoding="utf-8"))
        slot_to_cls = {
            v["video_slot"]: v["task_class"]
            for v in meta_obj.get("videos", [])
            if isinstance(v, dict) and v.get("video_slot") and v.get("task_class")
        }
        all_sc_cls = set(slot_to_cls.values())
        sessions = json.loads((sc_dir / "sessions.json").read_text(encoding="utf-8"))
        sess_by_id = {s["session_id"]: s for s in sessions}
        # Check repaired Session 11 (must NOT attach video2 frames) and zero snake_case schema leaks across all turns!
        s11 = sess_by_id.get(11)
        if s11:
            for t in s11.get("turns", []):
                if t.get("share_image") and "/video2/" in str(t.get("image_rel") or ""):
                    s11_video2_frames += 1
        for s in sessions:
            for t in s.get("turns", []):
                txt_t = str(t.get("text") or "")
                if snake_re.search(txt_t):
                    snake_leaks += 1
                if re.search(r"\bFRAME_\d+\b", txt_t):
                    frame1_leaks += 1
        sess_frames = {
            sid: {t["image_rel"] for t in s["turns"] if t.get("share_image") and t.get("image_rel")}
            for sid, s in sess_by_id.items()
        }
        all_hist_frames = set().union(*sess_frames.values())
        qas = json.loads((sc_dir / "qa_verified.json").read_text(encoding="utf-8"))
        cfs = json.loads((sc_dir / "counterfactuals.json").read_text(encoding="utf-8"))
        qa_by_id = {q["question_id"]: q for q in qas}
        all_qas.extend(qas)
        all_cfs.extend(cfs)

        for q in qas:
            exp_abs = [k for k in ("A", "B", "C", "D") if is_abstention_choice_text(q["choices"].get(k, ""))]
            if q.get("abstention_choices") != exp_abs:
                bad_abs_flags += 1
            if 11 in q["evidence_sessions"]:
                s11_items += 1
            q_slots = {
                m.group(1)
                for f in q.get("evidence_frames", [])
                for m in [re.search(r"/(video\d+)/", f)]
                if m
            }
            q_cls = {slot_to_cls[sl] for sl in q_slots if sl in slot_to_cls}
            if q_cls:
                for oc in (all_sc_cls - q_cls):
                    if re.search(rf"\b{re.escape(oc)}\b", q["question"]):
                        wrong_proj_mentions += 1
            for sid in q["evidence_sessions"]:
                if sid not in sess_by_id:
                    missing_ev_sess += 1
            ev_pool = set().union(*(sess_frames.get(sid, set()) for sid in q["evidence_sessions"]))
            for ef in q["evidence_frames"]:
                if ef not in ev_pool:
                    ev_frame_not_in_sess += 1
            stem_sids = {int(x) for x in re.findall(r"Session\s+(\d+)", q["question"])}
            if stem_sids and not stem_sids.issubset(set(q["evidence_sessions"])):
                stem_sid_mismatch += 1

            if q["task_type"] == "EVI-CF":
                qf = q.get("query_image_rel")
                if not qf or qf in all_hist_frames:
                    evi_leaked_query += 1
                if qf:
                    evi_query_frames.append(qf)
                evi_ref_pairs.append((sc_dir.name, tuple(sorted(q["evidence_sessions"]))))
                g_txt = q["choices"].get(q["correct_choice"], "")
                evi_verdicts["Approved" if g_txt.startswith("Approved") else "Flagged"] += 1

            if q["task_type"] == "DVU" and len(q["evidence_frames"]) >= 2:
                if q["evidence_frames"][0] == q["evidence_frames"][1]:
                    dvu_bad_order += 1
                f0_sids = [sid for sid, fs in sess_frames.items() if q["evidence_frames"][0] in fs]
                f1_sids = [sid for sid, fs in sess_frames.items() if q["evidence_frames"][1] in fs]
                if f0_sids and f1_sids and min(f0_sids) >= max(f1_sids):
                    dvu_bad_order += 1

            # Check 10: ALL 22 ABSTENTION_STEM_TELLS imported from src.leak_gates
            ql = q["question"].lower()
            if any(re.search(rf"\b{re.escape(phrase)}\b", ql) for phrase in ABSTENTION_STEM_TELLS):
                stem_tell_leaks += 1
            if q.get("is_unanswerable"):
                ga = q.get("gate_audit") or {}
                if (
                    ga.get("gate2_blind_hits") != -1
                    or ga.get("gate2_rotations") != 0
                    or ga.get("gate2_passed") is not None
                    or ga.get("gate3_caption_hits") != -1
                    or ga.get("gate3_caption_bypass_passed") is not False
                    or ga.get("gate4_prior_hits") != -1
                    or ga.get("gate4_prior_passed") is not None
                ):
                    bad_unans_gates += 1

            # Check for mid-word truncated nuggets (e.g. ending in 'behind th')
            choice_words = set(re.findall(r"[a-z]{3,}", (q["choices"].get(q["correct_choice"], "") + " " + q.get("gold_answer", "")).lower()))
            for nug in q.get("atomic_nuggets", []):
                last_tok = nug.strip().split()[-1].lower().strip(".,;:") if nug.strip() else ""
                if len(last_tok) in (1, 2) and last_tok not in {"a", "an", "in", "on", "to", "of", "at", "by", "up", "no", "or", "is", "it", "as", "cm", "mm", "oz", "ml", "lb", "2d", "3d"}:
                    if any(w.startswith(last_tok) and len(w) > len(last_tok) for w in choice_words):
                        truncated_nuggets += 1

            # Check 11: Strict Loftus misinformation verification
            if q.get("subtask") == "loftus_verbal_misinformation":
                loftus_total += 1
                vis_sids = [sid for sid in q["evidence_sessions"] if sess_frames.get(sid) & set(q["evidence_frames"])]
                min_vis = min(vis_sids) if vis_sids else 0
                misinfo_sids = [sid for sid in q["evidence_sessions"] if sid > min_vis]
                later_turns = [
                    t["text"] for sid in misinfo_sids if sid in sess_by_id for t in sess_by_id[sid]["turns"]
                ]
                later_blob = " ".join(later_turns).lower()
                scrubbed = "was as shown in that earlier reference" in later_blob
                stop = {"the", "and", "that", "this", "with", "from", "into", "were", "have", "been", "session", "photo", "earlier", "shown", "visible", "cannot", "determined"}
                wrong_words = set()
                for k_ch, v_ch in q["choices"].items():
                    if k_ch != q["correct_choice"]:
                        wrong_words.update(w for w in re.findall(r"[a-z]{4,}", v_ch.lower()) if w not in stop)
                has_distractor_overlap = any(w in later_blob for w in wrong_words)
                if misinfo_sids and (not scrubbed) and has_distractor_overlap:
                    loftus_verified += 1

        for c in cfs:
            qa_ref = qa_by_id.get(c["question_id"])
            oc, cc = c["original_choice"], c["counterfactual_choice"]
            if not qa_ref or oc != qa_ref["correct_choice"] or oc == cc:
                cf_noop += 1
            # Exhaustive standalone A-D check on swap_rationale + original/counterfactual gold answers!
            rat = c.get("swap_rationale") or ""
            for m_arr in re.finditer(r"\b([ABCD])\s*(?:->|→)\s*([ABCD])\b", rat):
                if (m_arr.group(1), m_arr.group(2)) != (oc, cc):
                    stale_cf_letters += 1
            for m_ft in re.finditer(r"(?i:\bfrom)\s+([ABCD])\s+(?i:to)\s+([ABCD])\b", rat):
                if (m_ft.group(1), m_ft.group(2)) != (oc, cc):
                    stale_cf_letters += 1
            for m_ins in re.finditer(r"(?i:\bto)\s+([ABCD])\s+(?i:instead\s+of)\s+([ABCD])\b", rat):
                if (m_ins.group(1), m_ins.group(2)) != (cc, oc):
                    stale_cf_letters += 1
            for m_lit in re.finditer(r"\b(?:[BCD]|A(?!\s+[a-z]))\b", rat):
                if m_lit.group(0) not in (oc, cc):
                    stale_cf_letters += 1
            for fld, exp_l in (("original_gold_answer", oc), ("counterfactual_gold_answer", cc)):
                txt_g = c.get(fld) or ""
                for m_lit in re.finditer(r"\b(?:[BCD]|A(?!\s+[a-z]))\b", txt_g):
                    if m_lit.group(0) != exp_l:
                        stale_cf_letters += 1

            if c["intervention_type"] == "image_swap":
                swap_total_n += 1
                if qa_ref:
                    longest_l = max(("A", "B", "C", "D"), key=lambda k: len(qa_ref["choices"][k]))
                    if longest_l == cc:
                        swap_longest_hits += 1
                p1 = ROOT / c["original_image_rel"]
                p2 = ROOT / c["counterfactual_image_rel"]
                if not p1.exists() or not p2.exists() or md5_file(p1) == md5_file(p2):
                    cf_noop += 1
            elif c["intervention_type"] == "feedback_flip":
                ovs = c.get("turn_overrides") or []
                if not ovs:
                    cf_noop += 1
                ov_map = {(int(ov["session_id"]), ov["frame_rel"]): ov["replacement_text"] for ov in ovs}
                for ov in ovs:
                    s = sess_by_id.get(ov["session_id"])
                    if not s or not any(t.get("image_rel") == ov["frame_rel"] for t in s["turns"]):
                        cf_noop += 1
                    else:
                        orig_t = next((t["text"] for t in s["turns"] if t.get("image_rel") == ov["frame_rel"]), "")
                        rep_t = ov["replacement_text"]
                        if ("personal rule" in orig_t.lower() or "new rule" in orig_t.lower()) and (
                            "personal rule" not in rep_t.lower() and "new rule" not in rep_t.lower()
                        ):
                            dropped_flip_clauses += 1
                        if "by the way, back in session" in orig_t.lower() and "by the way, back in session" not in rep_t.lower():
                            dropped_flip_clauses += 1
                # Full 20-session resolved history audit (all 600 sessions across 30 feedback_flip pairs!)
                from src.memory_agents import _day_token_to_regex, _extract_own_day_tokens, _resolve_session_turns
                from src.schemas import RenderedSession
                rsessions = [RenderedSession.model_validate(x) for x in sessions]
                ov_sids = {int(ov["session_id"]) for ov in ovs}
                ov_pol = {int(ov["session_id"]): ("APPROVED" in ov["replacement_text"].upper() or "PREFERRED" in ov["replacement_text"].upper()) for ov in ovs}
                ov_days = {rs.session_id: _extract_own_day_tokens(rs) for rs in rsessions if rs.session_id in ov_sids}
                for rs in rsessions:
                    for orig_turn, rtxt in _resolve_session_turns(rs, ov_map, all_sessions=rsessions):
                        ol, rl = orig_turn.text.lower(), rtxt.lower()
                        for marker, req in (
                            ("personal rule", ("personal rule", "new rule")),
                            ("by the way, back in session", ("by the way, back in session",)),
                            ("retired on day", ("retired on day",)),
                            ("replaces the previous", ("replaces the previous",)),
                            ("replaces the rejected checkpoint", ("replaces the checkpoint", "replaces the approved", "replaces the rejected checkpoint")),
                            ("keep all small hardware secured", ("keep all small hardware secured",)),
                            ("ensure all small parts are secured", ("small parts are secured",)),
                            ("it's day 67", ("it's day 67",)),
                            ("circle back to the makematchatea project", ("circle back to the makematchatea project",)),
                            ("switch over to more recipe_111", ("switch over to more recipe_111",)),
                            ("categorized correctly", ("categorized correctly",)),
                            ("all prior rules have been successfully applied", ("all prior rules have been successfully applied",)),
                            ("routine hands-on protocol", ("routine hands-on protocol",)),
                            ("having these rules", ("having these rules",)),
                            ("loosening the fasteners first", ("loosening the fasteners first",)),
                            ("retirement of the old session", ("retirement of the old session",)),
                        ):
                            if marker in ol and not any(k in rl for k in req):
                                dropped_flip_clauses += 1
                        if re.search(r"\ban\s+(?:logged|recorded|session|day|today's)\b|\bcheckpoint\s+point\b|\bone\s+the\b", rtxt, re.I):
                            dropped_flip_clauses += 1
                        if rs.session_id in ov_sids:
                            if re.search(
                                r"left\s+it\s+on\s+the\s+heat\s+too\s+long|made\s+all\s+the\s+difference|"
                                r"the\s+issue\s+was\s+mostly\s+pacing|pacing\s+changes\s+worked\s+out|"
                                r"about\s+the\s+timing\s+issue|but\s+looking\s+at\s+the\s+image",
                                rl,
                            ):
                                dropped_flip_clauses += 1
                        if rs.session_id not in ov_sids:
                            for osid, new_app in ov_pol.items():
                                if osid >= rs.session_id:
                                    continue
                                ref_pats = [rf"\bsession\s+{osid}\b"] + [_day_token_to_regex(d) for d in ov_days.get(osid, [])]
                                for rp in ref_pats:
                                    if not re.search(rp, rl):
                                        continue
                                    if not new_app and re.search(
                                        rf"(?:approved|preferred)\s+(?:[^.!?]*?{rp}|{rp}[^.!?]*?(?:benchmark|standard))|"
                                        rf"{rp}\s+(?:visual\s+)?(?:benchmark|standard)|what\s+target\s+to\s+aim\s+for|locked\s+in\s+during\s+{rp}",
                                        rl,
                                    ):
                                        dropped_flip_clauses += 1
                                    if new_app and re.search(
                                        rf"(?:rejection|rejected\s+(?:attempt|state|checkpoint))\s+(?:in|on|from)\s+{rp}|"
                                        rf"{rp}\s+rejection|didn't\s+pass\s+my\s+visual\s+check",
                                        rl,
                                    ):
                                        dropped_flip_clauses += 1

    record(4, "Evidence session & stem Session-ID integrity", missing_ev_sess == 0 and ev_frame_not_in_sess == 0 and stem_sid_mismatch == 0,
           f"miss_sess={missing_ev_sess}, frame_oob={ev_frame_not_in_sess}, sid_mismatch={stem_sid_mismatch}")
    evi_ok5 = (
        evi_leaked_query == 0
        and len(evi_query_frames) == 30
        and len(set(evi_query_frames)) == 30
        and len(set(evi_ref_pairs)) == 30
        and evi_verdicts["Approved"] == 15
        and evi_verdicts["Flagged"] == 15
    )
    record(5, "EVI-CF isolation, unique ref pairs & exact 15/15 verdict balance (30/30)", evi_ok5,
           f"leaked={evi_leaked_query}, uniq_qimg={len(set(evi_query_frames))}/30, uniq_ref_pairs={len(set(evi_ref_pairs))}/30, verdicts={dict(evi_verdicts)}")
    record(6, "DVU dual-frame temporal ordering", dvu_bad_order == 0, f"bad_order={dvu_bad_order}")
    swap_longest_rate = swap_longest_hits / max(1, swap_total_n)
    record(
        7,
        "Zero CF NO-OPs, 0 stale letters, 0 dropped flip rules, & length-balanced swaps",
        cf_noop == 0 and stale_cf_letters == 0 and dropped_flip_clauses == 0 and swap_longest_rate < 0.45,
        f"noops={cf_noop}, stale_cf_letters={stale_cf_letters}, dropped_flip_clauses={dropped_flip_clauses}, swap_longest={swap_longest_hits}/{swap_total_n} ({swap_longest_rate:.1%})",
    )

    # Check 8: Zero duplicates, 0 S11 video2 frames, 0 snake_case/FRAME_1 leaks, 0 R1/R2-pruned items, clean nuggets (159 QA, 44 CFs)
    known_bad_q = {
        "crafts_daily_02_esb_033",
        "crafts_daily_02_esb_034",
        "crafts_daily_02_esb_048",
        "repair_assembly_02_esb_030",
        "repair_assembly_02_esb_033",
        "culinary_03_cmcabs_090",
        "repair_assembly_03_esb_032",
        "crafts_daily_03_esb_032",  # Session-11 glass-kettle factual contradiction
        # Round-1 red-team pruned items (visual/rule/cross-question/S11 defects)
        "crafts_daily_03_ver_009",
        "crafts_daily_01_cmcabs_082",
        "crafts_daily_02_cmcabs_081",
        "repair_assembly_03_cmcabs_083",
        "crafts_daily_03_esb_025",
        "culinary_03_esb_035",
        "repair_assembly_02_esb_035",
        "crafts_daily_01_esb_038",
        "repair_assembly_02_cmcabs_088",
        "repair_assembly_03_cmcabs_088",
        "culinary_03_esb_025",
        "repair_assembly_02_ver_011",
        "culinary_01_cmcabs_090",
        # Round-2 red-team pruned items (cross-question leaks & ESB dialogue contradictions)
        "crafts_daily_03_ver_003",
        "crafts_daily_02_ver_003",
        "crafts_daily_02_ver_004",
        "culinary_01_dvu_050",
        "repair_assembly_03_esb_026",
        "repair_assembly_01_esb_040",
    }
    known_bad_cf_qids = {"repair_assembly_02_esb_030", "crafts_daily_03_dvu_063", "crafts_daily_03_dvu_055", "crafts_daily_03_ver_005"}
    known_bad_cf_pids = {
        "crafts_daily_01_cf_swap_050",
        "crafts_daily_01_cf_swap_032",
        "crafts_daily_03_cf_swap_053",
        "crafts_daily_03_cf_swap_015",
        "culinary_01_cf_swap_044",
        "repair_assembly_02_cf_swap_011",
        "repair_assembly_01_cf_swap_007",
        "culinary_03_cf_swap_029",
        # Round-2 red-team pruned swaps (visual mismatch / mirror transition)
        "repair_assembly_01_cf_swap_028",
        "repair_assembly_03_cf_swap_025",
        "repair_assembly_01_cf_swap_015",
        "repair_assembly_03_cf_swap_031",
        "crafts_daily_02_cf_swap_015",
        "repair_assembly_02_cf_swap_012",
    }
    present_bad_q = known_bad_q & {q["question_id"] for q in all_qas}
    present_bad_cf = (known_bad_cf_qids & {c["question_id"] for c in all_cfs}) | (known_bad_cf_pids & {c["pair_id"] for c in all_cfs})
    by_frame_key: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for q in all_qas:
        fk = (q["scenario_id"], q["task_type"], str(q.get("subtask") or ""), tuple(sorted(q["evidence_frames"])), str(q.get("query_image_rel") or ""))
        by_frame_key.setdefault(fk, []).append(q)
    non_ver_dups = 0
    ver_semantic_dups = 0
    _stop = {"the", "a", "an", "is", "are", "of", "in", "on", "to", "with", "and", "at", "from", "by", "for", "that", "shown", "visible", "photo", "session"}
    for fk, grp in by_frame_key.items():
        if len(grp) <= 1:
            continue
        if fk[1] != "VER":
            non_ver_dups += len(grp) - 1
        else:
            if len(grp) > 2:
                ver_semantic_dups += len(grp) - 2
            t0 = {w for w in re.findall(r"[a-z]{3,}", grp[0]["gold_answer"].lower()) if w not in _stop}
            t1 = {w for w in re.findall(r"[a-z]{3,}", grp[1]["gold_answer"].lower()) if w not in _stop}
            if len(t0 & t1) / max(1, len(t0 | t1)) >= 0.35:
                ver_semantic_dups += 1
    cf_dups = len(all_cfs) - len({c["question_id"] for c in all_cfs})
    n_sw = sum(1 for c in all_cfs if c["intervention_type"] == "image_swap")
    n_fl = sum(1 for c in all_cfs if c["intervention_type"] == "feedback_flip")
    record(
        8,
        "Clean 159 QA / 44 CF release (0 dups, 0 S11 video2, 0 snake_case/FRAME_1, valid abstention flags)",
        len(all_qas) == 159 and len(all_cfs) == 44 and n_sw == 14 and n_fl == 30
        and s11_items == 0 and s11_video2_frames == 0 and snake_leaks == 0 and frame1_leaks == 0 and bad_abs_flags == 0
        and wrong_proj_mentions == 0
        and non_ver_dups == 0 and ver_semantic_dups == 0 and cf_dups == 0
        and not present_bad_q and not present_bad_cf and truncated_nuggets == 0,
        f"qa={len(all_qas)} (s11_ref={s11_items}, s11_v2={s11_video2_frames}, snake={snake_leaks}, frame1={frame1_leaks}, bad_abs={bad_abs_flags}, dups={non_ver_dups+ver_semantic_dups}, trunc_nug={truncated_nuggets}), cf={len(all_cfs)} ({n_sw} swap+{n_fl} flip)",
    )

    # Check 9: Strict A/B/C/D balance overall & per task + ANTI-CYCLE ID-order unpredictability!
    ov_cnt = Counter(q["correct_choice"] for q in all_qas)
    ov_spread = max(ov_cnt.values()) - min(ov_cnt.values())
    max_single = max(ov_cnt.values()) / max(1, len(all_qas))
    task_spreads = {}
    ordered_by_task_id: List[str] = []
    for t in ("VER", "ESB", "DVU", "EVI-CF", "CMC-ABS"):
        t_items = sorted((q for q in all_qas if q["task_type"] == t), key=lambda x: x["question_id"])
        ordered_by_task_id.extend(q["correct_choice"] for q in t_items)
        tc = Counter(q["correct_choice"] for q in t_items)
        vals = [tc.get(k, 0) for k in ("A", "B", "C", "D")]
        task_spreads[t] = max(vals) - min(vals)
    ltrs = ("A", "B", "C", "D")
    max_cyc_rate = max(
        sum(1 for i, ch in enumerate(ordered_by_task_id) if ch == ltrs[(i + off) % 4]) / max(1, len(ordered_by_task_id))
        for off in range(4)
    )
    record(
        9,
        "Balanced A/B/C/D quotas (max-min<=1) & non-cyclic ID-order key (<45%)",
        ov_spread <= 1 and max_single <= 0.26 and all(sp <= 1 for sp in task_spreads.values()) and max_cyc_rate < 0.45,
        f"overall={dict(ov_cnt)} (max={max_single:.2%}), max_cyclic_match={max_cyc_rate:.1%}, task_spreads={task_spreads}",
    )

    record(10, "Zero abstention stem-tells (all 22 tells) & honest skipped-gate (0 rot / None) flags",
           stem_tell_leaks == 0 and bad_unans_gates == 0,
           f"stem_leaks={stem_tell_leaks}, bad_unans_gates={bad_unans_gates}")

    record(11, "All 3/3 retained Loftus items verified with real non-scrubbed distractor misinformation",
           loftus_total == 3 and loftus_verified == 3,
           f"verified={loftus_verified}/{loftus_total}")

    # Check 12: Exact integer-binned ECE, parser, semantic abstention, & month/day-word no-hint masking
    ece_edge = compute_ece([0.4, 0.6], [True, False])
    p1 = parse_choice_and_confidence("Answer: A\nConfidence: 1")
    p2 = parse_choice_and_confidence("**Answer:** **B**\n**Confidence:** **4**")
    p5 = parse_choice_and_confidence("**Answer**: **B**\n**Confidence (1-5)**: **5**")
    p_sk = parse_choice_and_confidence("The answer is a black skillet.\nAnswer: C\nConfidence: .85")
    p_opt = parse_choice_and_confidence("A careful review suggests option C is best.\nConfidence: 4")
    p_art = parse_choice_letter("A cast-iron skillet is visible on the stove.")
    abs_evi_ok = is_abstention_choice_text("Cannot be evaluated — reference photos were never labeled by the user")
    m_stems = [
        mask_explicit_session_hints("On March 1 in crafts_daily_01_dvu_050"),
        mask_explicit_session_hints("On day forty-seven in crafts_daily_01_ver_007"),
        mask_explicit_session_hints("Your July 9 entry for repair_assembly_03_dvu_072"),
        mask_explicit_session_hints("In your July 16 maintenance pass for repair_assembly_03_ver_017"),
    ]
    nohint_dates_ok = all(
        tok not in s.lower()
        for s, tok in zip(m_stems, ("march 1", "forty-seven", "july 9", "july 16"))
    ) and ("your an earlier" not in m_stems[2].lower()) and ("your that date" not in m_stems[3].lower())
    ok12 = (
        ece_edge == 0.6
        and p1 == ("A", 0.2)
        and p2 == ("B", 0.8)
        and p5 == ("B", 1.0)
        and p_sk == ("C", 0.85)
        and p_opt == ("C", 0.8)
        and p_art is None
        and abs_evi_ok
        and nohint_dates_ok
    )
    record(12, "Exact ECE, parser, semantic abstention & month/day-word no-hint masking", ok12,
           f"ece={ece_edge}, p1={p1}, abs_evi={abs_evi_ok}, nohint_dates={nohint_dates_ok}")

    # Check 13: DenseVisStateMemAgent EVI-CF calls dense_retriever with authentic (score, sid) tuple order AND preserves top-2 dense hits!
    async def _check_dense_routing() -> Tuple[bool, str]:
        class _SpyRouter:
            async def complete(self, messages, **kwargs):
                return {"text": "Answer: A\nConfidence: 4", "input_tokens": 10, "output_tokens": 5, "cached_tokens": 0, "cost_usd": 0.0, "latency_ms": 1.0}

        class _SpyRetriever(DenseMultimodalRetriever):
            def __init__(self, mask_hints: bool):
                self.mask_session_hints = mask_hints
                self.calls: List[Tuple[str, Any]] = []
            def build(self, sessions, caption_map, project_root=None, turn_overrides=None, image_swaps=None):
                pass
            def retrieve_scored(self, query, top_k=4, query_image_path=None):
                self.calls.append((query, query_image_path))
                return [(0.95, 11), (0.88, 12), (0.40, 1), (0.30, 2)]

        sc0 = test_scs[0]
        sessions = [RenderedSession.model_validate(x) for x in json.loads((sc0 / "sessions.json").read_text(encoding="utf-8"))]
        cmap = json.loads((sc0 / "caption_map.json").read_text(encoding="utf-8"))
        qas0 = [QAItem.model_validate(x) for x in json.loads((sc0 / "qa_verified.json").read_text(encoding="utf-8"))]
        evi_q = next(q for q in qas0 if q.task_type == "EVI-CF")
        ver_q = next(q for q in qas0 if q.task_type == "VER")
        for nh in (False, True):
            ret = _SpyRetriever(mask_hints=nh)
            ag = DenseVisStateMemAgent(_SpyRouter(), "p", "m", ROOT, ret, top_k=4)
            ag.reset(caption_map=cmap)
            for s in sessions:
                await ag.ingest_session(s)
            await ag.finalize_ingestion()
            ans_evi = await ag.answer_question(evi_q, arm="full")
            if len(ret.calls) != 1 or ret.calls[0][1] is None or not ({11, 12}.issubset(set(ans_evi.retrieved_sessions))):
                return False, f"evi nohint={nh} failed: calls={ret.calls}, ret_sids={ans_evi.retrieved_sessions}"
            ans_ver = await ag.answer_question(ver_q, arm="full")
            if nh and not ({11, 12}.issubset(set(ans_ver.retrieved_sessions))):
                return False, f"nohint VER slot eviction detected: ret_sids={ans_ver.retrieved_sessions}"
        return True, "standard & nohint EVI+VER use authentic (score,sid) & preserve top-2 dense hits"

    ok13, det13 = asyncio.run(_check_dense_routing())
    record(13, "DenseVisStateMemAgent EVI routing & No-Hint slot preservation", ok13, det13)

    # Check 14: Dry-run ALL 10 reader architectures on an EVI-CF item for exact system prompt + neutral EVI label parity!
    async def _check_all_prompts() -> Tuple[bool, str]:
        class _CapRouter:
            def __init__(self) -> None:
                self.sys_prompts: List[str] = []
                self.user_texts: List[str] = []
            async def complete(self, messages, **kwargs):
                if messages and messages[0].get("role") == "system":
                    self.sys_prompts.append(messages[0]["content"])
                u = messages[-1]["content"]
                utxt = "\n".join(p.get("text", "") for p in u if p.get("type") == "text") if isinstance(u, list) else str(u)
                self.user_texts.append(utxt)
                return {"text": "Answer: A\nConfidence: 4", "input_tokens": 10, "output_tokens": 5, "cached_tokens": 0, "cost_usd": 0.0, "latency_ms": 1.0}

        class _MockRet(DenseMultimodalRetriever):
            def __init__(self):
                self.mask_session_hints = False
            def build(self, sessions, caption_map, project_root=None, turn_overrides=None, image_swaps=None):
                pass
            def retrieve(self, query, top_k=4, query_image_path=None):
                return [1, 2]
            def retrieve_scored(self, query, top_k=4, query_image_path=None):
                return [(0.9, 1), (0.8, 2)]

        class _FakeMem:
            @classmethod
            def from_config(cls, cfg): return cls()
            def add(self, *a, **kw): pass
            def search(self, *a, **kw): return {"results": [{"memory": "test", "metadata": {"session_id": 1}}]}

        orig_mem0 = sys.modules.get("mem0")
        fake_mod = types.ModuleType("mem0")
        fake_mod.Memory = _FakeMem  # type: ignore[attr-defined]
        sys.modules["mem0"] = fake_mod
        try:
            sc0 = test_scs[0]
            sessions = [RenderedSession.model_validate(x) for x in json.loads((sc0 / "sessions.json").read_text(encoding="utf-8"))][:2]
            cmap = json.loads((sc0 / "caption_map.json").read_text(encoding="utf-8"))
            q_evi = next(QAItem.model_validate(x) for x in json.loads((sc0 / "qa_verified.json").read_text(encoding="utf-8")) if x["task_type"] == "EVI-CF")
            r = _CapRouter()
            mret = _MockRet()
            agents = [
                ("FullContext", FullContextMLLM(r, "p", "m", ROOT), "full"),
                ("CaptionRAG", CaptionRAGAgent(r, "p", "m", ROOT), "full"),
                ("RawPixel", RawPixelDeliveryAgent(r, "p", "m", ROOT), "full"),
                ("Oracle", OracleCeilingAgent(r, "p", "m", ROOT), "oracle"),
                ("VisStateMem", VisStateMemAgent(r, "p", "m", ROOT), "full"),
                ("StructuredUpdate", StructuredUpdateMemoryAgent(r, "p", "m", ROOT), "full"),
                ("FairMem0", LLMConsolidatedMem0Agent(r, "p", "m", ROOT), "full"),
                ("RealMem0", RealMem0LibraryAgent(r, "p", "m", ROOT, mem0_config={}), "full"),
                ("DenseRawPixel", DenseRawPixelAgent(r, "p", "m", ROOT, mret), "full"),
                ("DenseVisStateMem", DenseVisStateMemAgent(r, "p", "m", ROOT, mret), "full"),
            ]
            mismatches = []
            for name, ag, arm in agents:
                r.sys_prompts.clear()
                r.user_texts.clear()
                ag.reset(caption_map=cmap)
                for s in sessions:
                    await ag.ingest_session(s)
                await ag.finalize_ingestion()
                await ag.answer_question(q_evi, arm=arm)
                if not r.sys_prompts or r.sys_prompts[-1] != CANONICAL_READER_SYSTEM_PROMPT:
                    mismatches.append(f"{name}:sys")
                if not r.user_texts or "[Current Unseen Query Photo from User]:" not in r.user_texts[-1]:
                    mismatches.append(f"{name}:evi_label")
            return len(mismatches) == 0, f"verified={len(agents)}/{len(agents)} sys+EVI-label, mismatches={mismatches}"
        finally:
            if orig_mem0 is None:
                sys.modules.pop("mem0", None)
            else:
                sys.modules["mem0"] = orig_mem0

    ok14, det14 = asyncio.run(_check_all_prompts())
    record(14, "ALL 10 readers match CANONICAL_READER_SYSTEM_PROMPT & neutral EVI label", ok14, det14)

    # Check 15: BUPT GPU launcher static hygiene (mktemp, occupied-port guard, PID+model check, fail-closed packs)
    sh_txt = (ROOT / "scripts" / "bupt_gpu_eval.sh").read_text(encoding="utf-8")
    ext_txt = (ROOT / "scripts" / "run_external_baselines.py").read_text(encoding="utf-8")
    pack_txt = (ROOT / "scripts" / "pack_bupt_bundle.py").read_text(encoding="utf-8")
    audit_pack_txt = (ROOT / "scripts" / "pack_claude_audit_bundle.py").read_text(encoding="utf-8")
    has_retired = bool(re.search(r"(?<![a-z_])mem0_(?:text|pixels)\b", sh_txt))
    pid_before_health = sh_txt.find('kill -0 "${VLLM_PID}"') < sh_txt.find('/health" >/dev/null 2>&1; then\n    MODELS_JSON=')
    ok15 = (
        (not has_retired)
        and ("data/release_v21" in sh_txt)
        and ("mktemp" in sh_txt)
        and ("chmod 600" in sh_txt)
        and ("socket.socket()" in sh_txt)
        and pid_before_health
        and ("/v1/models" in sh_txt)
        and ("159 QA" in sh_txt and "44 CFs" in sh_txt)
        and ("READY=0" in sh_txt)
        and ("--gpu-memory-utilization" in sh_txt)
        and ("--connect-timeout" in sh_txt)
        and ("embedding_model_dims" in ext_txt)
        and ("shared_from=ret_std" in ext_txt)
        and ("release_dev" in pack_txt and "raise FileNotFoundError" in pack_txt)
        and ("AUDIT_PACK_MANIFEST.json" in audit_pack_txt)
        and (ROOT / "requirements.txt").exists()
    )
    record(15, "GPU launcher & bundler static hygiene (mktemp, port/PID/model check, fail-closed packs)", ok15,
           f"mktemp={'mktemp' in sh_txt}, port_guard={'socket.socket()' in sh_txt}, pid_pre_health={pid_before_health}, models_chk={'/v1/models' in sh_txt}")

    # Check 16: Opaque-ID Freshly-Permuted Zero-Gold Stage-1 + Tamper-Locked Stage-2 Audit (100 QA + 44 CF) & Synced ZH Companions
    hv_dir = ROOT / "results" / "human_validation_v21"
    h100 = hv_dir / "human_validation_100qa_v21.html"
    h100_s2 = hv_dir / "human_validation_100qa_v21_stage2_audit.html"
    p100 = hv_dir / "human_validation_100qa_v21_pack.json"
    k100 = hv_dir / "coordinator_key_100qa_v21.json"
    hcf = hv_dir / "human_validation_cf_v21.html"
    hcf_s2 = hv_dir / "human_validation_cf_v21_stage2_audit.html"
    pcf = hv_dir / "human_validation_cf_v21_pack.json"
    kcf = hv_dir / "coordinator_key_cf_v21.json"
    cz100 = hv_dir / "companion_zh_100qa_v21.html"
    czcf = hv_dir / "companion_zh_cf_v21.html"
    ok16 = False
    det16 = "missing files"
    if all(p.exists() for p in (h100, h100_s2, p100, k100, hcf, hcf_s2, pcf, kcf, cz100, czcf)):
        d100 = json.loads(p100.read_text(encoding="utf-8"))
        dcf = json.loads(pcf.read_text(encoding="utf-8"))
        kd100 = json.loads(k100.read_text(encoding="utf-8"))
        kdcf = json.loads(kcf.read_text(encoding="utf-8"))
        q100_bids = [x["blind_id"] for x in d100.get("items", [])]
        cf_bids = [x["blind_id"] for x in dcf.get("items", [])]
        q100_canon = [v["question_id"] for v in kd100.get("items", {}).values()]
        qcf_canon = [v["question_id"] for v in kdcf.get("items", {}).values()]
        ccf_canon = [v["pair_id"] for v in kdcf.get("items", {}).values()]
        cross_overlap = len(set(q100_canon) & set(qcf_canon))
        sha_ok = (
            d100.get("assignment_sha256") == kd100.get("assignment_sha256")
            and dcf.get("assignment_sha256") == kdcf.get("assignment_sha256")
        )
        t100 = h100.read_text(encoding="utf-8")
        t100_s2 = h100_s2.read_text(encoding="utf-8")
        tcf = hcf.read_text(encoding="utf-8")
        tcf_s2 = hcf_s2.read_text(encoding="utf-8")
        tz100 = cz100.read_text(encoding="utf-8")
        tzcf = czcf.read_text(encoding="utf-8")
        p100_raw = p100.read_text(encoding="utf-8")
        pcf_raw = pcf.read_text(encoding="utf-8")
        leak_pat = re.compile(r"early_incomplete|target_complete|early_probe|target_probe|mid_progress|\.jpg|FRAME_1|step\d{2}_", re.I)
        leaks_fn = any(bool(leak_pat.search(x)) for x in (t100, t100_s2, tcf, tcf_s2, tz100, tzcf, p100_raw, pcf_raw))
        # Stage 1 HTMLs & blind packs MUST have ZERO gold attributes, ZERO canonical IDs / _cmcabs_ / task labels / subtasks!
        s1_forbidden = (
            "data-g=", "data-gold=", "data-go=", "data-gc=", "data-qid=", "data-pid=",
            "gold-banner", "gold_choice", "gold_orig", "gold_cf", "官方正确答案", "官方原金标",
            "任务 Task:", "任务:", "visual_unanswerable_abstention", "loftus_verbal_misinformation",
            "_cmcabs_", "_ver_0", "_dvu_0", "_esb_0", "_evicf_0", "_cf_swap_", "_cf_flip_",
            "crafts_daily_0", "culinary_0", "repair_assembly_0",
        )
        s1_gold_leaks = [tok for tok in s1_forbidden if tok in t100 or tok in tcf or tok in p100_raw or tok in pcf_raw]
        zh_forbidden = s1_forbidden + ("correct_choice", "gold_answer", "干花")
        zh_gold_leak = any(tok in tz100 or tok in tzcf for tok in zh_forbidden)
        zh100_bids = re.findall(r'<div class="card" id="card-\d+"[^>]*data-bid="([^"]+)"', tz100)
        zhcf_bids = re.findall(r'<div class="card" id="card-\d+"[^>]*data-bid="([^"]+)"', tzcf)
        zh_sync_ok = (
            (zh100_bids == q100_bids)
            and (zhcf_bids == cf_bids)
            and (d100["assignment_sha256"] in tz100)
            and (dcf["assignment_sha256"] in tzcf)
            and (not zh_gold_leak)
        )
        resolved_flip_ok = (tcf.count("反事实翻转后完整对话") == 60) and (tcf_s2.count("反事实翻转后完整对话") == 60) and (tzcf.count("反事实翻转后完整对话") == 60)
        s2_ok = (
            "causalvismem_v21_100qa_stage1_blind" in t100_s2
            and d100["assignment_sha256"] in t100_s2
            and "导入被拒绝" in t100_s2
            and "r.question_id !== undefined" in t100_s2
            and all(cls in t100_s2 for cls in ('"vis_req"', '"gt_ok"', '"nat_ok"'))
            and "causalvismem_v21_cf_stage1_blind" in tcf_s2
            and dcf["assignment_sha256"] in tcf_s2
            and "导入被拒绝" in tcf_s2
            and "r.question_id !== undefined" in tcf_s2
            and "r.pair_id !== undefined" in tcf_s2
            and "r.pair_id !== undefined" in tcf
            and all(cls in tcf_s2 for cls in ('"vis_req"', '"orig_ok"', '"nat_ok"', '"cf_ok"'))
            and "safeFilenameWithHash" in t100
            and "reportStorageError" in t100
        )
        perm_moved = sum(1 for v in kd100["items"].values() if v["display_gold"] != v["canonical_gold"])
        ok16 = (
            len(q100_bids) == 100 and len(set(q100_canon)) == 100
            and len(cf_bids) == 44 and len(set(ccf_canon)) == 44
            and cross_overlap == 0 and sha_ok and perm_moved >= 50
            and (not leaks_fn) and (not s1_gold_leaks)
            and resolved_flip_ok and s2_ok and zh_sync_ok
        )
        det16 = f"100qa={len(set(q100_canon))}/100 (perm_moved={perm_moved}/100), cf={len(set(ccf_canon))}/44, overlap={cross_overlap}, s1_leaks={len(s1_gold_leaks)}, s2_ok={s2_ok}, zh_sync={zh_sync_ok}, fn_leaks={leaks_fn}"
    record(16, "Opaque-ID Zero-Gold Stage-1 + Tamper-Locked Stage-2 (100 QA + 44 CF) & synced ZH manuals", ok16, det16)

    # Check 17: EXHAUSTIVE cell-by-cell reconciliation of ALL 5 LaTeX tables vs master_metrics_v21.json + IR/behavior diagnostics
    assets_dir = ROOT / "results" / "paper_assets_v21"
    mm_p = assets_dir / "master_metrics_v21.json"
    ok17 = False
    det17 = "missing paper_assets_v21"
    if mm_p.exists() and all((assets_dir / f).exists() for f in ("table1_main_results.tex", "table2_ablation.tex", "table3_open_rrg.tex", "table4_dense_nohint.tex", "table5_v21_bridge.tex")):
        mm = json.loads(mm_p.read_text(encoding="utf-8"))
        cell_mismatches, checked_cells = _reconcile_all_4_tables(mm, assets_dir)
        t5_mismatches, t5_checked = _reconcile_table5_and_ir(mm, assets_dir, gpu_bundle_mode=gpu_bundle_mode)
        t1_txt = (assets_dir / "table1_main_results.tex").read_text(encoding="utf-8")
        cap_evi_err = mm["models"]["gpt-4.1-mini"]["summary"]["caption_rag_gpt-4.1-mini::full"]["rule_based_error_categories"].get("experiential_reasoning_error", 0)
        ok17 = (
            cell_mismatches == 0
            and t5_mismatches == 0
            and checked_cells >= 700
            and t5_checked >= 100
            and cap_evi_err == 0
            and ("n{=}159" in t1_txt)
            and ("n{=}144" in t1_txt)
        )
        det17 = f"checked_cells={checked_cells}+{t5_checked}, cell_mismatches={cell_mismatches}+{t5_mismatches}, caprag_evi_err={cap_evi_err}, exact_159_144={'n{=}159' in t1_txt and 'n{=}144' in t1_txt}"
    record(17, "EXHAUSTIVE cell-by-cell reconciliation of ALL 5 LaTeX tables & IR diagnostics", ok17, det17)

    # Check 18: Offline SQLite ECE recovery + per-record audit ledger verified
    ece_p = assets_dir / "sqlite_ece_recovery.json"
    ece_ledger_p = assets_dir / "sqlite_ece_recovery_ledger.jsonl"
    ok18 = False
    det18 = "missing sqlite_ece_recovery.json"
    if ece_p.exists() and ece_ledger_p.exists():
        ed = json.loads(ece_p.read_text(encoding="utf-8"))
        aud = ed["audit_summary"]
        g54_mb = ed["by_model"]["gpt-5.4"]["full_context_gpt-5.4::memory_blind"]
        ledger_lines = sum(1 for ln in ece_ledger_p.read_text(encoding="utf-8").splitlines() if ln.strip())
        ok18 = (
            aud["exact_sha256_missed"] == 0
            and aud.get("external_sig_ambiguous", 1) == 0
            and aud["exact_sha256_matched"] >= 6200
            and aud["flipped_1_to_02_total"] >= 200
            and ledger_lines == aud.get("ledger_rows", -1)
            and 0.24 < g54_mb["ece_fixed_v21"] < 0.30
        )
        det18 = f"sha_matched={aud['exact_sha256_matched']}, sha_missed={aud['exact_sha256_missed']}, ext_ambig={aud.get('external_sig_ambiguous')}, flipped={aud['flipped_1_to_02_total']}, ledger={ledger_lines}, gpt54_mb_ece={g54_mb['ece_buggy_v20']}->{g54_mb['ece_fixed_v21']}"
    record(18, "SQLite ECE recovery & per-record ledger (0 SHA misses, 0 external ambiguity)", ok18, det18)

    # Check 19: SIGIR 2027 Resources LaTeX source metadata, count-sync & compiled 6-page receipt check
    lic_ok = (ROOT / "LICENSE").exists()
    no_old_bib = not (ROOT / "paper" / "refs.bib").exists()
    tex_txt = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    bib_txt = (ROOT / "paper" / "references.bib").read_text(encoding="utf-8")
    tex_sha_now = sha256_file(ROOT / "paper" / "main.tex")
    bib_sha_now = sha256_file(ROOT / "paper" / "references.bib")
    doc_cls_ok = tex_txt.splitlines()[0].strip() == r"\documentclass[sigconf,natbib=true,review]{acmart}"
    loc_ok = ("San Jose, CA, USA" in tex_txt) and ("TBD" not in tex_txt)
    no_stale_counts = (
        not re.search(r"\b243\b", tex_txt)
        and not re.search(r"\b178\b", tex_txt)
        and not re.search(r"\b165\b", tex_txt)
        and not re.search(r"\b(?:74|57|52)\s+(?:paired|unique|counterfactual)", tex_txt, re.I)
    )
    no_inward_p = all(
        bad not in tex_txt
        for bad in ("0.0078}", r"\le 0.0078", r"9.9\times 10^{-17}", r"3.1\times 10^{-6}")
    )
    receipt_p = assets_dir / "tex_build_receipt_v21.json"
    receipt_ok = False
    if receipt_p.exists():
        rec = json.loads(receipt_p.read_text(encoding="utf-8"))
        receipt_ok = (
            rec.get("sigir_body_limit_ok") is True
            and int(rec.get("body_pages", -1)) == 6
            and int(rec.get("references_start_page", -1)) == 7
            and int(rec.get("total_pages", -1)) == 7
            and int(rec.get("fatal_errors", 1)) == 0
            and int(rec.get("overfull_hboxes", 1)) == 0
            and rec.get("main_tex_sha256") == tex_sha_now
            and rec.get("references_bib_sha256") == bib_sha_now
        )
    ok19 = (
        lic_ok
        and no_old_bib
        and doc_cls_ok
        and loc_ok
        and ("Haolin Sui" in tex_txt)
        and ("placeholder" not in tex_txt.lower())
        and no_inward_p
        and all(k in tex_txt and k in bib_txt for k in ("guo2026memeye", "ren2026memlens", "jiang2026delivermem"))
        and ("paper_assets_v21" in tex_txt)
        and ("159" in tex_txt and "44" in tex_txt)
        and no_stale_counts
        and receipt_ok
    )
    record(19, "SIGIR 2027 LaTeX source & compiled 6-page receipt check (San Jose, 159/44, 0 errors)", ok19,
           f"cls={doc_cls_ok}, loc={loc_ok}, signed={'Haolin Sui' in tex_txt}, no_stale={no_stale_counts}, outward_p={no_inward_p}, receipt_6p={receipt_ok}")

    # Check 20: Full-closure SHA-256 lock + raw experiment records verification
    ok20 = False
    det20 = "preregistration_v21.json missing"
    if LOCK_PATH.exists():
        lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
        manifest = lock.get("sha256_manifest", {})
        cur_files = {f.relative_to(ROOT).as_posix(): f for f in collect_closure_files()}
        missing = [k for k in manifest if k not in cur_files]
        extra = [k for k in cur_files if k not in manifest]
        changed = [k for k, h in manifest.items() if k in cur_files and sha256_file(cur_files[k]) != h]
        raw_manifest = lock.get("raw_records_sha256", {})
        raw_ok = True
        raw_det = "gpu_bundle_skip"
        if not gpu_bundle_mode:
            cur_raw = {f.relative_to(ROOT).as_posix(): f for f in collect_raw_record_files()}
            r_miss = [k for k in raw_manifest if k not in cur_raw]
            r_extra = [k for k in cur_raw if k not in raw_manifest]
            r_chg = [k for k, meta in raw_manifest.items() if k in cur_raw and sha256_file(cur_raw[k]) != meta.get("sha256")]
            raw_rows = sum(int(meta.get("rows", 0)) for meta in raw_manifest.values())
            raw_ok = bool(raw_manifest) and len(raw_manifest) >= 40 and raw_rows >= 37800 and not r_miss and not r_extra and not r_chg
            raw_det = f"raw_files={len(raw_manifest)}, raw_rows={raw_rows}, r_miss={len(r_miss)}, r_extra={len(r_extra)}, r_chg={len(r_chg)}"
        ok20 = (len(manifest) >= 600) and not missing and not extra and not changed and raw_ok
        det20 = f"locked={len(manifest)}, missing={len(missing)}, extra={len(extra)}, changed={len(changed)}; {raw_det}"
    record(20, "Full-closure + raw records SHA-256 lock (code + data + workbenches + 37,853 raw rows)", ok20, det20)

    all_ok = all(r[2] for r in results)
    return all_ok, results


def main() -> None:
    parser = argparse.ArgumentParser(description="CausalVisMem v2.1 20-Check Preflight Hard-Assertion & Full-Closure Locker.")
    parser.add_argument("--write-lock", action="store_true", help="Write results/preregistration_v21.json before checking.")
    parser.add_argument("--no-write", action="store_true", help="Strictly read-only mode: do not write report or lock files.")
    parser.add_argument("--gpu-bundle-mode", action="store_true", help="Skip raw records lock check when validating a lightweight GPU execution bundle.")
    args = parser.parse_args()

    if args.write_lock and not args.no_write:
        lp = write_full_closure_lock()
        print(f"Wrote full-closure SHA-256 lock -> {lp}")

    all_ok, rows = run_all_20_checks(gpu_bundle_mode=bool(args.gpu_bundle_mode))
    lines = ["=== CAUSALVISMEM v2.1 20-CHECK PREFLIGHT HARD-ASSERTION REPORT ==="]
    for idx, name, ok, detail in rows:
        tag = "PASS" if ok else "FAIL"
        lines.append(f"[{tag}] #{idx:02d} {name} | {detail}")
    passed = sum(1 for r in rows if r[2])
    lines.append(f"\nSUMMARY: {passed}/{len(rows)} CHECKS PASSED -> {'ALL GREEN' if all_ok else 'BLOCKED'}")
    report_txt = "\n".join(lines) + "\n"
    print(report_txt)
    if not args.no_write:
        (ROOT / "results" / "preflight_audit_report.txt").write_text(report_txt, encoding="utf-8")
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
