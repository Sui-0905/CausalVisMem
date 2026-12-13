"""End-to-end offline mock integration tests for CausalVisMem v2.0 (ZERO API cost).

Verifies:
  1. Multi-key round-robin rotation & 429 failover in LLMRouter
  2. Complete CausalVisMem VSF pipeline (Stage 0.5 clarity + official captioner + 5 tasks VER/ESB/DVU/EVI-CF/CMC-ABS
     + oversampling + 4 gates incl. Memory-Blind Gate 4 + dual counterfactuals [image_swap + EVI-CF feedback_flip])
  3. Complete 6-architecture 5-arm evaluation (FullContext, CaptionRAG, RawPixelDelivery, Mem0Style, VisStateMem, Oracle)
  4. Paired CVC + EVI-CF MPFR + Metamemory ECE + RRG + 7-stage Failure Attribution + Bootstrap CI + McNemar + kappa
  5. Vector PDF/PNG figure & LaTeX table generation + HTML Human Validation Workbench
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pytest
import yaml

from src.eval_harness import (
    attribute_failure_stage,
    bootstrap_ci,
    cohens_kappa,
    evaluate_system_on_scenario,
    mcnemar_pvalue,
    summarize_eval_records,
)
from src.llm_router import KeySlot, LLMRouter, ProviderKeyPool
from src.memory_agents import (
    CaptionRAGAgent,
    FullContextMLLM,
    OracleCeilingAgent,
    RawPixelDeliveryAgent,
    StructuredUpdateMemoryAgent,
    VisStateMemAgent,
)
import src.pipeline_vsf as pipeline_vsf
from src.pipeline_vsf import run_scenario_pipeline
from src.reporting import generate_all_reports
from src.schemas import CounterfactualPair, QAItem, RenderedSession

ROOT = Path(__file__).resolve().parent.parent


class DeterministicMockRouter(LLMRouter):
    """Zero-cost mock router returning schema-valid v2.0 JSON & realistic arm-sensitive answers + confidence."""

    def __init__(self, tmp_path: Path):
        super().__init__(
            providers_cfg_path=ROOT / "configs" / "providers.example.yaml",
            cache_db_path=tmp_path / "mock_cache.sqlite",
            ledger_path=tmp_path / "mock_ledger.jsonl",
            max_budget_usd=5.0,
            dry_run=True,
        )
        self.call_tags: List[str] = []

    async def complete(
        self,
        messages: List[Dict[str, Any]],
        *,
        role: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1500,
        tag: str = "generic",
        use_cache: bool = True,
        retries: int = 3,
    ) -> Dict[str, Any]:
        self.call_tags.append(tag)
        n_images = 0
        for m in messages:
            c = m.get("content")
            if isinstance(c, list):
                n_images += sum(1 for part in c if isinstance(part, dict) and part.get("type") == "image_url")

        text = ""
        if tag.startswith("s1_"):
            text = json.dumps(
                {
                    "visual_clarity_ok": True,
                    "clarity_reason": "Clear overhead workspace shot.",
                    "public_context": "Working on the project step on the counter",
                    "minimal_caption": "A hands-on cooking step shown on a countertop.",
                    "absent_or_occluded_aspect": "The brand serial number printed underneath the pan",
                    "hidden_visual_facts": [
                        {
                            "category": "color",
                            "attribute": "vessel_color",
                            "value": "cobalt ceramic",
                            "forbidden_terms": ["cobalt", "cerulean"],
                        },
                        {
                            "category": "physical_state",
                            "attribute": "surface_readiness",
                            "value": "lightly browned edge",
                            "forbidden_terms": ["browned", "amber"],
                        },
                    ],
                }
            )
        elif tag.startswith("s1b_cap_"):
            text = "A standard progress photo showing the workspace during an active cooking step."
        elif tag.startswith("s3_") and "_rep" not in tag:
            prompt_str = str(messages[-1].get("content", ""))
            slots = [f"FRAME_{k}" for k in range(1, 5) if f"FRAME_{k}:" in prompt_str]
            turns = [
                {"turn_id": 1, "speaker": "User", "text": "Logging today's checkpoint in the project tracker.", "share_image": False, "frame_slot": None},
                {"turn_id": 2, "speaker": "Assistant", "text": "Ready — upload your photo whenever you hit the checkpoint.", "share_image": False, "frame_slot": None},
            ]
            tid = 3
            for sl in slots:
                turns.append(
                    {
                        "turn_id": tid,
                        "speaker": "User",
                        "text": "Uploading my checkpoint photo from today — save this as my personal sweet spot reference.",
                        "share_image": True,
                        "frame_slot": sl,
                    }
                )
                tid += 1
                turns.append(
                    {
                        "turn_id": tid,
                        "speaker": "Assistant",
                        "text": "Logged your attached photo and noted your checkpoint.",
                        "share_image": False,
                        "frame_slot": None,
                    }
                )
                tid += 1
            text = json.dumps({"turns": turns, "summary": "Logged checkpoint and uploaded workspace progress photo."})
        elif tag.startswith("s4_qa_"):
            is_evi = "_EVI-CF_" in tag
            text = json.dumps(
                {
                    "questions": [
                        {
                            "visual_category": "physical_state" if is_evi else "color",
                            "difficulty": "hard" if is_evi else "medium",
                            "question": (
                                "Comparing this unseen query photo against your saved personal preference photos, does it match your personal sweet spot?"
                                if is_evi
                                else "Based on the photo uploaded during that session, which visual state was actually shown?"
                            ),
                            "choices": {
                                "A": "Matches personal ideal sweet spot — stop here" if is_evi else "Cobalt ceramic vessel with lightly browned edge",
                                "B": "Too early for personal standard — continue further" if is_evi else "Matte scarlet steel tray with pale raw surface",
                                "C": "Went past personal sweet spot — overshot" if is_evi else "Clear glass plate with charred dark crust",
                                "D": "Cannot be determined from the visual memory photos",
                            },
                            "correct_choice": "A",
                            "gold_answer": "Matches personal ideal sweet spot" if is_evi else "Cobalt ceramic vessel with lightly browned edge",
                            "atomic_nuggets": ["personal ideal sweet spot"] if is_evi else ["cobalt ceramic", "lightly browned edge"],
                            "counterfactual_flipped_choice": "B" if is_evi else None,
                            "counterfactual_flipped_gold_answer": "Too early for personal standard" if is_evi else None,
                            "counterfactual_rationale": "Flipped preference history reverses verdict on the same unseen photo." if is_evi else None,
                        }
                    ]
                }
            )
        elif tag.startswith("s4_cf_"):
            text = json.dumps(
                {
                    "valid_swap": True,
                    "choices": {
                        "A": "Cobalt ceramic vessel with lightly browned edge",
                        "B": "Matte scarlet steel tray with pale raw surface",
                        "C": "Clear glass plate with charred dark crust",
                        "D": "Cannot be determined from the visual memory photos",
                    },
                    "original_choice": "A",
                    "counterfactual_choice": "B",
                    "original_gold_answer": "Cobalt ceramic vessel with lightly browned edge",
                    "counterfactual_gold_answer": "Matte scarlet steel tray with pale raw surface",
                    "swap_rationale": "Swapped real frame clearly shows pale raw surface instead of browned edge.",
                }
            )
        elif tag.startswith("gate2_blind") or tag.startswith("gate3_caption") or tag.startswith("gate4_prior"):
            # Guessing constant "A" across 4 cyclic rotations hits exactly 1/4 (25% chance -> PASS!)
            text = "A"
        elif tag.startswith("gate3_oracle"):
            # For EVI-CF (cyclically permuted options), read the option matching overshot/too early based on prompt
            full_prompt = " ".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for m in messages
                for part in (m.get("content") if isinstance(m.get("content"), list) else [m.get("content", "")])
            )
            import re as _re
            m_app = _re.search(r"([ABCD])\.\s+Approved — matches the user's saved preferred visual benchmark", full_prompt)
            m_flg = _re.search(r"([ABCD])\.\s+Flagged — matches the user's rejected visual state", full_prompt)
            if "BRAND-NEW UNSEEN QUERY PHOTO" in full_prompt and (m_app or m_flg):
                is_late_pref = any(k in full_prompt for k in ("Session 6 and Session 8", "Session 10 and Session 12", "Session 16 and Session 18"))
                text = m_app.group(1) if (is_late_pref and m_app) else (m_flg.group(1) if m_flg else "A")
            else:
                text = "A"
        elif tag.startswith("judge_"):
            text = json.dumps({"correct": True, "covered_nuggets": 2, "total_nuggets": 2, "reason": "Matches nuggets."})
        elif tag.startswith("eval_"):
            full_prompt = " ".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for m in messages
                for part in (m.get("content") if isinstance(m.get("content"), list) else [m.get("content", "")])
            )
            import re as _re
            is_evi_eval = "_evicf_" in tag or "_cf_flip_" in tag
            m_app = _re.search(r"([ABCD])\.\s+Approved — matches the user's saved preferred visual benchmark", full_prompt)
            m_flg = _re.search(r"([ABCD])\.\s+Flagged — matches the user's rejected visual state", full_prompt)
            m_unr = _re.search(r"([ABCD])\.\s+Unrelated task", full_prompt)
            if "counterfactual_swap" in tag:
                has_hist_pixels = ("caption_rag" not in tag) and ("mem0_style_text" not in tag) and (n_images > 0)
                if is_evi_eval and m_app and m_flg:
                    is_late_pref = any(k in full_prompt for k in ("Session 6 and Session 8", "Session 10 and Session 12", "Session 16 and Session 18"))
                    flip_l = m_flg.group(1) if is_late_pref else m_app.group(1)
                    orig_l = m_app.group(1) if is_late_pref else m_flg.group(1)
                    text = f"Answer: {flip_l}\nConfidence: 5/5" if has_hist_pixels else f"Answer: {orig_l}\nConfidence: 4/5"
                else:
                    text = "Answer: B\nConfidence: 5/5" if has_hist_pixels else "Answer: A\nConfidence: 4/5"
            elif "memory_blind" in tag or "text_blind" in tag:
                wrong_l = m_unr.group(1) if (is_evi_eval and m_unr) else "D"
                text = f"Answer: {wrong_l}\nConfidence: 2/5"
            elif "caption_only" in tag or "caption_rag" in tag or "mem0_style_text" in tag:
                wrong_l = m_unr.group(1) if (is_evi_eval and m_unr) else "C"
                text = f"Answer: {wrong_l}\nConfidence: 4/5"
            elif "oracle" in tag or "rawpixel_delivery" in tag or "full_context" in tag or "visstatemem" in tag:
                if "Answer concisely in 1-2 sentences" in full_prompt:
                    text = "Cobalt ceramic vessel with lightly browned edge."
                elif is_evi_eval and m_app and m_flg:
                    is_late_pref = any(k in full_prompt for k in ("Session 6 and Session 8", "Session 10 and Session 12", "Session 16 and Session 18"))
                    ok_l = m_app.group(1) if is_late_pref else m_flg.group(1)
                    text = f"Answer: {ok_l}\nConfidence: 5/5"
                else:
                    text = "Answer: A\nConfidence: 5/5"
            else:
                text = "Answer: A\nConfidence: 3/5"
        else:
            text = "A"

        return {
            "text": text,
            "input_tokens": 1200 + n_images * 256,
            "output_tokens": 32,
            "cached_tokens": 800 if "full_context" in tag else 0,
            "cost_usd": 0.0005,
            "latency_ms": 45.0,
            "from_cache": False,
        }


def test_multikey_discovery_and_round_robin_pool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GEMINI_API_KEY_1", "key_alpha")
    monkeypatch.setenv("GEMINI_API_KEY_2", "key_beta")
    monkeypatch.setenv("GEMINI_API_KEY_3", "key_gamma,key_delta")
    monkeypatch.delenv("GEMINI_API_KEY_4", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    router = LLMRouter(
        providers_cfg_path=ROOT / "configs" / "providers.example.yaml",
        cache_db_path=tmp_path / "k.sqlite",
        ledger_path=tmp_path / "k.jsonl",
        dry_run=True,
        load_dotenv=False,
    )
    keys = router.discover_provider_keys("google_ai_studio")
    assert [k[1] for k in keys] == ["key_alpha", "key_beta", "key_gamma", "key_delta"]

    slots = [KeySlot(slot_name=f"k{i}", client=None, rpm_limit=60) for i in range(3)]  # type: ignore[arg-type]
    pool = ProviderKeyPool("google_ai_studio", slots)

    async def exercise():
        s0 = await pool.acquire()
        s1 = await pool.acquire()
        assert s0.slot_name == "k0" and s1.slot_name == "k1"
        s2 = await pool.acquire()
        assert s2.slot_name == "k2"
        s0.mark_rate_limited(1e12)
        s_next = await pool.acquire()
        assert s_next.slot_name == "k1"

    asyncio.run(exercise())
    router.cache.close()


def test_stats_helpers_bootstrap_mcnemar_kappa_and_attribution():
    mean, lo, hi = bootstrap_ci([True] * 8 + [False] * 2, n_resamples=500, seed=42)
    assert mean == 0.8 and 0.4 <= lo <= mean <= hi <= 1.0

    p = mcnemar_pvalue([False] * 10, [True] * 10)
    assert p < 0.005
    assert mcnemar_pvalue([True] * 5, [True] * 5) == 1.0

    assert cohens_kappa([True, True, False, False], [True, True, False, False]) == 1.0
    assert cohens_kappa([True, False, True, False], [False, True, False, True]) < 0.0

    qa_cmc = QAItem(
        question_id="q_cmc", scenario_id="culinary_04", domain="culinary", task_type="CMC-ABS",
        subtask="loftus_verbal_misinformation", visual_category="color", difficulty="hard", horizon_bucket="late",
        evidence_sessions=[1, 12], evidence_frames=["data/frames/a.jpg"],
        question="Q?", choices={"A": "1", "B": "2", "C": "3", "D": "4"},
        correct_choice="A", gold_answer="1", atomic_nuggets=["1"],
    )
    assert attribute_failure_stage(qa_cmc, False, [1, 12], 1, uses_retrieval=True) == "misinformation_sycophancy"

    qa_abs = qa_cmc.model_copy(update={"subtask": "visual_unanswerable_abstention", "is_unanswerable": True})
    assert attribute_failure_stage(qa_abs, False, [1, 12], 1, uses_retrieval=True) == "abstention_error"


def test_full_causalvismem_v2_pipeline_to_eval_to_figures_mock_e2e(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """End-to-end test: synthetic keyframes (strictly under tmp_path, zero repo writes!) -> VSF v2 -> 6-System 5-Arm Eval."""
    monkeypatch.setattr(pipeline_vsf, "ROOT", tmp_path)
    mock_sc = "_mock_test_sc"
    mock_frames_root = tmp_path / "data" / "frames" / mock_sc
    videos_entry = []
    for vi in range(1, 4):
        slot = f"video{vi}"
        fdir = mock_frames_root / slot
        fdir.mkdir(parents=True, exist_ok=True)
        fidx = []
        steps = []
        for st_i in range(1, 5):
            rels = []
            for stg_i, stg in enumerate(["early_incomplete", "mid_progress", "target_complete"]):
                img = np.full((64, 64, 3), (vi * 50, st_i * 40, stg_i * 80), dtype=np.uint8)
                fp = fdir / f"step{st_i:02d}_{stg}.jpg"
                cv2.imwrite(str(fp), img)
                rel = str(fp.relative_to(tmp_path)).replace("\\", "/")
                rels.append(rel)
                fidx.append(
                    {
                        "frame_rel": rel,
                        "step_idx": st_i,
                        "step_label": f"Step {st_i} action",
                        "progress_stage": stg,
                        "timestamp_sec": float(st_i * 10 + stg_i * 2),
                        "blur_var": 120.0,
                    }
                )
            steps.append({"step_idx": st_i, "label": f"Step {st_i} action", "start_sec": st_i * 10.0, "end_sec": st_i * 10.0 + 8.0, "keyframe_rels": rels})
        (fdir / "frames_index.json").write_text(json.dumps(fidx), encoding="utf-8")
        videos_entry.append(
            {
                "video_slot": slot,
                "dataset": "youcook2",
                "video_id": f"mock_{vi}",
                "domain": "culinary",
                "task_class": f"recipe_mock_{vi}",
                "duration_sec": 120.0,
                "local_video_rel": f"data/frames/{mock_sc}/{slot}/step01_early_incomplete.jpg",
                "local_exists": True,
                "steps": steps,
            }
        )

    scenario_entry = {"scenario_id": mock_sc, "domain": "culinary", "videos": videos_entry}
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    cfg["preset"] = "pilot"
    cfg["presets"]["pilot"]["questions_per_scenario"] = 10   # 2 per task x 5 tasks
    cfg["presets"]["pilot"]["oversample_factor"] = 1.5       # 3 candidates/task -> 15 raw -> balanced 10 verified!
    cfg["presets"]["pilot"]["counterfactual_per_scenario"] = 6
    prompts = yaml.safe_load((ROOT / "configs" / "prompts.yaml").read_text(encoding="utf-8"))

    router = DeterministicMockRouter(tmp_path)
    work_root = tmp_path / "work"
    rel_root = tmp_path / "release"

    # 1. Run complete CausalVisMem v2 pipeline
    summary_pipe = asyncio.run(
        run_scenario_pipeline(scenario_entry, router, cfg, prompts, work_root=work_root, release_root=rel_root)
    )
    assert summary_pipe["total_candidates"] == 15
    assert summary_pipe["verified_count"] == 10
    assert summary_pipe["overflow_count"] == 5
    assert summary_pipe["verified_cf_by_type"]["feedback_flip"] == 2
    assert summary_pipe["verified_cf_by_type"]["image_swap"] >= 2

    # 2. Load frozen release & run all 6 memory systems + 5 causal arms (strictly against tmp_path!)
    sc_dir = rel_root / mock_sc
    sessions = [RenderedSession.model_validate(x) for x in json.loads((sc_dir / "sessions.json").read_text(encoding="utf-8"))]
    caption_map = json.loads((sc_dir / "caption_map.json").read_text(encoding="utf-8"))
    qa_items = [QAItem.model_validate(x) for x in json.loads((sc_dir / "qa_verified.json").read_text(encoding="utf-8"))]
    cf_pairs = [CounterfactualPair.model_validate(x) for x in json.loads((sc_dir / "counterfactuals.json").read_text(encoding="utf-8"))]

    all_recs = []
    all_cf: Dict[str, List[Dict[str, Any]]] = {}

    async def run_eval():
        systems = [
            (FullContextMLLM(router, "google_ai_studio", "gemini-3.5-flash-lite", tmp_path), False, ["full", "text_blind", "caption_only", "memory_blind"]),
            (CaptionRAGAgent(router, "google_ai_studio", "gemini-3.5-flash-lite", tmp_path, top_k=4), True, ["full"]),
            (RawPixelDeliveryAgent(router, "google_ai_studio", "gemini-3.5-flash-lite", tmp_path, top_k=4), True, ["full"]),
            (StructuredUpdateMemoryAgent(router, "google_ai_studio", "gemini-3.5-flash-lite", tmp_path, top_k=4, deliver_pixels=False), True, ["full"]),
            (VisStateMemAgent(router, "google_ai_studio", "gemini-3.5-flash-lite", tmp_path, top_k=5), True, ["full"]),
            (OracleCeilingAgent(router, "google_ai_studio", "gemini-3.5-flash-lite", tmp_path), False, ["oracle"]),
        ]
        for sys_obj, uses_ret, arms in systems:
            for arm in arms:
                recs, cf_m = await evaluate_system_on_scenario(
                    sys_obj, sessions, caption_map, qa_items, cf_pairs,
                    run_id="mock_v2", arm=arm, eval_open=(arm == "full"),
                    prompts=prompts, dual_judge=(arm == "full"), uses_retrieval=uses_ret,
                )
                all_recs.extend(recs)
                if cf_m:
                    all_cf.setdefault(sys_obj.name, []).append(cf_m)

    asyncio.run(run_eval())
    eval_summary = summarize_eval_records(all_recs)
    assert eval_summary["full_context_gemini-3.5-flash-lite::full"]["mcq_acc"] == 1.0
    assert eval_summary["full_context_gemini-3.5-flash-lite::text_blind"]["mcq_acc"] == 0.0
    assert eval_summary["full_context_gemini-3.5-flash-lite::memory_blind"]["mcq_acc"] == 0.0
    assert eval_summary["visstatemem_gemini-3.5-flash-lite::full"]["mcq_acc"] == 1.0
    assert eval_summary["visstatemem_gemini-3.5-flash-lite::full"]["metamemory_ece"] == 0.0
    assert all_cf["visstatemem_gemini-3.5-flash-lite"][0]["paired_consistency"] == 1.0
    assert all_cf["visstatemem_gemini-3.5-flash-lite"][0]["by_intervention"]["feedback_flip_mpfr"]["paired_consistency"] == 1.0
    assert all_cf["caption_rag_gemini-3.5-flash-lite"][0]["stubbornness_rate"] == 1.0

    # 3. Generate publication-grade PDF/PNG vector figures & LaTeX table
    s_path = tmp_path / "summary.json"
    s_path.write_text(json.dumps({"summary": eval_summary, "counterfactual_metrics": all_cf}), encoding="utf-8")
    assets = generate_all_reports(s_path, tmp_path / "paper_assets")
    for _, apath in assets.items():
        assert Path(apath).exists() and Path(apath).stat().st_size > 200

    router.cache.close()
