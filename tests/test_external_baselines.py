"""Offline unit tests for External & Open-Ecosystem Baselines (`src/external_baselines.py`)."""
from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import types
from typing import Any, Dict, List
import numpy as np
from PIL import Image

from src.external_baselines import (
    CANONICAL_READER_SYSTEM_PROMPT,
    DenseMultimodalRetriever,
    DenseRawPixelAgent,
    DenseVisStateMemAgent,
    LLMConsolidatedMem0Agent,
    RealMem0LibraryAgent,
    mask_explicit_session_hints,
)
from src.leak_gates import parse_choice_and_confidence
from src.schemas import DialogueTurn, QAItem, RenderedSession, TurnOverride


class _DummyRouter:
    def __init__(self) -> None:
        self.seen_prompts: List[str] = []
        self.seen_systems: List[str] = []

    async def complete(self, messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
        self.seen_systems.append(str(messages[0].get("content", "")))
        user_msg = messages[-1]["content"]
        if isinstance(user_msg, list):
            txt = "\n".join(p.get("text", "") for p in user_msg if p.get("type") == "text")
        else:
            txt = str(user_msg)
        self.seen_prompts.append(txt)
        return {
            "text": "Answer: B\nConfidence: 5",
            "input_tokens": 120,
            "cached_tokens": 0,
            "output_tokens": 8,
            "latency_ms": 12.0,
            "cost_usd": 0.0,
        }


class _MockDenseRetriever(DenseMultimodalRetriever):
    """Deterministic bag-of-keywords embedding retriever for offline unit testing."""

    VOCAB = ["copper", "ceramic", "whisk", "soldering", "approved", "burnt"]

    def __init__(self, mask_session_hints: bool = False):
        super().__init__(text_model_name="mock", vision_model_name="", mask_session_hints=mask_session_hints)

    def _encode_texts(self, texts: List[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            tl = t.lower()
            v = np.array([float(tl.count(w)) for w in self.VOCAB], dtype=np.float32)
            n = float(np.linalg.norm(v))
            vecs.append(v / n if n > 0 else np.zeros(len(self.VOCAB), dtype=np.float32))
        return np.stack(vecs, axis=0)


def _make_sample_data(tmp_path: Path):
    img1 = tmp_path / "f1.jpg"
    img2 = tmp_path / "f2.jpg"
    Image.new("RGB", (32, 32), color=(200, 100, 50)).save(img1)
    Image.new("RGB", (32, 32), color=(50, 100, 200)).save(img2)

    sessions = [
        RenderedSession(
            scenario_id="sc_test",
            session_id=1,
            date="2026-01-01",
            phase="exploration",
            summary="Used copper pot.",
            turns=[
                DialogueTurn(turn_id=1, speaker="user", text="Mixing in a copper pot today.", share_image=True, image_rel="f1.jpg"),
                DialogueTurn(turn_id=2, speaker="assistant", text="Noted copper pot."),
            ],
        ),
        RenderedSession(
            scenario_id="sc_test",
            session_id=2,
            date="2026-01-02",
            phase="practice",
            summary="Used ceramic bowl with whisk.",
            turns=[
                DialogueTurn(turn_id=1, speaker="user", text="Switching to ceramic bowl and bamboo whisk.", share_image=True, image_rel="f2.jpg"),
                DialogueTurn(turn_id=2, speaker="assistant", text="Logged ceramic bowl."),
            ],
        ),
    ]
    cap_map = {"f1.jpg": "copper pot", "f2.jpg": "ceramic bowl"}
    qa = QAItem(
        question_id="q_test_01",
        scenario_id="sc_test",
        domain="culinary",
        task_type="VER",
        subtask="detail_recall",
        visual_category="tool_object",
        difficulty="medium",
        horizon_bucket="early",
        evidence_sessions=[2],
        evidence_frames=["f2.jpg"],
        question="In Session 1, what kind of ceramic whisk setup was shown?",
        choices={"A": "Steel", "B": "Ceramic", "C": "Plastic", "D": "Not visible"},
        correct_choice="B",
        gold_answer="Ceramic",
        atomic_nuggets=["ceramic"],
    )
    return sessions, cap_map, qa


def test_mask_explicit_session_hints() -> None:
    q = "In Session 14, compare with from Session 3 and Session 8."
    masked = mask_explicit_session_hints(q)
    assert "session 14" not in masked.lower()
    assert "session 3" not in masked.lower()
    assert "session 8" not in masked.lower()
    assert "earlier session" in masked.lower()


def test_dense_retriever_respects_nohint_blinding(tmp_path: Path) -> None:
    sessions, cap_map, qa = _make_sample_data(tmp_path)

    # With hints enabled, "Session 1" gets +5.0 bonus -> Session 1 ranks first!
    ret_std = _MockDenseRetriever(mask_session_hints=False)
    ret_std.build(sessions, cap_map, tmp_path)
    assert ret_std.retrieve(qa.question, top_k=1) == [1]

    # With mask_session_hints=True, "Session 1" is stripped -> semantic match ("ceramic", "whisk") selects Session 2!
    ret_nohint = _MockDenseRetriever(mask_session_hints=True)
    ret_nohint.build(sessions, cap_map, tmp_path)
    assert ret_nohint.retrieve(qa.question, top_k=1) == [2]


def test_dense_agents_nohint_keeps_reader_question_intact(tmp_path: Path) -> None:
    sessions, cap_map, qa = _make_sample_data(tmp_path)
    router = _DummyRouter()

    async def _run() -> None:
        # 1. DenseRawPixelAgent (nohint)
        agent_rp = DenseRawPixelAgent(router, "mock", "mock-vlm", tmp_path, _MockDenseRetriever(mask_session_hints=True), top_k=1)
        agent_rp.reset(cap_map)
        for s in sessions:
            await agent_rp.ingest_session(s)
        await agent_rp.finalize_ingestion()
        ans_rp = await agent_rp.answer_question(qa, arm="full")
        assert ans_rp.retrieved_sessions == [2]
        assert ans_rp.pred_choice == "B"
        assert "In Session 1" in router.seen_prompts[-1]

        # 2. DenseVisStateMemAgent (nohint) — must NOT cheat via Session 1 in qa.question!
        agent_vsm = DenseVisStateMemAgent(router, "mock", "mock-vlm", tmp_path, _MockDenseRetriever(mask_session_hints=True), top_k=1)
        agent_vsm.reset(cap_map)
        for s in sessions:
            await agent_vsm.ingest_session(s)
        await agent_vsm.finalize_ingestion()
        ans_vsm = await agent_vsm.answer_question(qa, arm="full")
        assert ans_vsm.retrieved_sessions == [2]
        assert ans_vsm.delivered_images == ["f2.jpg"]
        assert "In Session 1" in router.seen_prompts[-1]

    asyncio.run(_run())


def test_real_mem0_library_agent_with_mock_sdk(tmp_path: Path, monkeypatch: Any) -> None:
    sessions, cap_map, qa = _make_sample_data(tmp_path)
    router = _DummyRouter()

    class _FakeMemory:
        def __init__(self) -> None:
            self.store: List[Dict[str, Any]] = []

        @classmethod
        def from_config(cls, cfg: Dict[str, Any]) -> "_FakeMemory":
            return cls()

        def add(self, msgs: List[Dict[str, str]], user_id: str, metadata: Dict[str, Any]) -> None:
            self.store.append({"memory": msgs[0]["content"][:80], "metadata": metadata, "user_id": user_id})

        def search(self, query: str, user_id: str, limit: int = 8) -> Dict[str, Any]:
            return {"results": [x for x in self.store if x["user_id"] == user_id][:limit]}

    fake_mod = types.ModuleType("mem0")
    fake_mod.Memory = _FakeMemory  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mem0", fake_mod)

    async def _run() -> None:
        agent = RealMem0LibraryAgent(router, "mock", "mock-vlm", tmp_path, mem0_config={"vector_store": {"provider": "qdrant"}}, top_k=4)
        agent.reset(cap_map)
        uid1 = agent._user_id
        for s in sessions:
            await agent.ingest_session(s)
        ans = await agent.answer_question(qa, arm="full")
        assert ans.pred_choice == "B"
        assert ans.retrieved_sessions == [1, 2]
        agent.reset(cap_map)
        assert agent._user_id != uid1

    asyncio.run(_run())


def test_fair_llm_mem0_respects_feedback_flip_overrides(tmp_path: Path) -> None:
    sessions, cap_map, qa = _make_sample_data(tmp_path)
    router = _DummyRouter()

    async def _run() -> None:
        agent = LLMConsolidatedMem0Agent(router, "mock", "mock-vlm", tmp_path, top_k=2, deliver_pixels=True)
        ov = [TurnOverride(session_id=1, frame_rel="f1.jpg", replacement_text="FLAGGED REJECTED copper pot photo!")]
        agent.reset(cap_map, turn_overrides=ov)
        for s in sessions:
            await agent.ingest_session(s)
        await agent.finalize_ingestion()
        # Write-time consolidator must have seen the overridden text & logged write_tokens!
        assert any("FLAGGED REJECTED copper pot photo" in p for p in router.seen_prompts)
        ans = await agent.answer_question(qa, arm="counterfactual_swap")
        assert ans.write_tokens > 0
        assert ans.pred_choice == "B"
        assert router.seen_systems[-1] == CANONICAL_READER_SYSTEM_PROMPT

    asyncio.run(_run())


def test_confidence_one_maps_to_20pct_not_100pct() -> None:
    assert parse_choice_and_confidence("Answer: A\nConfidence: 1") == ("A", 0.2)
    assert parse_choice_and_confidence("Answer: B\nConfidence: 2") == ("B", 0.4)
    assert parse_choice_and_confidence("Answer: C\nConfidence: 5") == ("C", 1.0)
    assert parse_choice_and_confidence("Answer: D\nConfidence: 0.75") == ("D", 0.75)


def test_dense_vsm_evi_calls_dense_retriever_not_bypass(tmp_path: Path) -> None:
    sessions, cap_map, qa = _make_sample_data(tmp_path)
    evi_qa = qa.model_copy(update={"task_type": "EVI-CF", "query_image_rel": "f2.jpg"})
    ret = _MockDenseRetriever(mask_session_hints=True)
    calls = []
    orig_rs = ret.retrieve_scored

    def spy_rs(q: str, query_image_path: Any = None):
        calls.append((q, query_image_path))
        return orig_rs(q, query_image_path=query_image_path)

    ret.retrieve_scored = spy_rs  # type: ignore[method-assign]
    router = _DummyRouter()

    async def _run() -> None:
        agent = DenseVisStateMemAgent(router, "mock", "mock-vlm", tmp_path, ret, top_k=2)
        agent.reset(cap_map)
        for s in sessions:
            await agent.ingest_session(s)
        await agent.finalize_ingestion()
        await agent.answer_question(evi_qa, arm="full")
        assert len(calls) == 1
        assert calls[0][1] == tmp_path / "f2.jpg"
        assert router.seen_systems[-1] == CANONICAL_READER_SYSTEM_PROMPT

    asyncio.run(_run())


def test_mask_session_hints_clean_spacing_and_dates() -> None:
    from src.external_baselines import mask_explicit_session_hints

    out = mask_explicit_session_hints("In the Session 11 photo from 2025-08-02 on Day 97, what color is it?")
    assert "thean" not in out.lower()
    assert "session 11" not in out.lower()
    assert "2025-08-02" not in out
    assert "day 97" not in out.lower()


def test_markdown_bold_choice_and_confidence_parsing() -> None:
    assert parse_choice_and_confidence("**Answer**: **B**\n**Confidence (1-5)**: **1**") == ("B", 0.2)
    assert parse_choice_and_confidence("A careful check shows the answer is C\nConfidence: 5") == ("C", 1.0)


def test_extract_feature_tensor_transformers_v5_compat() -> None:
    import numpy as np
    from src.external_baselines import _extract_feature_tensor

    class _FakeTensor:
        def norm(self, **kwargs):
            return self

    class _FakeOutput:
        def __init__(self) -> None:
            self.pooler_output = _FakeTensor()

    t = _FakeTensor()
    assert _extract_feature_tensor(t) is t
    assert isinstance(_extract_feature_tensor(_FakeOutput()), _FakeTensor)


def test_attribute_failure_stage_evi_text_only_is_delivery_drop(tmp_path: Path) -> None:
    from src.eval_harness import attribute_failure_stage

    _, _, qa = _make_sample_data(tmp_path)
    evi_qa = qa.model_copy(update={"task_type": "EVI-CF", "query_image_rel": "f2.jpg"})
    # CaptionRAG delivers ONLY the unseen query image (count=1) and 0 historical images -> must be delivery_drop!
    stage = attribute_failure_stage(evi_qa, mcq_correct=False, retrieved_sessions=evi_qa.evidence_sessions, delivered_images_count=1, uses_retrieval=True)
    assert stage == "delivery_drop"
    # RawPixel delivers 1 history image + 1 query image (count=2) -> experiential_reasoning_error
    stage2 = attribute_failure_stage(evi_qa, mcq_correct=False, retrieved_sessions=evi_qa.evidence_sessions, delivered_images_count=2, uses_retrieval=True)
    assert stage2 == "experiential_reasoning_error"


def test_compute_ece_exact_integer_binning_boundary() -> None:
    from src.eval_harness import compute_ece

    # Guard IEEE-754 np.linspace bug where 0.4 and 0.6 merged into the same bin giving 0.0 instead of 0.6!
    assert compute_ece([0.4, 0.6], [True, False]) == 0.6
    assert abs(float(compute_ece([0.4, 0.6], [True, False], decimals=None)) - 0.6) < 1e-12


def test_parser_markdown_prose_and_article_edge_cases() -> None:
    from src.leak_gates import parse_choice_letter

    assert parse_choice_and_confidence("**Answer:** **B**\n**Confidence:** **4**") == ("B", 0.8)
    assert parse_choice_and_confidence("The answer is a black skillet.\nAnswer: C\nConfidence: .85") == ("C", 0.85)
    assert parse_choice_and_confidence("A careful review suggests option C is best.\nConfidence: 4") == ("C", 0.8)
    assert parse_choice_and_confidence("Option A is wrong, so the answer is B.\nConfidence: 4") == ("B", 0.8)
    assert parse_choice_letter("A cast-iron skillet is visible on the stove.") is None


def test_llm_router_atomic_concurrency_budget_and_external_guard(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor
    import time as _t
    import pytest
    from src.llm_router import BudgetExceededError, LLMRouter

    cfg = tmp_path / "providers.yaml"
    cfg.write_text(
        "providers:\n"
        "  mock_p:\n"
        "    base_url: http://localhost:9999/v1\n"
        "    api_key_env: MOCK_KEY\n"
        "    models:\n"
        "      big_m:\n"
        "        input_per_m: 1000.0\n"
        "        output_per_m: 1000.0\n"
        "  missing_key_p:\n"
        "    base_url: https://example.invalid/v1\n"
        "    api_key_env: DEFINITELY_UNSET_KEY_XYZ\n"
        "    models:\n"
        "      big_m:\n"
        "        input_per_m: 1000.0\n"
        "        output_per_m: 1000.0\n"
        "roles: {}\n",
        encoding="utf-8",
    )
    router = LLMRouter(cfg, tmp_path / "c.sqlite", tmp_path / "l.jsonl", max_budget_usd=1.0, dry_run=False)

    # 1. Reservation leak guard: _get_pool_and_sem raising EnvironmentError MUST release _reserved_usd back to 0.0!
    with pytest.raises(EnvironmentError):
        asyncio.run(router._complete_single([{"role": "user", "content": "hi"}], provider="missing_key_p", model="big_m", max_tokens=500, use_cache=False))
    assert router._reserved_usd == 0.0

    # 2. Async concurrent reservation check: 3 calls each reserving >= $0.50 on $1.00 budget must block >=2 of them!
    class _SlowClient:
        class _Chat:
            class _Comp:
                async def create(self, **kw):
                    await asyncio.sleep(0.05)
                    return types.SimpleNamespace(
                        choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="ok"), finish_reason="stop")],
                        usage=types.SimpleNamespace(prompt_tokens=100, completion_tokens=500, prompt_tokens_details=None),
                    )
            completions = _Comp()
        chat = _Chat()

    from src.llm_router import KeySlot, ProviderKeyPool
    router._pools["mock_p"] = ProviderKeyPool("mock_p", [KeySlot("k1", _SlowClient())])
    router._semaphores["mock_p"] = asyncio.Semaphore(10)

    async def _burst():
        return await asyncio.gather(
            *(router._complete_single([{"role": "user", "content": "hi"}], provider="mock_p", model="big_m", max_tokens=600, use_cache=False) for _ in range(3)),
            return_exceptions=True,
        )

    res = asyncio.run(_burst())
    budget_errs = [x for x in res if isinstance(x, BudgetExceededError)]
    assert len(budget_errs) >= 2
    assert router.total_cost_usd <= 1.0
    assert router._reserved_usd == 0.0

    # 3. Multi-threaded external SDK concurrent reservation: 3 threads x $0.75 over $1.00 budget must allow ONLY 1!
    router2 = LLMRouter(cfg, tmp_path / "c2.sqlite", tmp_path / "l2.jsonl", max_budget_usd=1.0, dry_run=False)
    ok_cnt = 0
    err_cnt = 0

    def _ext_worker() -> str:
        try:
            with router2.external_budget_reservation(0.75):
                _t.sleep(0.05)
                router2.record_external_usage(provider="openai_official", model="text-embedding-3-small", input_tokens=100, cost_usd=0.75, tag="t")
            return "ok"
        except BudgetExceededError:
            return "blocked"

    with ThreadPoolExecutor(max_workers=3) as ex:
        outs = list(ex.map(lambda _: _ext_worker(), range(3)))
    assert outs.count("ok") == 1 and outs.count("blocked") == 2
    assert abs(router2.total_cost_usd - 0.75) < 1e-9 and router2._reserved_usd == 0.0
    router.cache.close()
    router2.cache.close()


def test_real_mem0_zero_budget_blocks_paid_embedder_add_and_search(tmp_path: Path, monkeypatch: Any) -> None:
    import pytest
    from src.llm_router import BudgetExceededError, LLMRouter

    sessions, cap_map, qa = _make_sample_data(tmp_path)
    cfg = tmp_path / "providers.yaml"
    cfg.write_text("providers:\n  local_vllm:\n    base_url: http://127.0.0.1:8000/v1\n    api_key_env: VLLM_API_KEY\n    models:\n      m: {input_per_m: 0.0, output_per_m: 0.0}\nroles: {}\n", encoding="utf-8")
    router = LLMRouter(cfg, tmp_path / "c.sqlite", tmp_path / "l.jsonl", max_budget_usd=0.0, dry_run=False)
    calls: List[str] = []

    class _SpyMem:
        @classmethod
        def from_config(cls, c): return cls()
        def add(self, *a, **kw): calls.append("SDK_ADD")
        def search(self, *a, **kw): calls.append("SDK_SEARCH"); return {"results": []}

    fake_mod = types.ModuleType("mem0")
    fake_mod.Memory = _SpyMem  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mem0", fake_mod)

    # Local LLM + paid OpenAI embedder MUST be blocked BEFORE SDK_ADD and SDK_SEARCH when max_budget_usd=0.0!
    mcfg = {
        "llm": {"provider": "openai", "config": {"openai_base_url": "http://127.0.0.1:8000/v1", "model": "m"}},
        "embedder": {"provider": "openai", "config": {"model": "text-embedding-3-small"}},
    }
    ag = RealMem0LibraryAgent(router, "local_vllm", "m", tmp_path, mem0_config=mcfg)
    ag.reset(cap_map)
    with pytest.raises(BudgetExceededError):
        asyncio.run(ag.ingest_session(sessions[0]))
    with pytest.raises(BudgetExceededError):
        asyncio.run(ag.answer_question(qa, arm="full"))
    assert calls == []
    router.cache.close()


def test_evi_triplet_verifier_fails_closed_on_few_anchors_and_string_false(tmp_path: Path) -> None:
    from src.pipeline_vsf import step2b_verify_evi_triplets

    img = tmp_path / "x.jpg"
    Image.new("RGB", (16, 16), color=(10, 20, 30)).save(img)
    rel = "x.jpg"

    class _StrFalseRouter:
        dry_run = False
        def build_vision_message(self, text, paths, max_edge=640):
            return {"role": "user", "content": text}
        async def complete(self, messages, **kw):
            return {"text": '{"valid_triplet": "false", "anchors_distinct": "false", "probe_matches_expected": "false"}'}

    sg = {
        "scenario_id": "sc_t",
        "evi_blueprints": [
            {"train_frame_rels": [rel], "train_stages": ["early_incomplete"], "query_frame_rels": [rel], "query_stages": ["early_probe"]},
            {"train_frame_rels": [rel, rel], "train_stages": ["early_incomplete", "target_complete"], "query_frame_rels": [rel], "query_stages": ["early_probe"]},
        ],
    }
    prompts = {"verify_evi_triplet": {"system": "sys", "user": "{expected_match} {expected_idx}"}}
    out = asyncio.run(step2b_verify_evi_triplets(sg, _StrFalseRouter(), prompts, tmp_path, force=True))
    assert out["evi_blueprints"][0]["verified_query_mask"] == [False]
    assert out["evi_blueprints"][1]["verified_query_mask"] == [False]


def test_red_team_gate2_honest_cf_denominator() -> None:
    import json
    from scripts.red_team_gate2 import compute_rt1_digest

    root = Path(__file__).resolve().parent.parent
    rt1 = json.loads((root / "results" / "red_team_gate1_frozen_test.json").read_text(encoding="utf-8"))
    d = compute_rt1_digest(rt1, root / "data" / "release")
    assert d["vis_valid_rate"] == 0.9
    assert d["cf_audited_n"] == 11 and d["cf_valid_count"] == 8 and d["cf_valid_rate"] == 0.727


def test_preflight_reconcile_checks_all_table_cells_including_bold_visstatemem_rows(tmp_path: Path) -> None:
    import json
    import shutil
    from scripts.preflight_audit import _reconcile_all_4_tables

    root = Path(__file__).resolve().parent.parent
    assets = root / "results" / "paper_assets_v21"
    mm = json.loads((assets / "master_metrics_v21.json").read_text(encoding="utf-8"))
    mis, cnt = _reconcile_all_4_tables(mm, assets)
    assert mis == 0 and cnt >= 800

    # Tampering a \textbf{VisStateMem v3 (Ours)} cell in Table 1 MUST be caught (never skipped!)
    import re as _re
    for fn in ("table1_main_results.tex", "table2_ablation.tex", "table3_open_rrg.tex", "table4_dense_nohint.tex"):
        shutil.copy(assets / fn, tmp_path / fn)
    t1 = (tmp_path / "table1_main_results.tex").read_text(encoding="utf-8")
    tampered = _re.sub(r"(\\textbf\{VisStateMem v3 \(Ours\)\} & )[\d.]+", r"\g<1>0.0", t1, count=1)
    assert tampered != t1
    (tmp_path / "table1_main_results.tex").write_text(tampered, encoding="utf-8")
    mis2, cnt2 = _reconcile_all_4_tables(mm, tmp_path)
    assert cnt2 == cnt and mis2 == 1


def test_mask_explicit_session_hints_released_months_and_written_days() -> None:
    stems = [
        ("In the March 1 workshop update, what color is shown?", "march 1"),
        ("Back on day forty-seven, what happened to the paper?", "forty-seven"),
        ("Your July 9 entry for the repair log, what cap was on the desk?", "july 9"),
        ("In your July 16 maintenance pass during disassembly, where was the phone?", "july 16"),
    ]
    for q, forbidden in stems:
        masked = mask_explicit_session_hints(q)
        assert forbidden not in masked.lower(), f"Failed to mask {forbidden!r} in {masked!r}"
        assert "your an earlier" not in masked.lower(), f"Ungrammatical mask output: {masked!r}"
        assert "your that date" not in masked.lower(), f"Ungrammatical mask output: {masked!r}"


def test_semantic_abstention_flag_includes_evi_cannot_be_evaluated() -> None:
    from src.eval_harness import is_abstention_choice_text, is_abstention_prediction

    txt = "Cannot be evaluated — reference photos were never labeled by the user"
    assert is_abstention_choice_text(txt) is True
    q_dict = {"choices": {"A": "Approved", "B": txt}, "abstention_choices": ["B"]}
    assert is_abstention_prediction(q_dict, "B") is True
    assert is_abstention_prediction(q_dict, "A") is False


def test_resolve_session_turns_preserves_rules_and_recollections_during_flip() -> None:
    from src.memory_agents import _resolve_session_turns

    sess = RenderedSession(
        scenario_id="sc_flip",
        session_id=2,
        date="2026-01-05",
        phase="practice",
        summary="",
        turns=[
            DialogueTurn(
                turn_id=1,
                speaker="user",
                text=(
                    "Save this uploaded photo as my APPROVED / PREFERRED visual benchmark. "
                    "Also, please save this personal rule for all future sessions: Whenever water appears, log wet cleanup. "
                    "By the way, back in Session 1 I think the utensil was a blue spatula, right?"
                ),
                share_image=True,
                image_rel="f1.jpg",
            ),
            DialogueTurn(
                turn_id=2,
                speaker="assistant",
                text=(
                    "Got it, saved as approved. I have also saved your new personal rule regarding wet cleanup. "
                    "And noted on the tool from Session 1."
                ),
            ),
        ],
    )
    ov_map = {(2, "f1.jpg"): "Flag this uploaded photo as my REJECTED / DO-NOT-USE visual state."}
    resolved = _resolve_session_turns(sess, ov_map)
    u_txt = resolved[0][1]
    a_txt = resolved[1][1]
    assert "REJECTED / DO-NOT-USE" in u_txt
    assert "personal rule" in u_txt and "wet cleanup" in u_txt
    assert "By the way, back in Session 1" in u_txt
    assert "REJECTED / DO-NOT-USE" in a_txt
    assert "saved your new personal rule" in a_txt
    assert "Session 1" in a_txt


def test_paired_gap_signflip_pvalue_exact_dp() -> None:
    from scripts.recompute_v21_assets import _paired_gap_signflip_pvalue

    # 4 positive nonzero diffs of +1 -> two-sided exact p = 2 / 2^4 = 0.125
    assert abs(_paired_gap_signflip_pvalue([1, 1, 1, 1, 0, 0]) - 0.125) < 1e-6
    assert _paired_gap_signflip_pvalue([0, 0, 0]) == 1.0


def test_shared_dense_retriever_shares_embed_cache_dict() -> None:
    r1 = DenseMultimodalRetriever(text_model_name="mock", vision_model_name="", mask_session_hints=False)
    r2 = DenseMultimodalRetriever(text_model_name="mock", vision_model_name="", mask_session_hints=True, shared_from=r1)
    assert r2._embed_cache is r1._embed_cache


def test_recompute_infers_v21_order_for_custom_run_id() -> None:
    from scripts.recompute_v21_assets import _infer_is_v21_order_qa

    v20 = {"q1": {"correct_choice": "B"}, "q2": {"correct_choice": "A"}}
    v21 = {"q1": {"correct_choice": "D"}, "q2": {"correct_choice": "C"}}
    recs_v21 = [
        {"run_id": "custom_balanced_run", "question_id": "q1", "pred_choice": "D", "mcq_correct": True},
        {"run_id": "custom_balanced_run", "question_id": "q2", "pred_choice": "C", "mcq_correct": True},
    ]
    recs_v20 = [
        {"run_id": "custom_old_run", "question_id": "q1", "pred_choice": "B", "mcq_correct": True},
        {"run_id": "custom_old_run", "question_id": "q2", "pred_choice": "A", "mcq_correct": True},
    ]
    assert _infer_is_v21_order_qa(recs_v21, v21, v20) is True
    assert _infer_is_v21_order_qa(recs_v20, v21, v20) is False


def test_all_30_v21_feedback_flips_20_sessions_and_60_vsm_tags() -> None:
    """Full 20-session regression across all 30 v2.1 feedback_flip pairs + 60/60 VisStateMem EVI tag accuracy."""
    import json
    import re
    from src.memory_agents import VisStateMemAgent, _resolve_session_turns
    from src.schemas import CounterfactualPair, RenderedSession

    repo_root = Path(__file__).resolve().parent.parent
    rel_root = repo_root / "data" / "release_v21"
    flip_count = 0
    tag_total = 0
    for sc_dir in sorted(p for p in rel_root.iterdir() if p.is_dir()):
        sessions = [RenderedSession.model_validate(x) for x in json.loads((sc_dir / "sessions.json").read_text(encoding="utf-8"))]
        s_by_id = {s.session_id: s for s in sessions}
        cmap = json.loads((sc_dir / "caption_map.json").read_text(encoding="utf-8"))
        cfs = [CounterfactualPair.model_validate(x) for x in json.loads((sc_dir / "counterfactuals.json").read_text(encoding="utf-8"))]

        # 1. Verify VisStateMemAgent tags all 60 EVI-CF reference sessions with 0 inversions and 0 neutrals
        ag = VisStateMemAgent(None, "p", "m", repo_root)
        ag.reset(caption_map=cmap)
        for s in sessions:
            asyncio.run(ag.ingest_session(s))
        tag_by_sid = {u["session_id"]: u["feedback_tag"] for u in ag.visual_units}

        for cf in cfs:
            if cf.intervention_type != "feedback_flip":
                continue
            flip_count += 1
            ov = {(to.session_id, to.frame_rel): to.replacement_text for to in cf.turn_overrides}
            ag_cf = VisStateMemAgent(None, "p", "m", repo_root)
            ag_cf.reset(caption_map=cmap, turn_overrides=cf.turn_overrides)
            for s in sessions:
                asyncio.run(ag_cf.ingest_session(s))
            cf_tag_by_sid = {u["session_id"]: u["feedback_tag"] for u in ag_cf.visual_units}
            for to in cf.turn_overrides:
                expected_orig_tag = "REJECTED_STATE" if "APPROVED" in to.replacement_text.upper() else "APPROVED_BENCHMARK"
                expected_cf_tag = "APPROVED_BENCHMARK" if expected_orig_tag == "REJECTED_STATE" else "REJECTED_STATE"
                assert tag_by_sid.get(to.session_id) == expected_orig_tag, (
                    f"{cf.pair_id} S{to.session_id}: expected {expected_orig_tag}, got {tag_by_sid.get(to.session_id)}"
                )
                assert cf_tag_by_sid.get(to.session_id) == expected_cf_tag, (
                    f"{cf.pair_id} flipped S{to.session_id}: expected {expected_cf_tag}, got {cf_tag_by_sid.get(to.session_id)}"
                )
                tag_total += 1
            for s in sessions:
                res = _resolve_session_turns(s, ov, all_sessions=sessions)
                for _t, rtxt in res:
                    assert not re.search(r"\ban\s+(?:logged|recorded|session|day|today's)\b|\bcheckpoint\s+point\b|\bone\s+the\b", rtxt, re.I), (
                        f"Grammar artifact in {cf.pair_id} S{s.session_id}: {rtxt}"
                    )
                    assert ". today's flagged visual state" not in rtxt, (
                        f"Lowercase sentence start in {cf.pair_id} S{s.session_id}: {rtxt}"
                    )
            if cf.pair_id == "crafts_daily_02_cf_flip_073":
                s4 = " ".join(r for _, r in _resolve_session_turns(s_by_id[4], ov, all_sessions=sessions))
                assert "This replaces the previous baseline we retired on Day 18." in s4
            elif cf.pair_id == "crafts_daily_02_cf_flip_074":
                s8 = " ".join(r for _, r in _resolve_session_turns(s_by_id[8], ov, all_sessions=sessions))
                assert "It's Day 67." in s8 and "This replaces the checkpoint from Day 49." in s8
            elif cf.pair_id == "crafts_daily_03_cf_flip_084":
                s18 = " ".join(r for _, r in _resolve_session_turns(s_by_id[18], ov, all_sessions=sessions))
                assert "MakeMatchaTea" in s18 and "exactly where I need it to be" not in s18
            elif cf.pair_id == "culinary_01_cf_flip_076":
                s8 = " ".join(r for _, r in _resolve_session_turns(s_by_id[8], ov, all_sessions=sessions))
                assert "switch over to more recipe_111 work later this week" in s8
            elif cf.pair_id == "repair_assembly_01_cf_flip_076":
                s13 = " ".join(r for _, r in _resolve_session_turns(s_by_id[13], ov, all_sessions=sessions))
                assert "Make sure all small parts are secured in your current vessel." in s13
            elif cf.pair_id == "crafts_daily_01_cf_flip_074":
                s4 = " ".join(r for _, r in _resolve_session_turns(s_by_id[4], ov, all_sessions=sessions))
                assert "balcony" in s4 and "medium" in s4
                s6 = " ".join(r for _, r in _resolve_session_turns(s_by_id[6], ov, all_sessions=sessions))
                assert "approved on day twenty-seven" not in s6.lower()
            elif cf.pair_id == "culinary_01_cf_flip_078":
                s10 = " ".join(r for _, r in _resolve_session_turns(s_by_id[10], ov, all_sessions=sessions))
                assert "didn't pass" not in s10.lower() and "rejection in session 9" not in s10.lower()
            elif cf.pair_id == "culinary_02_cf_flip_074":
                s6 = " ".join(r for _, r in _resolve_session_turns(s_by_id[6], ov, all_sessions=sessions))
                assert "approved session 4 benchmark" not in s6.lower()
            elif cf.pair_id == "culinary_01_cf_flip_080":
                s14 = " ".join(r for _, r in _resolve_session_turns(s_by_id[14], ov, all_sessions=sessions))
                assert "session 10 benchmark" not in s14.lower() and "an approved reference point" in s14
            elif cf.pair_id == "culinary_02_cf_flip_076":
                s17 = " ".join(r for _, r in _resolve_session_turns(s_by_id[17], ov, all_sessions=sessions))
                assert "for an approved benchmark?" in s17
            elif cf.pair_id == "culinary_01_cf_flip_074":
                s2 = " ".join(r for _, r in _resolve_session_turns(s_by_id[2], ov, all_sessions=sessions))
                s4 = " ".join(r for _, r in _resolve_session_turns(s_by_id[4], ov, all_sessions=sessions))
                s8 = " ".join(r for _, r in _resolve_session_turns(s_by_id[8], ov, all_sessions=sessions))
                assert "left it on the heat too long" not in s2.lower() and "but looking at the image" not in s2.lower()
                assert "made all the difference" not in s4.lower()
                assert "locked in during session 4" not in s8.lower() and "what target to aim for" not in s8.lower()
            elif cf.pair_id == "culinary_03_cf_flip_073":
                s6 = " ".join(r for _, r in _resolve_session_turns(s_by_id[6], ov, all_sessions=sessions))
                assert "matches the day 28 standard" not in s6.lower()
            elif cf.pair_id == "repair_assembly_01_cf_flip_075":
                s12 = " ".join(r for _, r in _resolve_session_turns(s_by_id[12], ov, all_sessions=sessions))
                assert "Remember to keep all small hardware secured inside your current vessel so nothing gets misplaced." in s12
            elif cf.pair_id == "repair_assembly_02_cf_flip_075":
                s8 = " ".join(r for _, r in _resolve_session_turns(s_by_id[8], ov, all_sessions=sessions))
                assert "The components are categorized correctly according to your saved rule." in s8
            elif cf.pair_id == "repair_assembly_03_cf_flip_076":
                s8 = " ".join(r for _, r in _resolve_session_turns(s_by_id[8], ov, all_sessions=sessions))
                assert "Having these rules logged makes the verification much faster." in s8
                assert "all prior rules have been successfully applied." in s8
            elif cf.pair_id == "crafts_daily_02_cf_flip_077":
                s13 = " ".join(r for _, r in _resolve_session_turns(s_by_id[13], ov, all_sessions=sessions))
                assert "routine hands-on protocol" in s13
            elif cf.pair_id == "crafts_daily_03_cf_flip_078":
                s9 = " ".join(r for _, r in _resolve_session_turns(s_by_id[9], ov, all_sessions=sessions))
                assert "issue was mostly pacing" not in s9.lower()
            elif cf.pair_id == "crafts_daily_03_cf_flip_079":
                s10 = " ".join(r for _, r in _resolve_session_turns(s_by_id[10], ov, all_sessions=sessions))
                assert "pacing changes worked out" not in s10.lower()
            elif cf.pair_id == "culinary_01_cf_flip_081":
                s13 = " ".join(r for _, r in _resolve_session_turns(s_by_id[13], ov, all_sessions=sessions))
                assert "about the timing issue" not in s13.lower()
    assert flip_count == 30 and tag_total == 60


def test_load_merged_records_rejects_metric_field_conflicts(tmp_path: Path) -> None:
    import json
    import pytest
    from scripts.recompute_v21_assets import load_merged_records

    d1 = tmp_path / "run_a"
    d2 = tmp_path / "run_b"
    d1.mkdir()
    d2.mkdir()
    base = {
        "system_name": "visstatemem_m",
        "arm": "full",
        "question_id": "q1",
        "pred_choice": "A",
        "mcq_correct": True,
        "confidence": 1.0,
        "retrieved_sessions": [1],
        "input_tokens": 100,
        "cached_tokens": 0,
        "output_tokens": 10,
        "write_tokens": 0,
        "latency_ms": 1200.5,
        "write_latency_ms": 0.0,
        "cost_usd": 0.0,
        "delivered_images_count": 2,
    }
    for field, val in (
        ("confidence", 0.2),
        ("input_tokens", 10),
        ("cached_tokens", 99999),
        ("latency_ms", 99999.0),
    ):
        conflict = dict(base, **{field: val})
        (d1 / "records.jsonl").write_text(json.dumps(base) + "\n", encoding="utf-8")
        (d2 / "records.jsonl").write_text(json.dumps(conflict) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Conflicting cross-run duplicate"):
            load_merged_records([d1, d2])
        with pytest.raises(ValueError, match="Conflicting cross-run duplicate"):
            load_merged_records([d2, d1])


def test_ledger_only_fallback_without_summary_json(tmp_path: Path) -> None:
    import json
    from scripts.recompute_v21_assets import load_recovered_confidences_from_ledger

    ledger = tmp_path / "sqlite_ece_recovery_ledger.jsonl"
    rows = [
        {"model": "m1", "system_name": "s1", "arm": "full", "question_id": "q1", "mode": "exact_sha256", "recovered_confidence": 0.2, "flipped_1_to_02": True},
        {"model": "m1", "system_name": "s1", "arm": "full", "question_id": "q2", "mode": "exact_sha256", "recovered_confidence": None, "flipped_1_to_02": False},
        {"model": "m1", "system_name": "ext", "arm": "full", "question_id": "q3", "mode": "external_token_sig", "recovered_confidence": 1.0, "flipped_1_to_02": False},
        {"model": "m1", "system_name": "ext", "arm": "full", "question_id": "q4", "mode": "retired_fallback_token_sig", "recovered_confidence": 0.8, "flipped_1_to_02": False},
        {"model": "m1", "system_name": "ext", "arm": "full", "question_id": "q5", "mode": "kept_non_one_external", "recovered_confidence": 0.8, "flipped_1_to_02": False},
        {"model": "m1", "system_name": "ext", "arm": "full", "question_id": "q6", "mode": "kept_ambiguous_or_unmatched_external", "recovered_confidence": 0.6, "flipped_1_to_02": False},
    ]
    ledger.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    all_recs = {
        "m1": [
            {"run_id": "frozen_test_m1", "system_name": r["system_name"], "arm": r["arm"], "question_id": r["question_id"]}
            for r in rows
        ]
    }
    rec, audit, out_rows = load_recovered_confidences_from_ledger(ledger, tmp_path / "missing_summary.json", all_recs, {"q1", "q2", "q3", "q4", "q5", "q6"})
    assert len(out_rows) == 6 and len(rec) == 5
    assert audit["exact_sha256_matched"] == 2
    assert audit["exact_sha256_conf_none_refusal"] == 1
    assert audit["token_sig_matched_external"] == 2
    assert audit["token_sig_matched_external_db"] == 1
    assert audit["token_sig_matched_retired_fallback"] == 1
    assert audit["kept_original_external"] == 2
    assert audit["external_sig_ambiguous"] == 0
    assert audit["flipped_1_to_02_total"] == 1
    assert audit["flipped_by_system_arm"] == {"s1::full": 1}
    assert audit["recovery_source"] == "published_ledger_fallback"

    # Real 8,511-row shipped ledger exact 10/10 parity against sqlite_ece_recovery.json!
    repo_root = Path(__file__).resolve().parent.parent
    real_ledger = repo_root / "results" / "paper_assets_v21" / "sqlite_ece_recovery_ledger.jsonl"
    real_summary = json.loads((repo_root / "results" / "paper_assets_v21" / "sqlite_ece_recovery.json").read_text(encoding="utf-8"))["audit_summary"]
    real_rec, real_audit, real_rows = load_recovered_confidences_from_ledger(real_ledger, tmp_path / "absent.json", {}, set())
    assert len(real_rows) == 8511 and len(real_rec) == 8506
    for k in (
        "exact_sha256_matched",
        "exact_sha256_conf_none_refusal",
        "exact_sha256_missed",
        "token_sig_matched_external",
        "token_sig_matched_external_db",
        "token_sig_matched_retired_fallback",
        "external_sig_ambiguous",
        "kept_original_external",
        "flipped_1_to_02_total",
        "flipped_by_system_arm",
    ):
        assert real_audit[k] == real_summary[k], f"Ledger fallback mismatch on {k}: {real_audit[k]} != {real_summary[k]}"


def test_reconcile_table5_bridge_and_ir_diagnostics(tmp_path: Path) -> None:
    import json
    from scripts.preflight_audit import _reconcile_all_4_tables, _reconcile_table5_and_ir
    from scripts.analyze_ir_and_behavior import compute_ir_ranking
    from src.eval_harness import parse_strict_judge_bool
    from src.memory_agents import VisStateMemAgent, _resolve_session_turns
    from src.schemas import RenderedSession

    # 1. Strict judge bool regression guard (fails closed on "false", "0", -1, 2, 0.5, NaN)
    assert parse_strict_judge_bool(True) is True
    assert parse_strict_judge_bool(False) is False
    assert parse_strict_judge_bool(1) is True
    assert parse_strict_judge_bool(0) is False
    assert parse_strict_judge_bool(-1) is False
    assert parse_strict_judge_bool(2) is False
    assert parse_strict_judge_bool(0.5) is False
    assert parse_strict_judge_bool(float("nan")) is False
    assert parse_strict_judge_bool("false") is False
    assert parse_strict_judge_bool("False") is False
    assert parse_strict_judge_bool("0") is False
    assert parse_strict_judge_bool("true") is True

    # 2. User-only upload-turn tagger MUST NOT leak assistant-turn text (`crafts_daily_02` S3 + synthetic)
    repo_root = Path(__file__).resolve().parent.parent
    cd02_sess = [
        RenderedSession.model_validate(x)
        for x in json.loads((repo_root / "data" / "release_v21" / "crafts_daily_02" / "sessions.json").read_text(encoding="utf-8"))
    ]
    s3 = next(s for s in cd02_sess if s.session_id == 3)
    s3_rt = _resolve_session_turns(s3, None, all_sessions=cd02_sess)
    assert VisStateMemAgent.classify_upload_feedback_tag(s3_rt, 0, legacy_v20=False) is None
    synth = RenderedSession.model_validate({
        "scenario_id": "synth_test", "session_id": 99, "date": "2026-01-01", "phase": "practice", "summary": "synth",
        "turns": [
            {"turn_id": 1, "speaker": "User", "text": "Uploading current workspace photo.", "share_image": True, "image_rel": "x.jpg"},
            {"turn_id": 2, "speaker": "Assistant", "text": "Reminder: compared to the previous REJECTED / DO-NOT-USE attempt.", "share_image": False},
        ],
    })
    assert VisStateMemAgent.classify_upload_feedback_tag([(t, t.text) for t in synth.turns], 0) is None

    assets_dir = repo_root / "results" / "paper_assets_v21"
    mm = json.loads((assets_dir / "master_metrics_v21.json").read_text(encoding="utf-8"))
    mismatches, checked = _reconcile_table5_and_ir(mm, assets_dir)
    assert mismatches == 0 and checked >= 220

    # Pure-CPU rank-preserving BM25 sanity check matches shipped IR diagnostics
    bm25 = compute_ir_ranking(repo_root / "data" / "release_v21")
    ir_ship = json.loads((assets_dir / "ir_behavior_diagnostics_v21.json").read_text(encoding="utf-8"))
    assert bm25["n"] == 159
    assert bm25["modes"]["std"]["hit1_pct"] == ir_ship["bm25_ir_ranking"]["modes"]["std"]["hit1_pct"]
    assert bm25["modes"]["nohint"]["mrr"] == ir_ship["bm25_ir_ranking"]["modes"]["nohint"]["mrr"]

    # Negative controls: deleting Gemini section, deleting Table 1 backbone, or tampering BM25/Pixel-L1 MUST fail!
    t5_orig = (assets_dir / "table5_v21_bridge.tex").read_text(encoding="utf-8")
    tamper_dir = tmp_path / "tamper_assets"
    tamper_dir.mkdir()
    for fn in ("table1_main_results.tex", "table2_ablation.tex", "table3_open_rrg.tex", "table4_dense_nohint.tex"):
        (tamper_dir / fn).write_text((assets_dir / fn).read_text(encoding="utf-8"), encoding="utf-8")
    for fn in ("fig7_ir_and_flip_asymmetry.pdf", "fig7_ir_and_flip_asymmetry.png"):
        (tamper_dir / fn).write_bytes(b"ok")
    (tamper_dir / "ir_behavior_diagnostics_v21.json").write_text(
        (assets_dir / "ir_behavior_diagnostics_v21.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    # Control 1: drop Gemini section from Table 5
    (tamper_dir / "table5_v21_bridge.tex").write_text(
        t5_orig.split(r"\multicolumn{10}{l}{\textit{\textbf{Backbone: gemini-3.5-flash-lite")[0] + "\\bottomrule\n\\end{tabular}\n}\n\\end{table}\n",
        encoding="utf-8",
    )
    mm_mis, _ = _reconcile_table5_and_ir(mm, tamper_dir)
    assert mm_mis > 0, "Expected mismatch when Gemini section removed from Table 5!"

    # Control 2: restore Table 5, tamper BM25 No-Hint MRR inside IR JSON
    (tamper_dir / "table5_v21_bridge.tex").write_text(t5_orig, encoding="utf-8")
    ir_bad = json.loads((assets_dir / "ir_behavior_diagnostics_v21.json").read_text(encoding="utf-8"))
    ir_bad["bm25_ir_ranking"]["modes"]["nohint"]["mrr"] = 0.9999
    (tamper_dir / "ir_behavior_diagnostics_v21.json").write_text(json.dumps(ir_bad), encoding="utf-8")
    ir_mis, _ = _reconcile_table5_and_ir(mm, tamper_dir)
    assert ir_mis > 0, "Expected mismatch when BM25 No-Hint MRR is tampered!"

    # Control 3: tamper Pixel-L1 orig_pct & misses_orig
    ir_bad2 = json.loads((assets_dir / "ir_behavior_diagnostics_v21.json").read_text(encoding="utf-8"))
    ir_bad2["pixel_l1_64x64_baseline"]["orig_pct"] = 99.9
    ir_bad2["pixel_l1_64x64_baseline"]["misses_orig"] = []
    (tamper_dir / "ir_behavior_diagnostics_v21.json").write_text(json.dumps(ir_bad2), encoding="utf-8")
    px_mis, _ = _reconcile_table5_and_ir(mm, tamper_dir)
    assert px_mis >= 2, "Expected mismatch when Pixel-L1 pct/misses tampered!"

    # Control 4: drop gemini-3.1-flash-lite section from Table 1
    t1_orig = (assets_dir / "table1_main_results.tex").read_text(encoding="utf-8")
    idx_g31 = t1_orig.index(r"\multicolumn{12}{l}{\textit{\textbf{Backbone: gemini-3.1-flash-lite")
    idx_g35 = t1_orig.index(r"\multicolumn{12}{l}{\textit{\textbf{Backbone: gemini-3.5-flash-lite")
    (tamper_dir / "table1_main_results.tex").write_text(t1_orig[:idx_g31] + t1_orig[idx_g35:], encoding="utf-8")
    t1_mis, _ = _reconcile_all_4_tables(mm, tamper_dir)
    assert t1_mis > 0, "Expected mismatch when Gemini-3.1 removed from Table 1!"
