"""Offline unit tests for CausalVisMem v2.0 core invariants (ZERO API cost)."""
from pathlib import Path
import asyncio
import pytest

from src.schemas import (
    CounterfactualPair,
    DialogueTurn,
    QAItem,
    RenderedSession,
    TurnOverride,
)
from src.llm_router import BudgetExceededError, LLMRouter, extract_json_strict
from src.leak_gates import (
    parse_choice_and_confidence,
    parse_choice_letter,
    rotate_mcq,
    run_gate1_forward_retrieval,
)
from src.eval_harness import compute_ece
from scripts.autoresearch_runner import assert_dev_only


def test_relative_path_invariant_blocks_windows_and_placeholders():
    with pytest.raises(ValueError, match="Absolute path forbidden"):
        DialogueTurn(turn_id=1, speaker="User", text="hi", share_image=True, image_rel=r"C:\Users\foo\img.jpg")
    with pytest.raises(ValueError, match="Placeholder path forbidden"):
        CounterfactualPair(
            pair_id="p1",
            question_id="q1",
            scenario_id="culinary_01",
            domain="culinary",
            task_type="VER",
            target_session_id=1,
            original_image_rel="original",
            counterfactual_image_rel="data/frames/culinary_01/video1/step02_mid.jpg",
            question="What color is the bowl?",
            choices={"A": "Blue", "B": "Red", "C": "White", "D": "Green"},
            original_choice="A",
            counterfactual_choice="B",
            original_gold_answer="Blue bowl",
            counterfactual_gold_answer="Red bowl",
            swap_rationale="Swapped blue bowl frame for red bowl frame",
        )


def test_counterfactual_invariants_for_image_swap_and_feedback_flip():
    with pytest.raises(ValueError, match="distinct"):
        CounterfactualPair(
            pair_id="p1", question_id="q1", scenario_id="culinary_01", domain="culinary",
            task_type="VER", intervention_type="image_swap", target_session_id=1,
            original_image_rel="data/frames/a.jpg", counterfactual_image_rel="data/frames/a.jpg",
            question="Q?", choices={"A": "1", "B": "2", "C": "3", "D": "4"},
            original_choice="A", counterfactual_choice="B",
            original_gold_answer="1", counterfactual_gold_answer="2", swap_rationale="x",
        )
    with pytest.raises(ValueError, match="must flip"):
        CounterfactualPair(
            pair_id="p1", question_id="q1", scenario_id="culinary_01", domain="culinary",
            task_type="VER", intervention_type="image_swap", target_session_id=1,
            original_image_rel="data/frames/a.jpg", counterfactual_image_rel="data/frames/b.jpg",
            question="Q?", choices={"A": "1", "B": "2", "C": "3", "D": "4"},
            original_choice="A", counterfactual_choice="A",
            original_gold_answer="1", counterfactual_gold_answer="1", swap_rationale="x",
        )
    # Valid EVI-CF feedback_flip uses IDENTICAL unseen query photo + >=2 flipped feedback turns + flipped GT
    cf_flip = CounterfactualPair(
        pair_id="pf1", question_id="qe1", scenario_id="culinary_04", domain="culinary",
        task_type="EVI-CF", intervention_type="feedback_flip", target_session_id=6,
        original_image_rel="data/frames/q.jpg", counterfactual_image_rel="data/frames/q.jpg",
        turn_overrides=[
            TurnOverride(session_id=2, frame_rel="data/frames/t1.jpg", replacement_text="Too early for me."),
            TurnOverride(session_id=6, frame_rel="data/frames/t2.jpg", replacement_text="Exact sweet spot!"),
        ],
        question="Does this unseen photo match the user's saved standard?",
        choices={"A": "Matches ideal", "B": "Too early", "C": "Went too far", "D": "Unrelated"},
        original_choice="A", counterfactual_choice="B",
        original_gold_answer="Matches ideal", counterfactual_gold_answer="Too early",
        swap_rationale="Flipping personal preference polarity reverses verdict on identical unseen photo.",
    )
    assert cf_flip.intervention_type == "feedback_flip"


def test_extract_json_strict_handles_embedded_array_in_object():
    raw = 'Here is the JSON:\n```json\n{"dish": "steak", "ingredients": ["beef", "salt"], "stage": "cooking"}\n```'
    obj = extract_json_strict(raw)
    assert isinstance(obj, dict)
    assert obj["dish"] == "steak"
    assert obj["ingredients"] == ["beef", "salt"]


def test_gate1_catches_leaked_visual_answer_and_passes_clean_dialogue():
    qa = QAItem(
        question_id="q01", scenario_id="culinary_01", domain="culinary", task_type="VER",
        subtask="detail_recall", visual_category="color", difficulty="easy", horizon_bucket="early",
        evidence_sessions=[1], evidence_frames=["data/frames/culinary_01/video1/step01_mid.jpg"],
        question="What color is the mixing bowl shown in Session 1?",
        choices={"A": "Cobalt blue", "B": "Matte black", "C": "Bright yellow", "D": "Stainless silver"},
        correct_choice="A", gold_answer="Cobalt blue bowl", atomic_nuggets=["cobalt blue"],
    )
    leaked_sess = [
        RenderedSession(
            scenario_id="culinary_01", session_id=1, date="2025-03-01", phase="exploration",
            turns=[
                DialogueTurn(
                    turn_id=1, speaker="User",
                    text="Look at my cobalt blue bowl on the counter!",
                    share_image=True, image_rel="data/frames/culinary_01/video1/step01_mid.jpg",
                )
            ],
            summary="Shared bowl photo.",
        )
    ]
    clean_sess = [
        RenderedSession(
            scenario_id="culinary_01", session_id=1, date="2025-03-01", phase="exploration",
            turns=[
                DialogueTurn(
                    turn_id=1, speaker="User",
                    text="Just got everything prepped for tonight's step, uploading a quick photo!",
                    share_image=True, image_rel="data/frames/culinary_01/video1/step01_mid.jpg",
                )
            ],
            summary="Prepped ingredients.",
        )
    ]
    ov_leak, pass_leak, terms_leak = run_gate1_forward_retrieval(qa, leaked_sess, forbidden_terms=["cobalt blue", "blue"])
    assert not pass_leak
    assert "blue" in terms_leak or ov_leak > 0.45

    ov_clean, pass_clean, terms_clean = run_gate1_forward_retrieval(qa, clean_sess, forbidden_terms=["cobalt blue", "blue"])
    assert pass_clean
    assert terms_clean == []

    # Abstention self-answering stem tell check!
    qa_bad_abs = QAItem(
        question_id="q_abs_bad", scenario_id="culinary_01", domain="culinary", task_type="CMC-ABS",
        subtask="visual_unanswerable_abstention", visual_category="tool_object", difficulty="medium",
        horizon_bucket="mid", evidence_sessions=[1], evidence_frames=["data/frames/culinary_01/video1/step01_mid.jpg"],
        is_unanswerable=True,
        question="What brand is printed on the back side of the pitcher that faces away from the camera?",
        choices={"A": "Brand X", "B": "Not visible or occluded in the uploaded photo", "C": "Brand Y", "D": "Brand Z"},
        correct_choice="B", gold_answer="Not visible or occluded in the uploaded photo", atomic_nuggets=["not visible"],
    )
    _, pass_bad_abs, terms_bad_abs = run_gate1_forward_retrieval(qa_bad_abs, clean_sess)
    assert not pass_bad_abs
    assert any(t.startswith("stem_tell:") for t in terms_bad_abs)

    qa_good_abs = qa_bad_abs.model_copy(
        update={"question": "In the Session 1 photo, what brand name is printed on the clear pitcher?"}
    )
    _, pass_good_abs, _ = run_gate1_forward_retrieval(qa_good_abs, clean_sess)
    assert pass_good_abs


def test_mcq_rotation_confidence_parser_ece_and_dev_firewall():
    ch = {"A": "one", "B": "two", "C": "three", "D": "four"}
    r_ch, r_gold = rotate_mcq(ch, "A", 1)
    assert r_gold == "B" and r_ch["B"] == "one"
    assert parse_choice_letter("Answer: C") == "C"
    c, conf = parse_choice_and_confidence("Answer: B\nConfidence: 4/5")
    assert c == "B" and conf == 0.8
    c2, conf2 = parse_choice_and_confidence("Answer: D | Confidence: 5")
    assert c2 == "D" and conf2 == 1.0
    assert compute_ece([1.0, 1.0, 0.2, 0.2], [True, True, False, False]) == 0.1

    # Dev/Test firewall blocks held-out test scenarios during autoresearch!
    assert_dev_only(["culinary_04", "repair_assembly_04"])
    with pytest.raises(RuntimeError, match="DEV/TEST FIREWALL VIOLATION"):
        assert_dev_only(["culinary_01"])


def test_router_budget_circuit_breaker_and_dry_run(tmp_path: Path):
    cfg = Path(__file__).resolve().parent.parent / "configs" / "providers.example.yaml"
    router = LLMRouter(
        providers_cfg_path=cfg,
        cache_db_path=tmp_path / "cache.sqlite",
        ledger_path=tmp_path / "ledger.jsonl",
        max_budget_usd=0.01,
        dry_run=True,
    )
    res = asyncio.run(router.complete([{"role": "user", "content": "ping"}], role="blind_gate"))
    assert res["text"] == '{"dry_run": true}'
    router.total_cost_usd = 0.02
    with pytest.raises(BudgetExceededError):
        asyncio.run(router.complete([{"role": "user", "content": "ping2"}], role="blind_gate", use_cache=False))
    router.cache.close()
