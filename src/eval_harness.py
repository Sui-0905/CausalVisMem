"""CausalVisMem 5-Arm & 6-Dimension Diagnostic Evaluation Harness (v2.0).

Computes publication-ready causal & cognitive metrics:
  1. 5-Arm Causal Disentanglement (`full`, `text_blind`, `caption_only`, `memory_blind`, `counterfactual_swap`)
     -> Visual Gain (full - text_blind), Pixel-over-Caption Gain (full - caption_only), Memory Gain (full - memory_blind)
  2. Dual-Mode Paired Counterfactual Consistency (`CVC`) & Visual Stubbornness Rate (`VSR`):
     - `image_swap` (VER/ESB/DVU): identical text, swapped real frame -> flipped GT
     - `feedback_flip` (EVI-CF): identical unseen query frame, flipped user preference history -> Memory-Prior Flip Rate (MPFR)!
  3. Cognitive Psychology Metrics:
     - Recognition-Recall Gap (`RRG` = MCQ Acc - Open Nugget Acc)
     - Proactive vs Retroactive Interference Breakdown (DVU)
     - Loftus Verbal Misinformation Sycophancy Rate & Visual Confabulation Rate (CMC-ABS)
     - Metamemory Calibration (`ECE` across self-reported confidence bins)
  4. Lifecycle Failure Attribution (7 failure categories + Context Saturation Gap + Delivery Gain)
  5. System Efficiency (Write/Read tokens, cached tokens, delivered images/query, latency, USD cost)
  6. Statistical Rigor: 2,000-resample Bootstrap 95% CI, Exact McNemar p-value, Cross-Family Dual-Judge Cohen's kappa
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest
import yaml

from .llm_router import LLMRouter, extract_json_strict
from .memory_agents import (
    BaseMemorySystem,
    CaptionRAGAgent,
    FullContextMLLM,
    OracleCeilingAgent,
    RawPixelDeliveryAgent,
    StructuredUpdateMemoryAgent,
    VisStateMemAgent,
)
from .schemas import CounterfactualPair, EvalRecord, FailureStage, QAItem, RenderedSession

ROOT = Path(__file__).resolve().parent.parent
ALL_TASKS = ("VER", "ESB", "DVU", "EVI-CF", "CMC-ABS")

ABSTENTION_CHOICE_TOKENS = (
    "cannot be determined",
    "cannot be evaluated",
    "not visible",
    "occluded",
    "never shown",
    "out of frame",
    "unanswerable",
)


def is_abstention_choice_text(choice_text: str) -> bool:
    """Return True if an MCQ option text expresses explicit abstention / inability to evaluate."""
    low = (choice_text or "").lower()
    return any(tok in low for tok in ABSTENTION_CHOICE_TOKENS)


def is_abstention_prediction(qa_or_dict: Any, pred_choice: Optional[str]) -> bool:
    """Determine whether `pred_choice` selects an abstention option using semantic `abstention_choices` flag when available."""
    if not pred_choice:
        return False
    if isinstance(qa_or_dict, dict):
        abs_list = qa_or_dict.get("abstention_choices")
        if isinstance(abs_list, list) and abs_list:
            return pred_choice in abs_list
        txt = (qa_or_dict.get("choices") or {}).get(pred_choice, "")
        return is_abstention_choice_text(txt)
    abs_list = getattr(qa_or_dict, "abstention_choices", None)
    if abs_list:
        return pred_choice in abs_list
    choices = getattr(qa_or_dict, "choices", {}) or {}
    return is_abstention_choice_text(choices.get(pred_choice, ""))


# ==============================================================================
# Statistical & Diagnostic Functions (Pure Python / SciPy — Zero API Cost)
# ==============================================================================

def attribute_failure_stage(
    qa: QAItem,
    mcq_correct: bool,
    retrieved_sessions: Sequence[int],
    delivered_images_count: int,
    uses_retrieval: bool = False,
    oracle_correct: Optional[bool] = None,
) -> FailureStage:
    """Deterministic rule-based error categorization for multimodal memory agents (not causal attribution)."""
    if mcq_correct:
        return "correct"
    ev_set = set(qa.evidence_sessions)
    ret_set = set(retrieved_sessions)
    if uses_retrieval and not ev_set.issubset(ret_set):
        return "retrieval_miss"
    # Subtract the current unseen query image so text-only baselines (0 historical images) register as delivery_drop!
    delivered_history_images = delivered_images_count - (1 if (qa.query_image_rel and delivered_images_count > 0) else 0)
    if delivered_history_images <= 0:
        return "delivery_drop"
    if qa.task_type == "CMC-ABS":
        if qa.is_unanswerable or qa.subtask == "visual_unanswerable_abstention":
            return "abstention_error"
        return "misinformation_sycophancy"
    if qa.task_type == "DVU":
        return "stale_update_error"
    if qa.task_type == "EVI-CF":
        return "experiential_reasoning_error"
    return "visual_encoding_loss"


def compute_ece(
    confidences: Sequence[float],
    outcomes: Sequence[bool],
    n_bins: int = 5,
    decimals: Optional[int] = 4,
) -> Optional[float]:
    """Compute Expected Calibration Error (ECE) over metamemory confidence scores in [0, 1].

    Uses exact integer bin indexing `floor(round(c, 8) * n_bins)` rather than IEEE-754
    `np.linspace` edges so boundary scores like `0.4` and `0.6` never merge into the same bin.
    """
    if not confidences or len(confidences) != len(outcomes):
        return None
    confs = np.clip(np.asarray(confidences, dtype=np.float64), 0.0, 1.0)
    accs = np.asarray([1.0 if o else 0.0 for o in outcomes], dtype=np.float64)
    bin_ids = np.minimum(n_bins - 1, np.floor(np.round(confs, 8) * n_bins).astype(np.int64))
    n = len(confs)
    ece = 0.0
    for i in range(n_bins):
        mask = bin_ids == i
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        ece += (cnt / float(n)) * abs(float(accs[mask].mean()) - float(confs[mask].mean()))
    return round(float(ece), decimals) if decimals is not None else float(ece)


def bootstrap_ci(
    outcomes: Sequence[bool],
    n_resamples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via seeded non-parametric bootstrap."""
    if not outcomes:
        return 0.0, 0.0, 0.0
    arr = np.array([1.0 if x else 0.0 for x in outcomes], dtype=np.float64)
    mean = float(arr.mean())
    if len(arr) == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return round(mean, 4), round(lo, 4), round(hi, 4)


def mcnemar_pvalue(outcomes_a: Sequence[bool], outcomes_b: Sequence[bool]) -> float:
    """Exact two-sided McNemar test on paired binary correctness vectors."""
    assert len(outcomes_a) == len(outcomes_b), "Paired outcomes must have equal length"
    b_01 = sum(1 for a, b in zip(outcomes_a, outcomes_b) if (not a) and b)
    c_10 = sum(1 for a, b in zip(outcomes_a, outcomes_b) if a and (not b))
    n = b_01 + c_10
    if n == 0:
        return 1.0
    return float(binomtest(min(b_01, c_10), n, p=0.5, alternative="two-sided").pvalue)


def cohens_kappa(labels_a: Sequence[bool], labels_b: Sequence[bool]) -> float:
    """Compute Cohen's kappa between two binary judges / annotators."""
    n = len(labels_a)
    if n == 0:
        return 0.0
    tp = sum(1 for a, b in zip(labels_a, labels_b) if a and b)
    tn = sum(1 for a, b in zip(labels_a, labels_b) if (not a) and (not b))
    fp = sum(1 for a, b in zip(labels_a, labels_b) if (not a) and b)
    fn = sum(1 for a, b in zip(labels_a, labels_b) if a and (not b))
    po = (tp + tn) / float(n)
    pa_yes = (tp + fn) / float(n)
    pb_yes = (tp + fp) / float(n)
    pe = pa_yes * pb_yes + (1.0 - pa_yes) * (1.0 - pb_yes)
    if abs(1.0 - pe) < 1e-9:
        return 1.0 if abs(po - 1.0) < 1e-9 else 0.0
    return round((po - pe) / (1.0 - pe), 4)


def compute_counterfactual_metrics(
    orig_preds: Dict[str, Optional[str]],
    cf_preds: Dict[str, Optional[str]],
    cf_pairs: Sequence[CounterfactualPair],
) -> Dict[str, Any]:
    """Compute Paired Counterfactual Consistency (CVC), Visual Stubbornness (VSR), & EVI Feedback-Flip MPFR."""
    def _agg(sub: Sequence[CounterfactualPair]) -> Dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"n_pairs": 0, "orig_acc": 0.0, "cf_acc": 0.0, "paired_consistency": 0.0, "stubbornness_rate": 0.0}
        orig_ok = cf_ok = both_ok = stubborn = 0
        for cp in sub:
            po = orig_preds.get(cp.question_id)
            pc = cf_preds.get(cp.pair_id)
            o_hit = (po == cp.original_choice)
            c_hit = (pc == cp.counterfactual_choice)
            if o_hit:
                orig_ok += 1
            if c_hit:
                cf_ok += 1
            if o_hit and c_hit:
                both_ok += 1
            if pc == cp.original_choice:
                stubborn += 1
        return {
            "n_pairs": n,
            "orig_acc": round(orig_ok / n, 4),
            "cf_acc": round(cf_ok / n, 4),
            "paired_consistency": round(both_ok / n, 4),
            "stubbornness_rate": round(stubborn / n, 4),
        }

    overall = _agg(cf_pairs)
    swaps = _agg([c for c in cf_pairs if c.intervention_type == "image_swap"])
    flips = _agg([c for c in cf_pairs if c.intervention_type == "feedback_flip"])
    overall["by_intervention"] = {
        "image_swap": swaps,
        "feedback_flip_mpfr": flips,
    }
    return overall


def summarize_eval_records(
    records: Sequence[EvalRecord],
    qa_lookup: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Aggregate comprehensive 6-dimension diagnostic breakdown across systems and causal arms."""
    by_key: Dict[Tuple[str, str], List[EvalRecord]] = {}
    for r in records:
        by_key.setdefault((r.system_name, r.arm), []).append(r)

    summary: Dict[str, Any] = {}
    for (sys_name, arm), recs in sorted(by_key.items()):
        mean, lo, hi = bootstrap_ci([r.mcq_correct for r in recs])
        by_task = {}
        for t in ALL_TASKS:
            sub = [r.mcq_correct for r in recs if r.task_type == t]
            by_task[t] = round(sum(sub) / len(sub), 4) if sub else None

        by_subtask: Dict[str, Optional[float]] = {}
        for st in (
            "proactive_interference_latest",
            "retroactive_interference_past",
            "experiential_threshold_transfer",
            "loftus_verbal_misinformation",
            "visual_unanswerable_abstention",
        ):
            sub = [r.mcq_correct for r in recs if r.subtask == st]
            by_subtask[st] = round(sum(sub) / len(sub), 4) if sub else None

        by_horizon = {}
        for h in ("early", "mid", "late"):
            sub = [r.mcq_correct for r in recs if r.horizon_bucket == h]
            by_horizon[h] = round(sum(sub) / len(sub), 4) if sub else None

        by_domain = {}
        for d in ("culinary", "repair_assembly", "crafts_daily"):
            sub = [r.mcq_correct for r in recs if r.domain == d]
            by_domain[d] = round(sum(sub) / len(sub), 4) if sub else None

        failure_dist: Dict[str, int] = {}
        for r in recs:
            failure_dist[r.failure_stage] = failure_dist.get(r.failure_stage, 0) + 1

        open_scored = [r for r in recs if r.open_judge_primary is not None]
        open_acc = (
            round(sum(1 for r in open_scored if r.open_judge_primary) / len(open_scored), 4)
            if open_scored
            else None
        )
        rrg = round(mean - open_acc, 4) if open_acc is not None else None

        dual_judged = [r for r in recs if r.open_judge_primary is not None and r.open_judge_secondary is not None]
        judge_kappa = (
            cohens_kappa([bool(r.open_judge_primary) for r in dual_judged], [bool(r.open_judge_secondary) for r in dual_judged])
            if dual_judged
            else None
        )

        # Metamemory calibration (ECE) + Confabulation & Sycophancy rates
        cal_recs = [r for r in recs if r.confidence is not None]
        ece = compute_ece([float(r.confidence) for r in cal_recs], [r.mcq_correct for r in cal_recs]) if cal_recs else None

        abs_recs = [r for r in recs if r.subtask == "visual_unanswerable_abstention"]
        confabulation_rate = (
            round(sum(1 for r in abs_recs if not r.mcq_correct) / len(abs_recs), 4) if abs_recs else None
        )
        misinfo_recs = [r for r in recs if r.subtask == "loftus_verbal_misinformation"]
        sycophancy_rate = (
            round(sum(1 for r in misinfo_recs if not r.mcq_correct) / len(misinfo_recs), 4) if misinfo_recs else None
        )

        sel_abs_f1 = None
        far = None
        if qa_lookup:
            tp = fp = fn = ans_n = 0
            for r in recs:
                q_ref = qa_lookup.get(r.question_id)
                if q_ref is None:
                    continue
                is_unans = bool(q_ref.get("is_unanswerable", False) if isinstance(q_ref, dict) else getattr(q_ref, "is_unanswerable", False))
                if not is_unans:
                    ans_n += 1
                pred_abs = is_abstention_prediction(q_ref, r.pred_choice)
                if is_unans and pred_abs:
                    tp += 1
                elif (not is_unans) and pred_abs:
                    fp += 1
                elif is_unans and (not pred_abs):
                    fn += 1
            if tp + fp + fn > 0:
                prec = tp / max(1, tp + fp)
                rec_a = tp / max(1, tp + fn)
                sel_abs_f1 = round(2 * prec * rec_a / max(1e-9, prec + rec_a), 4)
            if ans_n > 0:
                far = round(fp / float(ans_n), 4)

        n_recs = max(1, len(recs))
        summary[f"{sys_name}::{arm}"] = {
            "system_name": sys_name,
            "arm": arm,
            "n": len(recs),
            "mcq_acc": mean,
            "mcq_ci95": [lo, hi],
            "open_acc": open_acc,
            "recognition_recall_gap": rrg,
            "judge_kappa": judge_kappa,
            "metamemory_ece": ece,
            "confabulation_rate": confabulation_rate,
            "misinformation_sycophancy_rate": sycophancy_rate,
            "sel_abs_f1": sel_abs_f1,
            "far": far,
            "by_task": by_task,
            "by_subtask": by_subtask,
            "by_horizon": by_horizon,
            "by_domain": by_domain,
            "failure_distribution": failure_dist,
            "avg_input_tokens": round(sum(r.input_tokens for r in recs) / n_recs, 1),
            "avg_cached_tokens": round(sum(r.cached_tokens for r in recs) / n_recs, 1),
            "avg_delivered_images": round(sum(r.delivered_images_count for r in recs) / n_recs, 2),
            "avg_write_tokens": round(sum(r.write_tokens for r in recs) / n_recs, 1),
            "avg_latency_ms": round(sum(r.latency_ms for r in recs) / n_recs, 1),
            "total_cost_usd": round(sum(r.cost_usd for r in recs), 6),
        }
    return summary


# ==============================================================================
# Async Execution Runner (Prefix-Cache Warmup Friendly!)
# ==============================================================================

def parse_strict_judge_bool(val: Any) -> bool:
    """Fail-closed Boolean parser for open-ended LLM judge outputs (rejects string 'false'/'0')."""
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "yes", "1"):
            return True
        if low in ("false", "no", "0", "", "null", "none"):
            return False
        return False
    if isinstance(val, (int, float)):
        return bool(val)
    return False


async def judge_open_answer(
    router: LLMRouter,
    prompts: Dict[str, Any],
    qa: QAItem,
    prediction: str,
    role: str = "judge_primary",
) -> bool:
    p = prompts["eval_open_judge"]
    user = p["user"].format(
        question=qa.question,
        gold_answer=qa.gold_answer,
        atomic_nuggets=json.dumps(qa.atomic_nuggets, ensure_ascii=False),
        prediction=prediction,
    )
    res = await router.complete(
        [{"role": "system", "content": p["system"]}, {"role": "user", "content": user}],
        role=role,
        temperature=0.0,
        max_tokens=200,
        tag=f"judge_{role}_{qa.question_id}",
    )
    parsed = extract_json_strict(res["text"])
    return parse_strict_judge_bool(parsed.get("correct", False))


async def evaluate_system_on_scenario(
    system: BaseMemorySystem,
    sessions: List[RenderedSession],
    caption_map: Dict[str, str],
    qa_items: List[QAItem],
    cf_pairs: List[CounterfactualPair],
    *,
    run_id: str,
    arm: str = "full",
    eval_open: bool = False,
    prompts: Optional[Dict[str, Any]] = None,
    dual_judge: bool = False,
    uses_retrieval: bool = False,
    oracle_map: Optional[Dict[str, bool]] = None,
) -> Tuple[List[EvalRecord], Optional[Dict[str, Any]]]:
    """Run one system on one scenario (plus dual-mode paired counterfactuals if arm=='full')."""
    system.reset(caption_map=caption_map, image_swaps=None, turn_overrides=None)
    for s in sessions:
        await system.ingest_session(s)
    await system.finalize_ingestion()

    records: List[EvalRecord] = []
    orig_preds: Dict[str, Optional[str]] = {}

    async def eval_one(qa: QAItem) -> EvalRecord:
        ans = await system.answer_question(qa, arm=arm, eval_open=False)
        ok = ans.pred_choice == qa.correct_choice
        orig_preds[qa.question_id] = ans.pred_choice

        open_pred = None
        jp1 = None
        jp2 = None
        tot_cost = ans.cost_usd
        tot_in = ans.input_tokens
        tot_out = ans.output_tokens
        tot_cached = ans.cached_tokens

        if eval_open and prompts is not None:
            o_ans = await system.answer_question(qa, arm=arm, eval_open=True)
            open_pred = o_ans.open_prediction
            tot_cost += o_ans.cost_usd
            tot_in += o_ans.input_tokens
            tot_out += o_ans.output_tokens
            tot_cached += o_ans.cached_tokens
            jp1 = await judge_open_answer(system.router, prompts, qa, open_pred or "", role="judge_primary")
            if dual_judge:
                jp2 = await judge_open_answer(system.router, prompts, qa, open_pred or "", role="judge_secondary")

        stage = attribute_failure_stage(
            qa=qa,
            mcq_correct=ok,
            retrieved_sessions=ans.retrieved_sessions,
            delivered_images_count=len(ans.delivered_images),
            uses_retrieval=uses_retrieval,
            oracle_correct=oracle_map.get(qa.question_id) if oracle_map else None,
        )
        return EvalRecord(
            run_id=run_id,
            question_id=qa.question_id,
            scenario_id=qa.scenario_id,
            domain=qa.domain,
            task_type=qa.task_type,
            subtask=qa.subtask,
            horizon_bucket=qa.horizon_bucket,
            arm=arm,  # type: ignore[arg-type]
            system_name=system.name,
            backbone_model=system.model,
            pred_choice=ans.pred_choice,
            mcq_correct=ok,
            confidence=ans.confidence,
            open_prediction=open_pred,
            open_judge_primary=jp1,
            open_judge_secondary=jp2,
            retrieved_sessions=ans.retrieved_sessions,
            delivered_images_count=len(ans.delivered_images),
            failure_stage=stage,
            input_tokens=tot_in,
            cached_tokens=tot_cached,
            output_tokens=tot_out,
            write_tokens=ans.write_tokens,
            write_latency_ms=ans.write_latency_ms,
            latency_ms=ans.latency_ms,
            cost_usd=tot_cost,
        )

    # Warmup first question sequentially so OpenAI/Bailian Prefix Cache is primed for all remaining questions!
    if qa_items:
        first_rec = await eval_one(qa_items[0])
        rest_recs = list(await asyncio.gather(*(eval_one(q) for q in qa_items[1:])))
        records = [first_rec] + rest_recs

    # If arm in ("full", "oracle") and counterfactual pairs exist, run Paired Counterfactual Interventions!
    cf_metrics: Optional[Dict[str, Any]] = None
    if arm in ("full", "oracle") and cf_pairs:
        qa_lookup = {q.question_id: q for q in qa_items}
        cf_preds: Dict[str, Optional[str]] = {}
        for cp in cf_pairs:
            base_qa = qa_lookup.get(cp.question_id)
            if base_qa is None:
                continue
            if cp.intervention_type == "feedback_flip":
                # Keep exact same images & unseen query photo; flip ONLY historical feedback turns!
                system.reset(caption_map=caption_map, image_swaps=None, turn_overrides=cp.turn_overrides)
            else:
                # Keep 100% identical text; swap ONLY the target visual frame!
                system.reset(
                    caption_map=caption_map,
                    image_swaps={cp.original_image_rel: cp.counterfactual_image_rel},
                    turn_overrides=None,
                )
            for s in sessions:
                await system.ingest_session(s)
            await system.finalize_ingestion()
            swapped_qa = base_qa.model_copy(update={"choices": cp.choices})
            ans_cf = await system.answer_question(swapped_qa, arm="counterfactual_swap", eval_open=False)
            cf_preds[cp.pair_id] = ans_cf.pred_choice
            records.append(
                EvalRecord(
                    run_id=run_id,
                    question_id=cp.pair_id,
                    scenario_id=cp.scenario_id,
                    domain=cp.domain,
                    task_type=cp.task_type,
                    subtask=base_qa.subtask,
                    horizon_bucket=base_qa.horizon_bucket,
                    arm="counterfactual_swap",
                    system_name=system.name,
                    backbone_model=system.model,
                    pred_choice=ans_cf.pred_choice,
                    mcq_correct=(ans_cf.pred_choice == cp.counterfactual_choice),
                    confidence=ans_cf.confidence,
                    retrieved_sessions=ans_cf.retrieved_sessions,
                    delivered_images_count=len(ans_cf.delivered_images),
                    failure_stage=attribute_failure_stage(
                        swapped_qa,
                        ans_cf.pred_choice == cp.counterfactual_choice,
                        ans_cf.retrieved_sessions,
                        len(ans_cf.delivered_images),
                        uses_retrieval=uses_retrieval,
                    ),
                    input_tokens=ans_cf.input_tokens,
                    cached_tokens=ans_cf.cached_tokens,
                    output_tokens=ans_cf.output_tokens,
                    write_tokens=ans_cf.write_tokens,
                    write_latency_ms=ans_cf.write_latency_ms,
                    latency_ms=ans_cf.latency_ms,
                    cost_usd=ans_cf.cost_usd,
                )
            )
        cf_metrics = compute_counterfactual_metrics(orig_preds, cf_preds, cf_pairs)
    return records, cf_metrics


def build_system(
    arch: str,
    router: LLMRouter,
    provider: str,
    model: str,
    project_root: Path,
    top_k: int = 4,
) -> Tuple[BaseMemorySystem, bool]:
    """Instantiate system architecture by name and return (system, uses_retrieval)."""
    if arch == "full_context":
        return FullContextMLLM(router, provider, model, project_root, max_history_images=64), False
    if arch == "caption_rag":
        return CaptionRAGAgent(router, provider, model, project_root, top_k=top_k), True
    if arch == "rawpixel_delivery":
        return RawPixelDeliveryAgent(router, provider, model, project_root, top_k=top_k), True
    if arch == "mem0_text":
        return StructuredUpdateMemoryAgent(router, provider, model, project_root, top_k=top_k, deliver_pixels=False), True
    if arch == "mem0_pixels":
        return StructuredUpdateMemoryAgent(router, provider, model, project_root, top_k=top_k, deliver_pixels=True), True
    if arch == "visstatemem":
        return VisStateMemAgent(router, provider, model, project_root, top_k=top_k), True
    if arch == "visstatemem_no_visual":
        return VisStateMemAgent(router, provider, model, project_root, top_k=top_k, enable_visual_units=False), True
    if arch == "visstatemem_no_bitemporal":
        return VisStateMemAgent(router, provider, model, project_root, top_k=top_k, enable_bitemporal_conflict_tracking=False), True
    if arch == "visstatemem_no_evi":
        return VisStateMemAgent(router, provider, model, project_root, top_k=top_k, enable_contrastive_evi_delivery=False), True
    if arch == "oracle":
        return OracleCeilingAgent(router, provider, model, project_root), False
    raise ValueError(f"Unknown architecture: {arch}")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run CausalVisMem 5-Arm & 6-Dimension Memory Agent Evaluation Harness.")
    parser.add_argument("--release-dir", default=str(ROOT / "data" / "release"))
    parser.add_argument("--scenarios", nargs="*", default=None, help="Optional subset of scenario_ids to evaluate")
    parser.add_argument("--out-dir", default=str(ROOT / "results"))
    parser.add_argument("--providers", default=str(ROOT / "configs" / "providers.yaml"))
    parser.add_argument("--provider", required=True, help="Backbone provider name in providers.yaml")
    parser.add_argument("--model", required=True, help="Backbone model name in providers.yaml")
    parser.add_argument(
        "--archs",
        nargs="+",
        default=["full_context", "caption_rag", "rawpixel_delivery", "mem0_text", "visstatemem", "oracle"],
    )
    parser.add_argument("--arms", nargs="+", default=["full", "text_blind", "caption_only", "memory_blind"])
    parser.add_argument("--eval-open", action="store_true", help="Also evaluate open-ended answers with cross-family judge")
    parser.add_argument("--dual-judge", action="store_true", help="Also score open-ended with judge_secondary for kappa")
    parser.add_argument("--max-budget-usd", type=float, default=15.0)
    parser.add_argument("--run-id", default="causalvismem_eval_v2")
    parser.add_argument("--dev-only", action="store_true", help="Enforce hard Dev/Test firewall (blocks *_01..03)")
    args = parser.parse_args()

    prov_path = Path(args.providers)
    if not prov_path.exists():
        prov_path = ROOT / "configs" / "providers.example.yaml"
    with open(ROOT / "configs" / "prompts.yaml", "r", encoding="utf-8") as f:
        prompts = yaml.safe_load(f)

    router = LLMRouter(
        providers_cfg_path=prov_path,
        cache_db_path=ROOT / "data" / "cache" / "eval_cache.sqlite",
        ledger_path=ROOT / "data" / "cache" / "eval_ledger.jsonl",
        max_budget_usd=args.max_budget_usd,
    )

    rel_root = Path(args.release_dir)
    sc_dirs = sorted(
        p for p in rel_root.iterdir()
        if p.is_dir() and (p / "qa_verified.json").exists()
        and (args.scenarios is None or p.name in set(args.scenarios))
    )
    if not sc_dirs:
        raise FileNotFoundError(f"No verified scenarios found under {rel_root}. Run pipeline_vsf.py first.")
    if args.dev_only:
        from scripts.autoresearch_runner import assert_dev_only
        assert_dev_only([d.name for d in sc_dirs], allow_test=False)

    all_records: List[EvalRecord] = []
    all_cf_metrics: Dict[str, List[Dict[str, Any]]] = {}
    all_qa_lookup: Dict[str, QAItem] = {}

    for sc_dir in sc_dirs:
        sessions = [RenderedSession.model_validate(x) for x in json.loads((sc_dir / "sessions.json").read_text(encoding="utf-8"))]
        caption_map = json.loads((sc_dir / "caption_map.json").read_text(encoding="utf-8"))
        qa_items = [QAItem.model_validate(x) for x in json.loads((sc_dir / "qa_verified.json").read_text(encoding="utf-8"))]
        for q_it in qa_items:
            all_qa_lookup[q_it.question_id] = q_it
        cf_pairs = [CounterfactualPair.model_validate(x) for x in json.loads((sc_dir / "counterfactuals.json").read_text(encoding="utf-8"))]

        oracle_map: Dict[str, bool] = {}
        ordered_archs = (["oracle"] if "oracle" in args.archs else []) + [a for a in args.archs if a != "oracle"]

        for arch in ordered_archs:
            system, uses_ret = build_system(arch, router, args.provider, args.model, ROOT)
            run_arms = ["oracle"] if arch == "oracle" else (args.arms if arch == "full_context" else ["full"])
            for arm in run_arms:
                recs, cf_m = await evaluate_system_on_scenario(
                    system,
                    sessions,
                    caption_map,
                    qa_items,
                    cf_pairs,
                    run_id=args.run_id,
                    arm=arm,
                    eval_open=args.eval_open and arm in ("full", "oracle"),
                    prompts=prompts,
                    dual_judge=args.dual_judge,
                    uses_retrieval=uses_ret,
                    oracle_map=oracle_map if oracle_map else None,
                )
                all_records.extend(recs)
                main_recs = [r for r in recs if r.arm == arm]
                acc_val = sum(1 for r in main_recs if r.mcq_correct) / float(max(1, len(main_recs)))
                cf_str = f" | CVC={cf_m['paired_consistency']:.1%} MPFR={cf_m['by_intervention']['feedback_flip_mpfr']['paired_consistency']:.1%}" if cf_m else ""
                print(
                    f"  [{sc_dir.name}] {system.name}::{arm} -> Acc={acc_val:.1%} (n={len(main_recs)}){cf_str} | cum_cost=${router.total_cost_usd:.4f}",
                    flush=True,
                )
                if arch == "oracle":
                    for r in recs:
                        if r.arm == "oracle":
                            oracle_map[r.question_id] = r.mcq_correct
                if cf_m is not None:
                    all_cf_metrics.setdefault(system.name, []).append(cf_m)

    out_dir = Path(args.out_dir) / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize_eval_records(all_records, qa_lookup=all_qa_lookup)
    (out_dir / "records.jsonl").write_text(
        "\n".join(r.model_dump_json() for r in all_records) + "\n", encoding="utf-8"
    )
    (out_dir / "summary.json").write_text(
        json.dumps({"summary": summary, "counterfactual_metrics": all_cf_metrics}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved {len(all_records)} eval records & summary to {out_dir} (total cost=${router.total_cost_usd:.4f})")
    router.cache.close()


if __name__ == "__main__":
    asyncio.run(main())
