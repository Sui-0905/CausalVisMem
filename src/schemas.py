"""Strict Pydantic v2 data schemas for CausalVisMem (v2.0).

Core invariants enforced at schema level:
1. ALL image/video paths MUST be POSIX-style relative paths (never Windows absolute paths or placeholders).
2. Ground-truth visual facts are partitioned into `public_context`, `hidden_visual_facts`, and
   `absent_or_occluded_aspect` BEFORE dialogue rendering (Visual-State-First paradigm).
3. Supports 5 cognitively grounded task families:
   - VER      : Visual Episodic Recall
   - ESB      : Episodic-Semantic Cross-Modal Binding
   - DVU      : Dynamic Visual State Update (Proactive & Retroactive Interference)
   - EVI-CF   : Counterfactual Experiential Visual Induction (Unseen-Frame Threshold Transfer)
   - CMC-ABS  : Cross-Modal Authority Conflict (Loftus Misinformation) & Visual Abstention
4. Supports 5 causal evaluation arms (`full`, `text_blind`, `caption_only`, `memory_blind`,
   `counterfactual_swap`) plus `oracle`.
5. Every CounterfactualPair enforces flipped ground truth, supporting BOTH:
   - `image_swap`    (identical text, swapped real frame from same procedure)
   - `feedback_flip` (identical unseen query frame, flipped historical user-preference feedback!)
"""
from __future__ import annotations

import re
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator


DomainType = Literal["culinary", "repair_assembly", "crafts_daily"]
TaskType = Literal["VER", "ESB", "DVU", "EVI-CF", "CMC-ABS"]
SubtaskType = Literal[
    "detail_recall",
    "cross_session_rule_binding",
    "proactive_interference_latest",
    "retroactive_interference_past",
    "experiential_threshold_transfer",
    "loftus_verbal_misinformation",
    "visual_unanswerable_abstention",
]
PhaseType = Literal["exploration", "practice", "mastery"]
ChoiceLetter = Literal["A", "B", "C", "D"]
VisualCategory = Literal["color", "count", "spatial", "tool_object", "physical_state", "action_stage"]
ArmType = Literal["full", "text_blind", "caption_only", "memory_blind", "counterfactual_swap", "oracle"]
InterventionType = Literal["image_swap", "feedback_flip"]
FailureStage = Literal[
    "correct",
    "retrieval_miss",
    "delivery_drop",
    "stale_update_error",
    "visual_encoding_loss",
    "experiential_reasoning_error",
    "misinformation_sycophancy",
    "abstention_error",
]


def _validate_relative_posix_path(v: str) -> str:
    if not v or not isinstance(v, str):
        raise ValueError("Path must be a non-empty string")
    if re.match(r"^[A-Za-z]:[\\/]", v) or v.startswith("/") or v.startswith("\\"):
        raise ValueError(f"Absolute path forbidden (must be relative POSIX path): {v}")
    if v.lower() in ("original", "placeholder", "none", "null"):
        raise ValueError(f"Placeholder path forbidden: {v}")
    return v.replace("\\", "/")


# ============================================================
# Step 1: Video Manifest & Visual-State-First Ground Truth
# ============================================================

class StepSegment(BaseModel):
    step_idx: int
    label: str
    start_sec: float
    end_sec: float
    keyframe_rels: List[str] = Field(default_factory=list)

    @field_validator("keyframe_rels")
    @classmethod
    def check_rel_paths(cls, vals: List[str]) -> List[str]:
        return [_validate_relative_posix_path(p) for p in vals]


class VideoSource(BaseModel):
    video_slot: Literal["video1", "video2", "video3"]
    dataset: Literal["youcook2", "coin"]
    video_id: str
    domain: DomainType
    task_class: str
    duration_sec: float
    local_video_rel: str
    steps: List[StepSegment]

    @field_validator("local_video_rel")
    @classmethod
    def check_video_rel(cls, v: str) -> str:
        return _validate_relative_posix_path(v)


class HiddenVisualFact(BaseModel):
    fact_id: str
    category: VisualCategory
    attribute: str               # e.g., "pan_material", "ingredient_count", "browning_level"
    value: str                   # e.g., "cast iron skillet", "3 slices", "pale undercooked"
    forbidden_terms: List[str]   # Negative-constraint terms forbidden from dialogue text!
    frame_rel: str

    @field_validator("frame_rel")
    @classmethod
    def check_frame_rel(cls, v: str) -> str:
        return _validate_relative_posix_path(v)


class FrameVisualState(BaseModel):
    frame_rel: str
    video_slot: Literal["video1", "video2", "video3"]
    step_idx: int
    step_label: str
    progress_stage: Literal["early_incomplete", "early_probe", "mid_progress", "target_probe", "target_complete"]
    visual_clarity_ok: bool = True           # Stage 0.5 filter: False for talking heads / title cards / blurry frames
    clarity_reason: str = ""
    public_context: str                      # Safe high-level topic allowed in log text
    minimal_caption: str                     # Coarse fallback caption (official Arm-3 captions come from captioner)
    hidden_visual_facts: List[HiddenVisualFact]
    absent_or_occluded_aspect: str = ""      # Plausible visual detail genuinely NOT visible in this frame (for CMC-ABS!)

    @field_validator("frame_rel")
    @classmethod
    def check_frame_rel(cls, v: str) -> str:
        return _validate_relative_posix_path(v)


# ============================================================
# Step 2: Seeded State-Transition Graph & Session Manifest
# ============================================================

class Persona(BaseModel):
    name: str
    role: Literal["user", "assistant", "learner", "mentor"]
    age: int = 26
    occupation: str = "Hands-on practitioner"
    skill_level: Literal["novice", "intermediate", "expert"] = "novice"
    goal: str = "Track multi-session physical projects with a visual memory assistant"
    personality: List[str] = Field(default_factory=list)
    preferences_or_rules: List[str] = Field(default_factory=list)   # Used in ESB (Episodic-Semantic Binding)


class StateAssertion(BaseModel):
    """Ground-truth state with explicit bi-temporal validity interval."""
    state_id: str
    entity: str
    value: str
    evidence_frame_rel: str
    valid_from_session: int
    valid_to_session: Optional[int] = None   # None = still valid at end of timeline
    supersedes_state_id: Optional[str] = None
    user_feedback: Optional[Literal["too_early_fail", "too_late_fail", "ideal_target", "neutral"]] = None

    @field_validator("evidence_frame_rel")
    @classmethod
    def check_frame_rel(cls, v: str) -> str:
        return _validate_relative_posix_path(v)


class SessionManifest(BaseModel):
    session_id: int = Field(ge=1, le=30)
    date: str                                # YYYY-MM-DD
    day_offset: int
    phase: PhaseType
    active_video_slots: List[Literal["video1", "video2", "video3"]]
    topic: str
    planted_frames: List[str]                # Exact relative paths assigned to this session (no random fallback!)
    planted_state_ids: List[str]             # StateAssertions planted in this session
    forbidden_dialogue_terms: List[str]      # Union of hidden_visual_facts.forbidden_terms for planted_frames

    @field_validator("planted_frames")
    @classmethod
    def check_frames(cls, vals: List[str]) -> List[str]:
        return [_validate_relative_posix_path(p) for p in vals]


# ============================================================
# Step 3: Rendered Multimodal User-Assistant Working Log
# ============================================================

class DialogueTurn(BaseModel):
    turn_id: int
    speaker: str
    text: str
    share_image: bool = False
    image_rel: Optional[str] = None

    @model_validator(mode="after")
    def check_image_consistency(self) -> "DialogueTurn":
        if self.share_image:
            if not self.image_rel:
                raise ValueError("share_image=True requires non-empty image_rel")
            self.image_rel = _validate_relative_posix_path(self.image_rel)
        else:
            self.image_rel = None
        return self


class RenderedSession(BaseModel):
    scenario_id: str
    session_id: int
    date: str
    phase: PhaseType
    turns: List[DialogueTurn]
    summary: str


# ============================================================
# Step 4 & 5: Mirrored QA, Counterfactual Interventions & 4-Gate Audits
# ============================================================

class GateAudit(BaseModel):
    gate1_lexical_overlap: float             # Fraction of hidden answer tokens leaked in full text
    gate1_passed: bool
    gate2_blind_hits: int                    # Out of 4 MCQ rotations without images (-1 if skipped)
    gate2_rotations: int = 4
    gate2_passed: Optional[bool] = None
    gate3_caption_hits: int                  # Out of 4 MCQ rotations with official captions only (-1 if skipped)
    gate3_caption_bypass_passed: bool
    gate3_oracle_passed: bool
    gate4_prior_hits: int = -1               # Out of 4 MCQ rotations with ZERO history (-1 if skipped)
    gate4_prior_passed: Optional[bool] = None
    overall_passed: bool


class QAItem(BaseModel):
    question_id: str
    scenario_id: str
    domain: DomainType
    task_type: TaskType                      # VER / ESB / DVU / EVI-CF / CMC-ABS
    subtask: Optional[SubtaskType] = None
    visual_category: VisualCategory
    difficulty: Literal["easy", "medium", "hard"]
    horizon_bucket: Literal["early", "mid", "late"]
    evidence_sessions: List[int]             # Supports multi-session / multi-episode evidence!
    evidence_frames: List[str]
    query_image_rel: Optional[str] = None    # For EVI-CF: brand-new unseen test frame to diagnose!
    is_unanswerable: bool = False            # True for CMC-ABS abstention probes
    # Mirrored dual format (Recognition MCQ + Free-Recall Open)
    question: str
    choices: Dict[ChoiceLetter, str]
    correct_choice: ChoiceLetter
    abstention_choices: List[ChoiceLetter] = Field(default_factory=list)
    gold_answer: str
    atomic_nuggets: List[str] = Field(min_length=1)
    # Audit status
    gate_audit: Optional[GateAudit] = None

    @field_validator("evidence_frames")
    @classmethod
    def check_ev_frames(cls, vals: List[str]) -> List[str]:
        return [_validate_relative_posix_path(p) for p in vals]

    @field_validator("query_image_rel")
    @classmethod
    def check_query_img(cls, v: Optional[str]) -> Optional[str]:
        return _validate_relative_posix_path(v) if v is not None else None


class TurnOverride(BaseModel):
    """Targeted historical turn replacement used for EVI-CF feedback-flip counterfactual worlds."""
    session_id: int
    frame_rel: str
    replacement_text: str

    @field_validator("frame_rel")
    @classmethod
    def check_frame_rel(cls, v: str) -> str:
        return _validate_relative_posix_path(v)


class CounterfactualPair(BaseModel):
    """Causal Counterfactual Intervention with strictly FLIPPED ground truth.

    Two supported causal intervention modes:
      - `image_swap`    : identical text, swapped real frame in memory (`original_image_rel != counterfactual_image_rel`)
      - `feedback_flip` : identical unseen query frame (`EVI-CF`), flipped user preference feedback across >=2 history turns!
    """
    pair_id: str
    question_id: str
    scenario_id: str
    domain: DomainType
    task_type: TaskType
    intervention_type: InterventionType = "image_swap"
    target_session_id: int
    original_image_rel: str
    counterfactual_image_rel: str
    turn_overrides: List[TurnOverride] = Field(default_factory=list)
    question: str
    choices: Dict[ChoiceLetter, str]
    original_choice: ChoiceLetter
    counterfactual_choice: ChoiceLetter
    original_gold_answer: str
    counterfactual_gold_answer: str
    swap_rationale: str

    @field_validator("original_image_rel", "counterfactual_image_rel")
    @classmethod
    def check_rel(cls, v: str) -> str:
        return _validate_relative_posix_path(v)

    @model_validator(mode="after")
    def check_real_counterfactual(self) -> "CounterfactualPair":
        if self.original_choice == self.counterfactual_choice:
            raise ValueError("Counterfactual intervention must flip the ground-truth answer choice")
        if self.intervention_type == "image_swap":
            if self.original_image_rel == self.counterfactual_image_rel:
                raise ValueError("Counterfactual image_swap requires distinct original and counterfactual images")
        elif self.intervention_type == "feedback_flip":
            if len(self.turn_overrides) < 2:
                raise ValueError("Counterfactual feedback_flip requires at least 2 flipped historical feedback turns")
        return self


# ============================================================
# Evaluation & 6-Dimension Diagnostic Attribution Records
# ============================================================

class EvalRecord(BaseModel):
    run_id: str
    question_id: str
    scenario_id: str
    domain: DomainType
    task_type: TaskType
    subtask: Optional[SubtaskType] = None
    horizon_bucket: Literal["early", "mid", "late"]
    arm: ArmType
    system_name: str
    backbone_model: str
    pred_choice: Optional[ChoiceLetter] = None
    mcq_correct: bool
    confidence: Optional[float] = None       # Self-reported calibrated probability in [0.0, 1.0] (Metamemory ECE!)
    open_prediction: Optional[str] = None
    open_judge_primary: Optional[bool] = None
    open_judge_secondary: Optional[bool] = None
    retrieved_sessions: List[int] = Field(default_factory=list)
    delivered_images_count: int = 0
    failure_stage: FailureStage = "correct"
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    write_tokens: int = 0
    write_latency_ms: float = 0.0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
