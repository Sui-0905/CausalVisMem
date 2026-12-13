"""Four-Stage Causal Anti-Leakage & Calibration Gates for CausalVisMem (v2.0).

Gate 1 — Category-Aware Forward Retrieval (ZERO API COST):
    Implements the adviser-suggested 正向检索法 + 分类检索优化.
    Extracts category-specific visual cue terms (color/count/spatial/tool/physical_state)
    and verifies the rendered working log does NOT leak hidden visual facts or forbidden terms.

Gate 2 — Reverse Verification Text-Blind Arm with 4-Rotation MCQ:
    Implements the adviser-suggested 反向验证法 + MemEye 4-rotation shortcut filter.
    Feeds full text log WITHOUT images across 4 cyclic choice permutations;
    rejects items where text-only blind model beats chance (> max_blind_hits).

Gate 3 — Official Caption-Bypass Filter & Oracle Answerability Calibration:
    (a) Replaces images with standardized official captions to enforce true pixel necessity.
    (b) Runs Oracle with ONLY gold evidence turns + gold keyframes (+ query image) to confirm solvability.

Gate 4 — Memory-Blind Zero-Shot Prior Gate (NEW in CausalVisMem v2.0!):
    Feeds ZERO conversation history (ONLY question + rotated options + optional unseen query image).
    Eliminates items solvable via zero-shot world priors without memory (critical for EVI-CF!).
"""
from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .llm_router import LLMRouter, encode_image_resized
from .schemas import ChoiceLetter, GateAudit, QAItem, RenderedSession

LETTERS: Tuple[ChoiceLetter, ...] = ("A", "B", "C", "D")

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "of", "in", "on", "at",
    "to", "for", "and", "or", "with", "from", "that", "this", "it", "its", "as", "by", "into",
    "over", "about", "what", "which", "who", "how", "does", "do", "did", "can", "should", "would",
    "image", "photo", "picture", "frame", "session", "turn", "shown", "visible", "looks", "look",
    "user", "step", "current", "next", "before", "after", "one", "two", "very", "more", "some",
    "personal", "standard", "preference", "based", "cannot", "determined", "visual", "memory",
    "right", "top", "front", "upper", "surface", "pan", "pot", "stove", "stovetop", "skillet",
    "container", "vessel", "dish", "ingredients", "ingredient", "cooking", "preparing", "adding",
    "resting", "table", "counter", "countertop", "workspace", "workbench", "tool", "object",
    "item", "setup", "project", "recipe", "checkpoint", "progress", "stage", "state", "using",
    "used", "being", "actually", "original", "latest", "earlier", "later", "previous",
}

# Category-aware visual attribute lexicons for targeted forward retrieval (分类检索优化)
CATEGORY_LEXICONS: Dict[str, set] = {
    "color": {
        "red", "blue", "green", "yellow", "black", "white", "brown", "golden", "dark", "pale",
        "orange", "pink", "purple", "silver", "gray", "grey", "charred", "burnt", "translucent",
    },
    "count": {
        "zero", "none", "single", "double", "triple", "pair", "three", "four", "five", "six",
        "seven", "eight", "nine", "ten", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10",
    },
    "spatial": {
        "left", "right", "top", "bottom", "center", "middle", "behind", "front", "under", "underneath",
        "beside", "next", "corner", "diagonal", "horizontal", "vertical", "clockwise", "counterclockwise",
    },
    "physical_state": {
        "boiling", "bubbling", "simmering", "melted", "raw", "undercooked", "overcooked", "burnt",
        "crispy", "crisp", "soggy", "thick", "watery", "runny", "dry", "wet", "cracked", "loose",
        "tight", "bent", "aligned", "misaligned", "attached", "detached", "sealed", "open", "closed",
    },
}


# Self-answering occlusion tells that MUST NOT appear in unanswerable abstention question stems!
ABSTENTION_STEM_TELLS: Tuple[str, ...] = (
    "faces away", "facing away", "turned away", "away from the camera",
    "out of frame", "out-of-frame", "out of camera", "outside the frame",
    "occluded", "not visible", "unreadable", "obscured", "blocked from view",
    "cropped out", "hidden side", "back side", "far side", "underside", "reverse side",
    "cannot be seen", "can't be seen", "obscured from",
)


def content_tokens(text: str) -> set:
    return {
        w for w in re.findall(r"[a-z0-9]+", (text or "").lower())
        if w not in STOPWORDS and (len(w) > 2 or w.isdigit())
    }


def run_gate1_forward_retrieval(
    qa: QAItem,
    sessions: Sequence[RenderedSession],
    forbidden_terms: Optional[Sequence[str]] = None,
    max_overlap: float = 0.45,
) -> Tuple[float, bool, List[str]]:
    """Gate 1 (ZERO API): Category-aware lexical/attribute leak detection against evidence & full log."""
    # For ESB (cross-session verbal IF-THEN rule in evidence_sessions[0] + visual photo in evidence_sessions[-1]),
    # the rule session legitimately states both IF-THEN branches verbally; lexical visual leak must be checked
    # strictly against the visual photo session (while Gate 2 checks full-log text blindness across all 20 sessions!).
    if qa.task_type == "ESB" and len(qa.evidence_sessions) >= 2:
        ev_sids = {qa.evidence_sessions[-1]}
    else:
        ev_sids = set(qa.evidence_sessions)
    ev_text = " ".join(
        t.text for s in sessions if (not ev_sids or s.session_id in ev_sids) for t in s.turns
    ).lower()
    full_text = " ".join(t.text for s in sessions for t in s.turns).lower()
    ev_toks = content_tokens(ev_text)
    q_toks = content_tokens(qa.question)

    # For EVI-CF (preference verdict) and CMC-ABS abstention (unanswerable verdict),
    # check ONLY specific visual forbidden cues in the evidence sessions (excluding generic/modal stopwords),
    # AND for abstention items deterministically REJECT self-answering occlusion tells in the question stem!
    if qa.task_type == "EVI-CF" or qa.is_unanswerable:
        leaked_terms: List[str] = []
        if qa.is_unanswerable:
            q_low = (qa.question or "").lower()
            for tell in ABSTENTION_STEM_TELLS:
                if tell in q_low:
                    leaked_terms.append(f"stem_tell:{tell}")
        cat_all = set().union(*CATEGORY_LEXICONS.values()) - STOPWORDS
        for term in (forbidden_terms or []):
            t_clean = term.strip().lower()
            if not t_clean or t_clean in STOPWORDS:
                continue
            # Only flag concrete visual-attribute words (colors/states/specific multi-word visual phrases)
            if (t_clean in cat_all or " " in t_clean) and re.search(rf"\b{re.escape(t_clean)}\b", ev_text):
                leaked_terms.append(t_clean)
        return 0.0, len(leaked_terms) == 0, sorted(set(leaked_terms))

    # Decisive answer tokens: nuggets + correct MCQ option, EXCLUDING words already given in the question stem!
    nugget_toks = content_tokens(" ".join(qa.atomic_nuggets))
    choice_toks = content_tokens(qa.choices[qa.correct_choice])
    decisive_toks = (nugget_toks | choice_toks) - q_toks
    if not decisive_toks:
        decisive_toks = content_tokens(qa.gold_answer) - q_toks
    if not decisive_toks:
        return 0.0, True, []

    # 1. Explicit forbidden terms check: ONLY terms relevant to the decisive answer (not unrelated facts!)
    leaked_terms = []
    for term in (forbidden_terms or []):
        t_clean = term.strip().lower()
        if not t_clean or t_clean in STOPWORDS:
            continue
        t_toks = content_tokens(t_clean)
        if not (t_toks & decisive_toks):
            continue
        if re.search(rf"\b{re.escape(t_clean)}\b", ev_text):
            leaked_terms.append(t_clean)

    # 2. Category-specific decisive visual cue check (e.g., exact color/count/state word in evidence log)
    cat_vocab = CATEGORY_LEXICONS.get(qa.visual_category, set()) - STOPWORDS
    cat_ans_toks = decisive_toks & cat_vocab
    if cat_ans_toks and (cat_ans_toks <= ev_toks):
        leaked_terms.extend(sorted(cat_ans_toks))

    # 3. Decisive answer lexical overlap against evidence sessions (and full log for single-session VER)
    ref_toks = ev_toks if qa.task_type in ("ESB", "DVU", "CMC-ABS") else content_tokens(full_text)
    overlap = len(decisive_toks & ref_toks) / float(len(decisive_toks))
    passed = (overlap <= max_overlap) and (len(leaked_terms) == 0)
    return round(overlap, 4), passed, sorted(set(leaked_terms))


def rotate_mcq(choices: Dict[ChoiceLetter, str], correct: ChoiceLetter, shift: int) -> Tuple[Dict[ChoiceLetter, str], ChoiceLetter]:
    """Cyclically rotate MCQ choices by `shift` positions to eliminate LLM option-position bias."""
    vals = [choices[k] for k in LETTERS]
    rotated_vals = vals[-shift:] + vals[:-shift] if shift else vals
    new_choices = {LETTERS[i]: rotated_vals[i] for i in range(4)}
    old_idx = LETTERS.index(correct)
    new_correct = LETTERS[(old_idx + shift) % 4]
    return new_choices, new_correct


def parse_choice_letter(text: str) -> Optional[ChoiceLetter]:
    s = (text or "").strip()
    # 1. Explicit labeled answer (case-insensitive label, case-SENSITIVE uppercase [ABCD] so "answer is a ..." never matches 'a'!)
    m = re.search(r"(?i:\b(?:answer|choice)\b)[\s\*]*[:=\-][\s\*]*\(?([ABCD])\)?\b", s)
    if m:
        return m.group(1)  # type: ignore[return-value]
    # 2a. Natural-language conclusion ("answer is B") takes precedence over earlier eliminated options
    m_ans = list(re.finditer(r"(?i:\banswer\s+is\b)[\s\*]*\(?([ABCD])\)?\b", s))
    if m_ans:
        return m_ans[-1].group(1)  # type: ignore[return-value]
    # 2b. Natural-language labeled option/choice ("option C is best", "choice C") — take final mention
    m_nl = list(re.finditer(r"(?i:\b(?:option|choice)\b)[\s\*]*\(?([ABCD])\)?\b", s))
    if m_nl:
        return m_nl[-1].group(1)  # type: ignore[return-value]
    # 3. Standalone leading letter with punctuation or end-of-line (never matches prose "A cast-iron skillet...")
    m2 = re.match(r"^\s*\**\(?([ABCD])\)?\**(?:[\.\)\|\-,:]|\s*$)", s)
    if m2:
        return m2.group(1)  # type: ignore[return-value]
    # 4. Fallback on body (strip Confidence line; ignore indefinite article "A <lowercase>")
    body = re.sub(r"(?i:confidence)[^\n]*", "", s).strip()
    found = [g1 or g2 for g1, g2 in re.findall(r"\b(?:([BCD])|(A)(?!\s+[a-z]))\b", body)]
    if found:
        return found[-1]  # type: ignore[return-value]
    return None


def parse_choice_and_confidence(text: str) -> Tuple[Optional[ChoiceLetter], Optional[float]]:
    """Parse both MCQ letter (A-D) and optional calibrated confidence in [0.0, 1.0]."""
    choice = parse_choice_letter(text)
    s = (text or "").strip()
    conf: Optional[float] = None
    # Handles "Confidence: 4/5", "**Confidence:** **4**", "**Confidence (1-5):** **1**", "Confidence: .85", "Confidence: 85%"
    c_prefix = r"(?i:confidence)(?:\s*\([^)]*\))?[\s\*]*[:=\-]?[\s\*]*"
    num_pat = r"(\d+(?:\.\d+)?|\.\d+)"
    m_frac = re.search(c_prefix + num_pat + r"\s*/\s*(\d+(?:\.\d+)?)", s)
    if m_frac:
        num, den = float(m_frac.group(1)), float(m_frac.group(2))
        if den > 0:
            conf = max(0.0, min(1.0, num / den))
    else:
        m_pct = re.search(c_prefix + num_pat + r"\s*%", s)
        if m_pct:
            conf = max(0.0, min(1.0, float(m_pct.group(1)) / 100.0))
        else:
            m_num = re.search(c_prefix + num_pat, s)
            if m_num:
                val = float(m_num.group(1))
                # Strict 1-5 scale compliance: bare "1" or "1.0" means 1/5 = 0.20 (NOT 100%!),
                # while explicit fractional probabilities strictly in [0.0, 1.0) (e.g. 0.85 or .85) stay as-is.
                if 0.0 <= val < 1.0:
                    conf = val
                elif 1.0 <= val <= 5.0:
                    conf = val / 5.0
                elif 5.0 < val <= 100.0:
                    conf = val / 100.0
    return choice, (round(conf, 4) if conf is not None else None)


def format_dialogue_transcript(
    sessions: Sequence[RenderedSession],
    caption_map: Optional[Dict[str, str]] = None,
    turn_overrides: Optional[Dict[Tuple[int, str], str]] = None,
) -> str:
    """Format multi-session working log for text-blind or caption-only evaluation."""
    blocks: List[str] = []
    for s in sessions:
        lines = [f"=== Session {s.session_id} ({s.date}, phase={s.phase}) ==="]
        for t in s.turns:
            txt = t.text
            if turn_overrides and t.image_rel and (s.session_id, t.image_rel) in turn_overrides:
                txt = turn_overrides[(s.session_id, t.image_rel)]
            img_note = ""
            if t.share_image and t.image_rel:
                if caption_map is not None:
                    cap = caption_map.get(t.image_rel, "a shared progress photo")
                    img_note = f" [Shared Image Caption: {cap}]"
                else:
                    img_note = " [Shared an image]"
            lines.append(f"[{t.speaker}]: {txt}{img_note}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


async def _run_rotated_mcq_check(
    router: LLMRouter,
    role: str,
    context_text: str,
    qa: QAItem,
    rotations: int = 4,
    tag: str = "gate2_blind",
    query_image_path: Optional[Path] = None,
) -> int:
    """Run MCQ across cyclic rotations using prefix-caching friendly prompts."""
    if context_text:
        sys_msg = {
            "role": "system",
            "content": (
                "You are answering a multiple-choice question strictly from the provided interaction history. "
                "Respond with ONLY the single capital letter (A, B, C, or D) of the best answer.\n\n"
                f"{context_text}"
            ),
        }
    else:
        sys_msg = {
            "role": "system",
            "content": (
                "You have NO conversation history or user memory available. "
                "Answer the multiple-choice question using only what is given below. "
                "Respond with ONLY the single capital letter (A, B, C, or D)."
            ),
        }

    async def one_rot(shift: int) -> bool:
        rot_choices, rot_gold = rotate_mcq(qa.choices, qa.correct_choice, shift)
        opts = "\n".join(f"{k}. {rot_choices[k]}" for k in LETTERS)
        prompt_text = f"Question: {qa.question}\n\nOptions:\n{opts}\n\nAnswer (single letter A/B/C/D):"
        if query_image_path is not None and query_image_path.exists():
            user_msg = router.build_vision_message(prompt_text, [query_image_path], max_edge=640)
        else:
            user_msg = {"role": "user", "content": prompt_text}
        res = await router.complete(
            [sys_msg, user_msg],
            role=role,
            temperature=0.0,
            max_tokens=128,
            tag=f"{tag}_r{shift}",
        )
        pred = parse_choice_letter(res["text"])
        return pred == rot_gold

    results = await asyncio.gather(*(one_rot(s) for s in range(rotations)))
    return sum(1 for r in results if r)


def _build_interleaved_oracle_message(
    gold_sessions: Sequence[RenderedSession],
    qa: QAItem,
    project_root: Path,
    extra_instruction: str = "",
) -> Dict[str, Any]:
    """Build properly interleaved labeled-image Oracle message so each photo is explicitly bound to its session."""
    content: List[Dict[str, Any]] = [
        {"type": "text", "text": "Below are ONLY the relevant gold sessions with their attached progress photos in exact chronological order:\n"}
    ]
    attached_rels = set()
    for s in gold_sessions:
        lines = [f"\n=== Session {s.session_id} ({s.date}, phase={s.phase}) ==="]
        for t in s.turns:
            if t.share_image and t.image_rel:
                lines.append(f"[{t.speaker}]: {t.text} [Photo uploaded in Session {s.session_id}:]")
                content.append({"type": "text", "text": "\n".join(lines)})
                lines = []
                b64 = encode_image_resized(project_root / t.image_rel, max_edge=640)
                content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
                attached_rels.add(t.image_rel)
            else:
                lines.append(f"[{t.speaker}]: {t.text}")
        if lines:
            content.append({"type": "text", "text": "\n".join(lines)})

    # Ensure any gold evidence_frame not already attached above is included with explicit label
    for frel in qa.evidence_frames:
        if frel not in attached_rels and (project_root / frel).exists():
            b64 = encode_image_resized(project_root / frel, max_edge=640)
            content.append({"type": "text", "text": f"[Additional Gold Reference Photo ({Path(frel).name})]:"})
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

    if qa.query_image_rel and (project_root / qa.query_image_rel).exists():
        b64 = encode_image_resized(project_root / qa.query_image_rel, max_edge=640)
        content.append(
            {
                "type": "text",
                "text": "\n=== BRAND-NEW UNSEEN QUERY PHOTO (compare THIS photo strictly against the user's labeled preference photos above) ===\n",
            }
        )
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

    opts = "\n".join(f"{k}. {qa.choices[k]}" for k in LETTERS)
    content.append(
        {
            "type": "text",
            "text": (
                f"\n{extra_instruction}\n"
                f"Question: {qa.question}\n\nOptions:\n{opts}\n\n"
                f"Respond with ONLY the single capital letter (A, B, C, or D):"
            ),
        }
    )
    return {"role": "user", "content": content}


async def run_all_gates(
    router: LLMRouter,
    qa: QAItem,
    sessions: Sequence[RenderedSession],
    caption_map: Dict[str, str],
    project_root: Path,
    forbidden_terms: Optional[Sequence[str]] = None,
    max_lexical_overlap: float = 0.45,
    max_blind_hits: int = 1,
    max_caption_hits: int = 2,
    max_prior_hits: int = 1,
) -> GateAudit:
    """Execute Gate 1 -> Gate 2 -> Gate 3 -> Gate 4 sequentially with cost-saving short-circuit."""
    # Gate 1: Zero-API forward retrieval check
    overlap, g1_pass, _ = run_gate1_forward_retrieval(qa, sessions, forbidden_terms, max_lexical_overlap)
    if not g1_pass:
        return GateAudit(
            gate1_lexical_overlap=overlap,
            gate1_passed=False,
            gate2_blind_hits=-1,
            gate2_passed=False,
            gate3_caption_hits=-1,
            gate3_caption_bypass_passed=False,
            gate3_oracle_passed=False,
            gate4_prior_hits=-1,
            gate4_prior_passed=False,
            overall_passed=False,
        )

    gold_sessions = [s for s in sessions if s.session_id in set(qa.evidence_sessions)]

    # Special handling for CMC-ABS Visual Unanswerability / Abstention items
    if qa.is_unanswerable:
        oracle_msg = _build_interleaved_oracle_message(
            gold_sessions,
            qa,
            project_root,
            extra_instruction=(
                "Inspect the attached photo(s) carefully. Only answer with a concrete value if it is unmistakably "
                "visible; if the requested detail is occluded, out-of-frame, or absent, choose the abstention option."
            ),
        )
        oracle_res = await router.complete([oracle_msg], role="oracle_gate", temperature=0.0, max_tokens=128, tag="gate3_oracle")
        g3_oracle_pass = parse_choice_letter(oracle_res["text"]) == qa.correct_choice
        return GateAudit(
            gate1_lexical_overlap=overlap,
            gate1_passed=True,
            gate2_blind_hits=-1,               # -1 = not_run (never report skipped gate as 0 hits!)
            gate2_rotations=0,                 # 0 = skipped
            gate2_passed=None,                 # None = skipped (never report skipped gate as True!)
            gate3_caption_hits=-1,             # -1 = not_run
            gate3_caption_bypass_passed=False, # Never inflate caption-proof % with skipped unanswerables!
            gate3_oracle_passed=g3_oracle_pass,
            gate4_prior_hits=-1,               # -1 = not_run
            gate4_prior_passed=None,           # None = skipped
            overall_passed=g3_oracle_pass,
        )

    # Gate 2: Text-only blind arm (4-way rotation) — short-circuit if blind model beats chance!
    blind_ctx = format_dialogue_transcript(sessions, caption_map=None)
    blind_hits = await _run_rotated_mcq_check(router, "blind_gate", blind_ctx, qa, rotations=4, tag="gate2_blind")
    g2_pass = blind_hits <= max_blind_hits
    if not g2_pass:
        return GateAudit(
            gate1_lexical_overlap=overlap,
            gate1_passed=True,
            gate2_blind_hits=blind_hits,
            gate2_passed=False,
            gate3_caption_hits=-1,
            gate3_caption_bypass_passed=False,
            gate3_oracle_passed=False,
            gate4_prior_hits=-1,
            gate4_prior_passed=False,
            overall_passed=False,
        )

    # Gate 4: Memory-Blind Zero-Shot Prior check (ZERO history, includes query_image_rel if present!)
    q_img_path = (project_root / qa.query_image_rel) if qa.query_image_rel else None
    prior_role = "prior_gate" if q_img_path is not None else "blind_gate"
    prior_hits = await _run_rotated_mcq_check(
        router, prior_role, "", qa, rotations=4, tag="gate4_prior", query_image_path=q_img_path
    )
    g4_prior_pass = prior_hits <= max_prior_hits
    if not g4_prior_pass:
        return GateAudit(
            gate1_lexical_overlap=overlap,
            gate1_passed=True,
            gate2_blind_hits=blind_hits,
            gate2_passed=True,
            gate3_caption_hits=-1,
            gate3_caption_bypass_passed=False,
            gate3_oracle_passed=False,
            gate4_prior_hits=prior_hits,
            gate4_prior_passed=False,
            overall_passed=False,
        )

    # Gate 3a: Official caption bypass check (4-way rotation, granularity tag) — only on Gate 2+4 survivors!
    cap_ctx = format_dialogue_transcript(sessions, caption_map=caption_map)
    cap_hits = await _run_rotated_mcq_check(router, "blind_gate", cap_ctx, qa, rotations=4, tag="gate3_caption")
    g3_cap_pass = cap_hits <= max_caption_hits

    # For EVI-CF, check strictly which photo matches the unseen query photo by side-by-side visual similarity!
    oracle_extra = (
        "Using BOTH the session-labeled photos and interaction log above (trusting authentic historical photos over "
        "any mistaken later verbal claim), select the single best answer."
    )
    if qa.task_type == "EVI-CF" and qa.query_image_rel:
        oracle_extra = (
            "VISUAL PROTOTYPE MATCHING TASK: Compare the BRAND-NEW UNSEEN QUERY PHOTO against the two historical "
            "labeled reference photos from the user's log above. Identify WHICH historical reference photo looks "
            "visually closer to the unseen query photo (same visual state/appearance), then apply THAT reference "
            "photo's exact user classification (APPROVED / PREFERRED visual benchmark vs FLAGGED / REJECTED visual state). "
            "Ignore generic common-sense assumptions — follow ONLY the user's labeled photo preference!"
        )
    oracle_msg = _build_interleaved_oracle_message(gold_sessions, qa, project_root, extra_instruction=oracle_extra)
    oracle_res = await router.complete([oracle_msg], role="oracle_gate", temperature=0.0, max_tokens=128, tag="gate3_oracle")
    g3_oracle_pass = parse_choice_letter(oracle_res["text"]) == qa.correct_choice

    # Note: Gate 3a (`gate3_caption_bypass_passed`) records whether the item is strictly "caption-proof pixel-level"
    # (like MemEye's X3/X4 tier) WITHOUT hard-discarding valid coarse-visual items whose dialogue has zero leak!
    # Overall purity gate enforces: Gate 1 (zero lexical leak) & Gate 2 (text-blind <= chance) &
    # Gate 3b (Oracle solvable with gold images) & Gate 4 (memory-blind prior <= chance).
    return GateAudit(
        gate1_lexical_overlap=overlap,
        gate1_passed=g1_pass,
        gate2_blind_hits=blind_hits,
        gate2_passed=g2_pass,
        gate3_caption_hits=cap_hits,
        gate3_caption_bypass_passed=g3_cap_pass,
        gate3_oracle_passed=g3_oracle_pass,
        gate4_prior_hits=prior_hits,
        gate4_prior_passed=g4_prior_pass,
        overall_passed=(g1_pass and g2_pass and g3_oracle_pass and g4_prior_pass),
    )
