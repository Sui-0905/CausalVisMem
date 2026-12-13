"""Visual-State-First (VSF) Causal Benchmark Generation Pipeline for CausalVisMem (v2.0).

Implements the complete 5-stage + Stage 0.5 paradigm:
  Stage 1 (+ 0.5): VLM Visual State Extraction + Visual Clarity Filter + Official Standardized Captioner
  Stage 2        : Deterministic Seeded 20-Session Bi-Temporal Working-Log Planner
                   (User <-> Personal Visual Assistant across 3 physical-state domains;
                    VER, ESB, DVU [Proactive & Retroactive Interference],
                    EVI-CF [User-Idiosyncratic Personalized Threshold + Feedback-Flip Counterfactuals],
                    CMC-ABS [Loftus Verbal Misinformation + Visual Unanswerability Abstention])
  Stage 3        : Cross-Family Information-Hiding Working-Log Renderer + Gate-1 Self-Repair
  Stage 4        : Oversampled 5-Task Mirrored QA + Dual-Mode Counterfactual Generator
                   (`feedback_flip` for EVI-CF + same-procedure `image_swap` for VER/ESB/DVU)
  Stage 5        : Automated 4-Gate Causal Audit (G1 Lexical -> G2 Text-Blind -> G3 Caption/Oracle -> G4 Memory-Blind)
                   + Balanced Quota Selection + Complete Rejection Funnel Packaging

Every stage writes a checkpoint JSON under `data/work/<scenario_id>/` for zero-waste resume.
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import date, timedelta
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from .leak_gates import format_dialogue_transcript, run_all_gates
from .llm_router import LLMRouter, extract_json_strict
from .schemas import (
    CounterfactualPair,
    DialogueTurn,
    DomainType,
    FrameVisualState,
    HiddenVisualFact,
    Persona,
    PhaseType,
    QAItem,
    RenderedSession,
    SessionManifest,
    StateAssertion,
    TaskType,
    TurnOverride,
)

ROOT = Path(__file__).resolve().parent.parent
ALL_TASKS: Tuple[TaskType, ...] = ("VER", "ESB", "DVU", "EVI-CF", "CMC-ABS")

# Authentic User <-> Personal Visual Assistant profiles with 2-branch VISUALLY-TRIGGERED IF-THEN rules
# (Every rule maps a concrete visible attribute in later photos to a specific personal workflow tag/check,
# making BOTH cross-session rule recall AND photo visual inspection strictly necessary!)
DOMAIN_USER_PROFILES: Dict[DomainType, List[Dict[str, Any]]] = {
    "culinary": [
        {
            "name": "User", "role": "user", "age": 24, "occupation": "Graduate student cooking at home",
            "skill_level": "novice", "goal": "Log weeknight recipes and track personal visual doneness standards",
            "personality": ["practical", "methodical"],
            "preferences_or_rules": [
                "Whenever a dark or black metal pot/pan is used in a photo, log a low-medium heat cap; for stainless steel, glass, or ceramic vessels, log standard heat",
                "Whenever raw green herbs or diced vegetables appear on the prep counter, tag the log as produce-first priority; otherwise tag it as main-cookware stage",
                "Whenever visible liquid or sauce is simmering in an open vessel, schedule a 5-minute stir check; for dry or covered setups, skip the stir check",
            ],
        },
        {
            "name": "User", "role": "user", "age": 27, "occupation": "Software engineer meal-prepping",
            "skill_level": "novice", "goal": "Standardize multi-step savory cooking techniques with visual checkpoints",
            "personality": ["systematic", "concise"],
            "preferences_or_rules": [
                "Whenever clear glass cookware or measuring vessels appear in a photo, add a thermal-shock cool-down tag; for metal or ceramic vessels, mark direct-heat safe",
                "Whenever a boxed, canned, or packaged dry ingredient is visible in the shot, log a sodium-check note; for purely unpackaged fresh ingredients, skip the sodium check",
                "Whenever two or more separate bowls/pots are active simultaneously on the workspace, tag as multi-vessel sync; for a single vessel, tag as single-pot flow",
            ],
        },
        {
            "name": "User", "role": "user", "age": 29, "occupation": "Lab researcher learning home cooking",
            "skill_level": "intermediate", "goal": "Track sauce textures, pan setups, and reproducible visual doneness",
            "personality": ["analytical", "direct"],
            "preferences_or_rules": [
                "Whenever a shiny silver or stainless-steel pan is visible on the burner, add a preheat oil-shimmer note; for dark coated or glass dishes, skip the shimmer note",
                "Whenever red or orange sauce/peppers appear in the dish, tag the batch as spice-sensitive; for pale, green, or white mixtures, tag as mild-base",
                "Whenever an oven rack or aluminum foil tray appears in the photo, log a 10-minute rest timer; for stovetop-only photos, skip the oven rest timer",
            ],
        },
        {
            "name": "User", "role": "user", "age": 25, "occupation": "Industrial designer learning cooking",
            "skill_level": "novice", "goal": "Build personal visual cooking benchmarks across dishes",
            "personality": ["observant", "practical"],
            "preferences_or_rules": [
                "Whenever a dark or black metal pan/pot appears in the photo, log a silicone-utensil guard check; for clear glass or bare stainless-steel vessels, mark standard-utensil safe",
                "Whenever shredded cheese, dairy, or creamy white topping is visible in the dish, tag the step as lactose-flag review; otherwise tag it as dairy-free clear",
                "Whenever an oven rack or aluminum foil tray appears inside an oven, schedule a mid-bake rotation alert; for open stovetop steps, log stovetop-only monitoring",
            ],
        },
    ],
    "repair_assembly": [
        {
            "name": "User", "role": "user", "age": 26, "occupation": "Hardware hobbyist doing apartment DIY",
            "skill_level": "novice", "goal": "Document home repairs, tool setups, and fastener alignments",
            "personality": ["cautious", "systematic"],
            "preferences_or_rules": [
                "Whenever bare ungloved hands appear holding tools or components in a photo, log a safety-gloves reminder; when gloved or no hands are visible, mark PPE compliant",
                "Whenever loose screws, nuts, or small metal fasteners appear on the surface, trigger a magnetic-tray inventory tag; otherwise mark no loose fasteners",
                "Whenever cables, wires, or electrical housings appear in the shot, log a power-isolation check; for purely mechanical/structural assemblies, tag as mechanical-only",
            ],
        },
        {
            "name": "User", "role": "user", "age": 29, "occupation": "Data analyst maintaining home gear",
            "skill_level": "novice", "goal": "Track vehicle, bike, and furniture assembly states over time",
            "personality": ["pragmatic", "concise"],
            "preferences_or_rules": [
                "Whenever a metal wrench, pliers, or screwdriver is visible in the frame, log a torque-verification note; for hand-only alignment shots without metal tools, mark hand-fit stage",
                "Whenever rubber, foam, or black gasket/tire parts appear in the photo, tag as flex-material inspection; for rigid wood or metal parts only, tag as rigid-frame step",
                "Whenever outdoor daylight or concrete floor is visible in the background, tag as garage/outdoor bay; for indoor workbench or tabletop shots, tag as indoor bench",
            ],
        },
        {
            "name": "User", "role": "user", "age": 25, "occupation": "Mechanical student maintaining commuter bike",
            "skill_level": "intermediate", "goal": "Keep a visual maintenance log of parts, clearances, and tools",
            "personality": ["organized", "direct"],
            "preferences_or_rules": [
                "Whenever circular gears, wheels, or cylindrical bearings appear in the photo, add a rotational-clearance check; for flat panels or straight brackets, mark static-mount check",
                "Whenever dark grease, oil, or lubricant residue is visible on parts or hands, log a degreaser cleanup step; for dry clean surfaces, mark dry-assembly clean",
                "Whenever two or more distinct hand tools are visible together in the frame, tag as multi-tool stage; for zero or one tool, tag as single-tool step",
            ],
        },
        {
            "name": "User", "role": "user", "age": 31, "occupation": "DIY homeowner logging repair steps",
            "skill_level": "novice", "goal": "Maintain visual checklists for household fixture replacements",
            "personality": ["careful", "methodical"],
            "preferences_or_rules": [
                "Whenever bare hands touch metal hardware or fixtures in the photo, append a hand-protection log note; when hands are absent or gloved, mark protection clear",
                "Whenever plastic or white PVC/housing components are visible in the workspace, log a hand-tighten-only warning; for heavy metal-only parts, mark full-torque permitted",
                "Whenever tape, adhesive, or sealant material appears in the shot, add a 24-hour cure timer; otherwise mark immediate-use ready",
            ],
        },
    ],
    "crafts_daily": [
        {
            "name": "User", "role": "user", "age": 23, "occupation": "Design student building balcony garden & crafts",
            "skill_level": "novice", "goal": "Track plant care, botanical arrangements, and precision folding steps",
            "personality": ["patient", "observant"],
            "preferences_or_rules": [
                "Whenever dark potting soil, water, or wet botanical stems appear in the photo, log a waterproof-mat cleanup note; for dry paper or dry craft work, skip wet cleanup",
                "Whenever scissors, blades, or pointed metal tools are visible on the workspace, add a sharp-tool storage check; otherwise mark tool-safe workspace",
                "Whenever terracotta, ceramic, or glass containers appear in the shot, tag as fragile-vessel handling; for paper, plastic, or cloth-only shots, mark lightweight handling",
            ],
        },
        {
            "name": "User", "role": "user", "age": 28, "occupation": "Specialty tea & craft enthusiast",
            "skill_level": "novice", "goal": "Log brewing textures, floral stems, and handmade craft checkpoints",
            "personality": ["focused", "concise"],
            "preferences_or_rules": [
                "Whenever liquid pouring, water, or steam is visible in the photo, tag the checkpoint as hydration/steep timing; for dry prep or folding photos, tag as dry-craft stage",
                "Whenever green leaves, plant stems, or floral petals appear in the frame, log a botanical-freshness check; for paper or inorganic crafts, mark non-botanical item",
                "Whenever white or bright-colored paper sheets are shown flat on the table, log a crease-alignment check; for cylindrical pots or cups, tag as vessel-handling step",
            ],
        },
        {
            "name": "User", "role": "user", "age": 26, "occupation": "Art workshop instructor preparing demos",
            "skill_level": "intermediate", "goal": "Archive multi-stage craft and planting visual milestones",
            "personality": ["methodical", "clear"],
            "preferences_or_rules": [
                "Whenever both hands are actively holding or shaping the craft piece in the photo, tag as active-demo frame; when hands are absent or resting, tag as static-display frame",
                "Whenever dark soil, brown bark, or organic potting mix appears in the shot, add a pet-safe mix audit; for non-soil crafts, skip the mix audit",
                "Whenever three or more separate pieces, stems, or containers appear together, log a multi-piece kit count; for one or two items, mark minimal-kit stage",
            ],
        },
        {
            "name": "User", "role": "user", "age": 24, "occupation": "Botanical hobbyist documenting projects",
            "skill_level": "novice", "goal": "Record visual progression across potting, brewing, and paper crafts",
            "personality": ["tidy", "systematic"],
            "preferences_or_rules": [
                "Whenever ceramic, glass, or clay vessels appear in the photo, log a soap-free warm-rinse note; for paper or dry-sheet work without vessels, skip the rinse note",
                "Whenever green foliage, leaves, or botanical stems are visible in the frame, tag as living-plant care; for paper, wood, or inorganic items only, tag as studio-craft item",
                "Whenever sharp folds, paper sheets, or flat geometric shapes appear on the surface, log a bone-folder scoring note; for loose organic or liquid steps, skip scoring",
            ],
        },
    ],
}

ASSISTANT_PROFILE: Dict[str, Any] = {
    "name": "Assistant",
    "role": "assistant",
    "age": 0,
    "occupation": "Personal Multimodal Visual Memory Assistant",
    "skill_level": "expert",
    "goal": "Record user photos, personal rules, visual updates, and personal preference standards accurately",
    "personality": ["concise", "objective", "helpful"],
    "preferences_or_rules": ["Tracks visual checkpoints and user preferences across sessions"],
}

# Domain-realistic plausible wrong verbal claims for Loftus Verbal Misinformation (never absurd!)
DOMAIN_LOFTUS_CONTRASTS: Dict[DomainType, Dict[str, List[str]]] = {
    "culinary": {
        "color": ["matte black", "deep crimson red", "pale cream white", "bright forest green", "warm terracotta"],
        "count": ["exactly four pieces", "three separate portions", "two matching pieces", "five small pieces"],
        "spatial": ["on the far right edge of the stove", "near the back-left corner of the counter", "directly in front of the main burner"],
        "tool_object": ["a heavy black cast iron skillet", "a white ceramic mixing bowl", "a wooden slotted spoon", "a copper saucepan with brass handle", "a blue silicone spatula"],
        "physical_state": ["pale and barely warmed through", "deeply browned with crisp edges", "simmering gently with small bubbles"],
        "action_stage": ["halfway through mixing in the bowl", "already plated on a white ceramic dish"],
    },
    "repair_assembly": {
        "color": ["bright cobalt blue", "matte charcoal black", "brushed silver aluminum", "safety orange", "dark forest green"],
        "count": ["exactly four fasteners", "three separate brackets", "two parallel bolts", "six small screws"],
        "spatial": ["mounted on the left vertical rail", "positioned along the lower rear edge", "centered near the top bracket"],
        "tool_object": ["a red-handled Phillips screwdriver", "a silver adjustable wrench", "a pair of needle-nose pliers", "an L-shaped hex Allen key", "a rubber-grip utility cutter"],
        "physical_state": ["loosely seated with a visible gap", "tightly flush against the housing", "partially detached from the clip"],
        "action_stage": ["half-aligned on the mounting track", "fully tightened into place"],
    },
    "crafts_daily": {
        "color": ["soft lavender purple", "bright canary yellow", "deep emerald green", "natural kraft brown", "crisp snow white"],
        "count": ["exactly four folded flaps", "three bundled stems", "five evenly spaced petals", "two layered sheets"],
        "spatial": ["tucked along the left folded edge", "centered at the top apex", "arranged along the right rim"],
        "tool_object": ["a terracotta clay pot", "a pair of silver craft scissors", "a bamboo whisk", "a ceramic pouring pitcher", "a wooden ruler"],
        "physical_state": ["lightly creased along one diagonal", "tightly folded into a compact triangle", "loosely packed with dark moist soil"],
        "action_stage": ["midway through the second fold", "trimmed and ready for final assembly"],
    },
}


def _pick_loftus_false_claim(fact: HiddenVisualFact, domain: DomainType, rng: random.Random) -> str:
    """Pick a domain-realistic FALSE verbal memory contradicting `fact.value` without containing its true words."""
    dom_map = DOMAIN_LOFTUS_CONTRASTS.get(domain, DOMAIN_LOFTUS_CONTRASTS["culinary"])
    cands = dom_map.get(fact.category, dom_map["tool_object"])
    true_words = set(re.findall(r"[a-z0-9]+", fact.value.lower()))
    valid = [c for c in cands if not (set(re.findall(r"[a-z0-9]+", c.lower())) & true_words)]
    return rng.choice(valid if valid else cands)


def _ensure_dict(obj: Any) -> Dict[str, Any]:
    """Unwrap single-element JSON list or fallback cleanly to empty dict."""
    if isinstance(obj, dict):
        return obj
    if isinstance(obj, list) and obj and isinstance(obj[0], dict):
        return obj[0]
    return {}


def load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _select_balanced_frames_for_video(
    frames_index: List[Dict[str, Any]],
    max_steps: int = 5,
) -> List[Dict[str, Any]]:
    """Select up to `max_steps` evenly spaced steps keeping all 3 stages (early/mid/target) per step."""
    by_step: Dict[int, List[Dict[str, Any]]] = {}
    for fr in frames_index:
        by_step.setdefault(int(fr["step_idx"]), []).append(fr)
    step_ids = sorted(by_step.keys())
    if not step_ids:
        return []
    if len(step_ids) <= max_steps:
        chosen_steps = step_ids
    else:
        idxs = [int(round(i * (len(step_ids) - 1) / float(max_steps - 1))) for i in range(max_steps)]
        chosen_steps = sorted(set(step_ids[i] for i in idxs))
    selected: List[Dict[str, Any]] = []
    order = {"early_incomplete": 0, "mid_progress": 1, "target_complete": 2}
    for sid in chosen_steps:
        # Keep only the 3 core stages for Stage 1 extraction; early_probe/target_probe stay strictly held-out for EVI-CF!
        core_frames = [x for x in by_step[sid] if x.get("progress_stage") in order]
        st_frames = sorted(core_frames, key=lambda x: order[x["progress_stage"]])
        selected.extend(st_frames)
    return selected


# ==============================================================================
# STAGE 1 (+ Stage 0.5 Clarity Filter + Official Standardized Captioner)
# ==============================================================================

async def step1_extract_visual_states(
    scenario_entry: Dict[str, Any],
    router: LLMRouter,
    prompts: Dict[str, Any],
    work_dir: Path,
    max_steps_per_video: int = 5,
    force: bool = False,
) -> List[FrameVisualState]:
    ckpt_path = work_dir / "01_visual_states.json"
    if ckpt_path.exists() and not force:
        raw = json.loads(ckpt_path.read_text(encoding="utf-8"))
        return [FrameVisualState.model_validate(item) for item in raw]

    sc_id = scenario_entry["scenario_id"]
    domain = scenario_entry["domain"]
    p_cfg = prompts["step1_extract_visual_state"]

    jobs: List[Tuple[str, str, Dict[str, Any]]] = []
    for v in scenario_entry["videos"]:
        fidx_path = ROOT / "data" / "frames" / sc_id / v["video_slot"] / "frames_index.json"
        if not fidx_path.exists():
            raise FileNotFoundError(
                f"Missing frames_index.json for {sc_id}/{v['video_slot']} at {fidx_path}. "
                "Run `python -m src.video_selector --extract-existing` first."
            )
        fidx = json.loads(fidx_path.read_text(encoding="utf-8"))
        chosen = _select_balanced_frames_for_video(fidx, max_steps=max_steps_per_video)
        for fr in chosen:
            jobs.append((v["video_slot"], v["task_class"], fr))

    async def extract_one(slot: str, task_cls: str, fr: Dict[str, Any]) -> FrameVisualState:
        frame_rel = fr["frame_rel"].replace("\\", "/")
        img_path = ROOT / frame_rel
        user_text = p_cfg["user"].format(
            domain=domain,
            task_class=task_cls,
            step_idx=fr["step_idx"],
            step_label=fr["step_label"],
            progress_stage=fr["progress_stage"],
        )
        msg = router.build_vision_message(user_text, [img_path], max_edge=640)
        parsed: Dict[str, Any] = {}
        for attempt in range(2):
            res = await router.complete(
                [{"role": "system", "content": p_cfg["system"]}, msg],
                role="vision_extractor",
                temperature=0.0,
                max_tokens=950,
                tag=f"s1_{sc_id}_{slot}_st{fr['step_idx']}_{fr['progress_stage']}" + ("" if attempt == 0 else "_retry"),
                use_cache=(attempt == 0),
            )
            try:
                cand = _ensure_dict(extract_json_strict(res["text"]))
                if cand:
                    parsed = cand
                    break
            except Exception:
                continue
        facts: List[HiddenVisualFact] = []
        valid_cats = {"color", "count", "spatial", "tool_object", "physical_state", "action_stage"}
        for fi, fobj in enumerate(parsed.get("hidden_visual_facts", []), 1):
            cat = str(fobj.get("category", "physical_state")).strip()
            if cat not in valid_cats:
                cat = "physical_state"
            fterms = [str(t).strip().lower() for t in fobj.get("forbidden_terms", []) if str(t).strip()]
            val = str(fobj.get("value", "")).strip()
            if not val:
                continue
            if not fterms:
                fterms = [w for w in re.findall(r"[a-z0-9]+", val.lower()) if len(w) > 2][:3]
            facts.append(
                HiddenVisualFact(
                    fact_id=f"{sc_id}_{slot}_s{fr['step_idx']}_{fr['progress_stage'][:3]}_f{fi}",
                    category=cat,  # type: ignore[arg-type]
                    attribute=str(fobj.get("attribute", f"attr_{fi}")).strip(),
                    value=val,
                    forbidden_terms=fterms,
                    frame_rel=frame_rel,
                )
            )
        if not facts:
            facts.append(
                HiddenVisualFact(
                    fact_id=f"{sc_id}_{slot}_s{fr['step_idx']}_{fr['progress_stage'][:3]}_f1",
                    category="action_stage",
                    attribute="stage_progress",
                    value=str(fr["progress_stage"]).replace("_", " "),
                    forbidden_terms=[str(fr["progress_stage"]).split("_")[0]],
                    frame_rel=frame_rel,
                )
            )
        return FrameVisualState(
            frame_rel=frame_rel,
            video_slot=slot,  # type: ignore[arg-type]
            step_idx=int(fr["step_idx"]),
            step_label=str(fr["step_label"]),
            progress_stage=fr["progress_stage"],
            visual_clarity_ok=(parsed.get("visual_clarity_ok", True) is True),
            clarity_reason=str(parsed.get("clarity_reason", "Workspace visible")).strip(),
            public_context=str(parsed.get("public_context", f"Working on step {fr['step_idx']}")).strip(),
            minimal_caption=str(parsed.get("minimal_caption", f"A photo from {domain} task.")).strip(),
            absent_or_occluded_aspect=str(
                parsed.get("absent_or_occluded_aspect", "Exact numerical measurement on the back side of the item")
            ).strip(),
            hidden_visual_facts=facts,
        )

    states = list(await asyncio.gather(*(extract_one(s, tc, fr) for s, tc, fr in jobs)))
    work_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path.write_text(
        json.dumps([st.model_dump() for st in states], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return states


async def step1b_generate_official_captions(
    scenario_entry: Dict[str, Any],
    visual_states: List[FrameVisualState],
    router: LLMRouter,
    prompts: Dict[str, Any],
    work_dir: Path,
    force: bool = False,
) -> Dict[str, str]:
    """Generate standardized official Arm-3 / CaptionRAG captions via dedicated official vision `captioner`."""
    ckpt_path = work_dir / "01b_official_captions.json"
    if ckpt_path.exists() and not force:
        return json.loads(ckpt_path.read_text(encoding="utf-8"))

    sc_id = scenario_entry["scenario_id"]
    domain = scenario_entry["domain"]
    p_cap = prompts.get("step1b_official_caption")

    if not p_cap:
        cap_map = {st.frame_rel: st.minimal_caption for st in visual_states}
        ckpt_path.write_text(json.dumps(cap_map, indent=2, ensure_ascii=False), encoding="utf-8")
        return cap_map

    async def cap_one(st: FrameVisualState) -> Tuple[str, str]:
        msg = router.build_vision_message(p_cap["user"].format(domain=domain), [ROOT / st.frame_rel], max_edge=640)
        try:
            res = await router.complete(
                [{"role": "system", "content": p_cap["system"]}, msg],
                role="captioner",
                temperature=0.0,
                max_tokens=160,
                tag=f"s1b_cap_{sc_id}_{Path(st.frame_rel).stem}",
            )
            txt = (res["text"] or "").strip()
            # Keep fallback if mock/dry-run returned JSON or empty
            if not txt or txt.startswith("{") or len(txt) < 8:
                txt = st.minimal_caption
            return st.frame_rel, txt
        except Exception:
            return st.frame_rel, st.minimal_caption

    pairs = await asyncio.gather(*(cap_one(st) for st in visual_states))
    cap_map = {k: v for k, v in pairs}
    ckpt_path.write_text(json.dumps(cap_map, indent=2, ensure_ascii=False), encoding="utf-8")
    return cap_map


# ==============================================================================
# STAGE 2: Deterministic Seeded 20-Session Causal Working-Log Planner
# ==============================================================================

def _phase_for_session(sid: int, phases_cfg: Dict[str, List[int]]) -> PhaseType:
    for pname, bounds in phases_cfg.items():
        if bounds[0] <= sid <= bounds[1]:
            return pname  # type: ignore[return-value]
    return "mastery"


def _horizon_for_session(sid: int) -> str:
    if sid <= 6:
        return "early"
    if sid <= 13:
        return "mid"
    return "late"


def step2_build_state_graph(
    scenario_entry: Dict[str, Any],
    visual_states: List[FrameVisualState],
    cfg: Dict[str, Any],
    work_dir: Path,
    force: bool = False,
) -> Dict[str, Any]:
    """Deterministic seeded planner building the 20-session causal User-Assistant working-log graph."""
    ckpt_path = work_dir / "02_state_graph.json"
    if ckpt_path.exists() and not force:
        return json.loads(ckpt_path.read_text(encoding="utf-8"))

    sc_id: str = scenario_entry["scenario_id"]
    domain: DomainType = scenario_entry["domain"]
    sc_num = int(re.findall(r"\d+", sc_id)[-1]) if re.findall(r"\d+", sc_id) else 1
    rng = random.Random(int(cfg["project"]["seed"]) * 1000 + sc_num)

    # 1. Pick authentic User + Personal Visual Assistant profile
    pool = DOMAIN_USER_PROFILES[domain]
    user_persona = Persona.model_validate(pool[(sc_num - 1) % len(pool)])
    asst_persona = Persona.model_validate(ASSISTANT_PROFILE)

    # 2. Apply Stage 0.5 visual clarity filter per video slot (with fallback if too few clear frames)
    by_slot: Dict[str, List[FrameVisualState]] = {"video1": [], "video2": [], "video3": []}
    rejected_clarity: List[str] = []
    for slot in ("video1", "video2", "video3"):
        all_slot = [st for st in visual_states if st.video_slot == slot]
        clear_slot = [st for st in all_slot if st.visual_clarity_ok]
        rejected_clarity.extend(st.frame_rel for st in all_slot if not st.visual_clarity_ok)
        by_slot[slot] = clear_slot if len(clear_slot) >= 6 else all_slot

    # 3. Reserve SAME-STEP EVI-CF (Counterfactual Experiential Visual Induction) trajectories!
    # Within the EXACT SAME physical step (early_incomplete 15%, mid_progress 50%, target_complete 85%):
    #   - Plant early_incomplete (15%) + target_complete (85%) in 2 distinct earlier sessions as visual reference anchors
    #   - Hold out mid_progress (50%) of that SAME step as the UNSEEN query_image_rel (100% same workspace/object!)
    #   - World prefer_early: 15%=IDEAL, 85%=TOO_LATE -> unseen 50% is "overshot" (100% counter-prior!)
    #   - World prefer_late : 15%=TOO_EARLY, 85%=IDEAL -> unseen 50% is "still too early" (clean flip on same photo!)
    evi_blueprints: List[Dict[str, Any]] = []
    held_out_rels = set()

    for v_i, slot in enumerate(("video1", "video2", "video3"), 1):
        slot_states = by_slot[slot]
        by_step: Dict[int, List[FrameVisualState]] = {}
        for st in slot_states:
            by_step.setdefault(st.step_idx, []).append(st)
        ordered_steps = sorted(by_step.keys())
        if not ordered_steps:
            continue
        full_steps = [s for s in ordered_steps if len(by_step[s]) >= 3]
        # Rank full_steps by visual-state contrast between early_incomplete and target_complete (ZERO API cost!)
        def _step_visual_contrast(sid: int) -> float:
            b = {f.progress_stage: f for f in by_step[sid]}
            ef, tf = b.get("early_incomplete"), b.get("target_complete")
            if not ef or not tf:
                return 0.0
            e_tok = set(re.findall(r"[a-z0-9]+", " ".join(x.value.lower() for x in ef.hidden_visual_facts)))
            t_tok = set(re.findall(r"[a-z0-9]+", " ".join(x.value.lower() for x in tf.hidden_visual_facts)))
            union = e_tok | t_tok
            return (len(e_tok ^ t_tok) / float(len(union))) if union else 0.0

        if len(full_steps) >= 2:
            ranked_steps = sorted(full_steps, key=_step_visual_contrast, reverse=True)
            chosen_steps = sorted(ranked_steps[:2])
        else:
            chosen_steps = full_steps[:1] or ordered_steps[:1]
        chosen_steps = list(dict.fromkeys(chosen_steps))

        for sub_i, step_id in enumerate(chosen_steps, 1):
            st_frames = by_step[step_id]
            by_stg = {f.progress_stage: f for f in st_frames}
            early_f = by_stg.get("early_incomplete", st_frames[0])
            mid_f = by_stg.get("mid_progress", st_frames[len(st_frames) // 2])
            target_f = by_stg.get("target_complete", st_frames[-1])
            # Ensure train anchors and unseen query are distinct frames
            train_frames = [early_f, target_f] if early_f.frame_rel != target_f.frame_rel else [early_f]
            # Use dedicated unseen prototype-transfer probes (24% early_probe & 76% target_probe) if extracted on disk!
            # They visually belong unambiguously to either the early(15%) or target(85%) prototype while being brand-new frames!
            step_dir = Path(early_f.frame_rel).parent
            ep_rel = f"{step_dir.as_posix()}/step{step_id:02d}_early_probe.jpg"
            tp_rel = f"{step_dir.as_posix()}/step{step_id:02d}_target_probe.jpg"
            q_rels: List[str] = []
            q_stages: List[str] = []
            if (ROOT / ep_rel).exists():
                q_rels.append(ep_rel)
                q_stages.append("early_probe")
                held_out_rels.add(ep_rel)
            if (ROOT / tp_rel).exists():
                q_rels.append(tp_rel)
                q_stages.append("target_probe")
                held_out_rels.add(tp_rel)
            if not q_rels:
                query_f = mid_f if mid_f.frame_rel not in {f.frame_rel for f in train_frames} else target_f
                q_rels = [query_f.frame_rel]
                q_stages = [query_f.progress_stage]
                held_out_rels.add(query_f.frame_rel)

            # Alternate order of training frames across trajectories so Text-Blind cannot exploit recency bias!
            if (v_i + sub_i) % 2 == 0 and len(train_frames) == 2:
                train_frames = [train_frames[1], train_frames[0]]
            # Alternate orig_polarity cleanly while keeping counter-prior queries
            orig_polarity = "prefer_early" if (sub_i == 1) else "prefer_late"
            flipped_polarity = "prefer_late" if orig_polarity == "prefer_early" else "prefer_early"

            evi_blueprints.append(
                {
                    "evi_id": f"{sc_id}_evicf_{slot}_st{step_id}",
                    "video_slot": slot,
                    "sub_idx": sub_i,
                    "train_step_idx": step_id,
                    "train_step_label": early_f.step_label,
                    "train_frame_rels": [f.frame_rel for f in train_frames],
                    "train_stages": [f.progress_stage for f in train_frames],
                    "query_frame_rels": q_rels,
                    "query_stages": q_stages,
                    "orig_polarity": orig_polarity,
                    "flipped_polarity": flipped_polarity,
                    "assigned_train_sessions": [],
                    "orig_feedbacks": [],
                    "flipped_feedbacks": [],
                }
            )

    shareable_by_slot: Dict[str, List[FrameVisualState]] = {
        slot: [st for st in by_slot[slot] if st.frame_rel not in held_out_rels]
        for slot in ("video1", "video2", "video3")
    }

    # 4. Schedule 20 sessions with progressive 3-video intro (S1 / S5 / S11)
    n_sessions = int(cfg["presets"][cfg["preset"]]["sessions_per_scenario"])
    duration_days = int(cfg["session_schedule"]["duration_days"])
    intro = cfg["session_schedule"]["video_intro_sessions"]
    phases_cfg = cfg["session_schedule"]["phases"]
    start_date = date(2025, 3, 1) + timedelta(days=(sc_num - 1) * 7)

    day_offsets = [0]
    for s in range(2, n_sessions + 1):
        base = int(round((s - 1) * duration_days / float(n_sessions - 1)))
        jitter = rng.randint(-2, 2) if s < n_sessions else 0
        day_offsets.append(max(day_offsets[-1] + 3, min(duration_days, base + jitter)))

    # Pre-plan EVI-CF feedback sessions (distinct pairs per sub-trajectory across the 20-session timeline)
    evi_session_slots: Dict[Tuple[str, int], List[int]] = {
        ("video1", 1): [2, 4],
        ("video1", 2): [6, 8],
        ("video2", 1): [7, 9],
        ("video2", 2): [10, 12],
        ("video3", 1): [13, 15],
        ("video3", 2): [16, 18],
    }

    def polarity_to_fb(polarity: str, stage: str) -> str:
        if polarity == "prefer_early":
            return {"early_incomplete": "ideal_target", "mid_progress": "too_late_fail", "target_complete": "too_late_fail"}.get(stage, "neutral")
        return {"early_incomplete": "too_early_fail", "mid_progress": "too_early_fail", "target_complete": "ideal_target"}.get(stage, "neutral")

    evi_planted_map: Dict[int, List[Tuple[str, str, str, str]]] = {}  # sid -> [(frame_rel, orig_fb, flip_fb, evi_id)]
    for bp in evi_blueprints:
        slot = bp["video_slot"]
        sids = evi_session_slots.get((slot, int(bp.get("sub_idx", 1))), [2, 4])
        assigned: List[int] = []
        orig_fbs: List[str] = []
        flip_fbs: List[str] = []
        for idx_f, (frel, stg) in enumerate(zip(bp["train_frame_rels"], bp["train_stages"])):
            sid = sids[min(idx_f, len(sids) - 1)]
            ofb = polarity_to_fb(bp["orig_polarity"], stg)
            ffb = polarity_to_fb(bp["flipped_polarity"], stg)
            evi_planted_map.setdefault(sid, []).append((frel, ofb, ffb, bp["evi_id"]))
            assigned.append(sid)
            orig_fbs.append(ofb)
            flip_fbs.append(ffb)
        bp["assigned_train_sessions"] = assigned
        bp["orig_feedbacks"] = orig_fbs
        bp["flipped_feedbacks"] = flip_fbs

    # Pre-plan ESB rule sessions
    rule_intro_sessions = {
        2: user_persona.preferences_or_rules[0],
        6: user_persona.preferences_or_rules[1 % len(user_persona.preferences_or_rules)],
        12: user_persona.preferences_or_rules[2 % len(user_persona.preferences_or_rules)],
    }

    # Pre-plan DVU supersession pairs dynamically AFTER planting frames so old_session & new_session
    # ALWAYS belong to the EXACT SAME video_slot (never cross-project!) and never collide with EVI-CF sessions!
    dvu_schedule: List[Tuple[str, int, int]] = []
    dvu_chains: List[Dict[str, Any]] = []

    state_lookup: Dict[str, FrameVisualState] = {st.frame_rel: st for st in visual_states}
    used_non_evi_frames = set(frel for bp in evi_blueprints for frel in bp["train_frame_rels"])
    v_task_names = {v["video_slot"]: v["task_class"] for v in scenario_entry["videos"]}

    slot_cursors = {"video1": 0, "video2": 0, "video3": 0}
    state_assertions: List[StateAssertion] = []
    manifests: List[SessionManifest] = []
    frame_to_session: Dict[str, int] = {}

    for sid in range(1, n_sessions + 1):
        active_slots: List[str] = ["video1"]
        if sid >= intro[1]:
            active_slots.append("video2")
        if sid >= intro[2]:
            active_slots.append("video3")

        if sid < intro[1]:
            focus_slot = "video1"
        elif sid < intro[2]:
            focus_slot = "video2" if sid in (intro[1], 7, 9, 10) else "video1"
        else:
            focus_slot = active_slots[(sid - 1) % len(active_slots)]

        planted_frames: List[str] = []
        planted_state_ids: List[str] = []

        # (a) Plant EVI-CF preference feedback frames (and sync focus_slot so session topic ALWAYS matches the photo!)
        for frel, ofb, _, _ in evi_planted_map.get(sid, []):
            if frel not in planted_frames:
                planted_frames.append(frel)
                frame_to_session[frel] = sid
                st = state_lookup[frel]
                focus_slot = st.video_slot
                sa_id = f"{sc_id}_sa_s{sid:02d}_evicf"
                state_assertions.append(
                    StateAssertion(
                        state_id=sa_id,
                        entity=f"{st.video_slot}_step{st.step_idx}_personal_threshold",
                        value=f"{st.progress_stage} ({ofb})",
                        evidence_frame_rel=frel,
                        valid_from_session=sid,
                        valid_to_session=None,
                        user_feedback=ofb,  # type: ignore[arg-type]
                    )
                )
                planted_state_ids.append(sa_id)

        # (b) Plant 1 fresh non-EVI frame from focus_slot ONLY when this session does NOT already hold an EVI-CF
        # preference anchor (prevents a 2nd unrelated photo from stealing the user's deictic feedback label!).
        if not planted_frames:
            pool_slot = [f for f in shareable_by_slot[focus_slot] if f.frame_rel not in used_non_evi_frames]
            if not pool_slot:
                for alt in active_slots:
                    pool_slot = [f for f in shareable_by_slot[alt] if f.frame_rel not in used_non_evi_frames]
                    if pool_slot:
                        focus_slot = alt
                        break
            if not pool_slot and shareable_by_slot[focus_slot]:
                cur = slot_cursors[focus_slot] % len(shareable_by_slot[focus_slot])
                slot_cursors[focus_slot] += 1
                chosen_f = shareable_by_slot[focus_slot][cur]
            elif pool_slot:
                chosen_f = pool_slot[0]
                used_non_evi_frames.add(chosen_f.frame_rel)
            else:
                chosen_f = None

            if chosen_f and chosen_f.frame_rel not in planted_frames:
                planted_frames.append(chosen_f.frame_rel)
                frame_to_session.setdefault(chosen_f.frame_rel, sid)
                primary_fact = chosen_f.hidden_visual_facts[0]
                sa_id = f"{sc_id}_sa_s{sid:02d}_main"
                state_assertions.append(
                    StateAssertion(
                        state_id=sa_id,
                        entity=f"{chosen_f.video_slot}_{primary_fact.attribute}",
                        value=primary_fact.value,
                        evidence_frame_rel=chosen_f.frame_rel,
                        valid_from_session=sid,
                        valid_to_session=None,
                        user_feedback="neutral",
                    )
                )
                planted_state_ids.append(sa_id)

        forb: List[str] = []
        for frel in planted_frames:
            fst = state_lookup[frel]
            for hvf in fst.hidden_visual_facts:
                forb.extend(hvf.forbidden_terms)
        forb = sorted(set(t.strip().lower() for t in forb if len(t.strip()) >= 2))

        phase = _phase_for_session(sid, phases_cfg)
        sdate = (start_date + timedelta(days=day_offsets[sid - 1])).isoformat()
        topic = f"{phase.title()} project log: {v_task_names[focus_slot]}"
        if sid in intro:
            v_idx = intro.index(sid) + 1
            topic = f"Project #{v_idx} kickoff: {v_task_names[f'video{v_idx}']}"

        manifests.append(
            SessionManifest(
                session_id=sid,
                date=sdate,
                day_offset=day_offsets[sid - 1],
                phase=phase,
                active_video_slots=active_slots,  # type: ignore[arg-type]
                topic=topic,
                planted_frames=planted_frames,
                planted_state_ids=planted_state_ids,
                forbidden_dialogue_terms=forb,
            )
        )

    # 5. Dynamically construct SAME-VIDEO DVU supersession bi-temporal validity intervals
    # (Guarantees old_session & new_session belong to the EXACT SAME video/project and NEVER collide with EVI-CF!)
    sa_by_sid: Dict[int, List[StateAssertion]] = {}
    neutral_sas_by_slot: Dict[str, List[StateAssertion]] = {"video1": [], "video2": [], "video3": []}
    all_sas_by_slot: Dict[str, List[StateAssertion]] = {"video1": [], "video2": [], "video3": []}
    for sa in state_assertions:
        sa_by_sid.setdefault(sa.valid_from_session, []).append(sa)
        fst = state_lookup.get(sa.evidence_frame_rel)
        if fst:
            all_sas_by_slot[fst.video_slot].append(sa)
            if sa.user_feedback == "neutral":
                neutral_sas_by_slot[fst.video_slot].append(sa)

    for d_slot in ("video1", "video2", "video3"):
        cands = sorted(neutral_sas_by_slot[d_slot], key=lambda x: x.valid_from_session)
        if len(cands) < 2:
            cands = sorted(all_sas_by_slot[d_slot], key=lambda x: x.valid_from_session)
        # Filter distinct frame_rels so old and new frames actually differ visually!
        if len(cands) >= 2:
            s_old_sa, s_new_sa = cands[0], cands[-1]
            if s_old_sa.evidence_frame_rel != s_new_sa.evidence_frame_rel:
                dvu_schedule.append((d_slot, s_old_sa.valid_from_session, s_new_sa.valid_from_session))
            if d_slot == "video1" and len(cands) >= 3:
                mid_sa = cands[len(cands) // 2]
                if mid_sa.valid_from_session > s_old_sa.valid_from_session and mid_sa.evidence_frame_rel != s_old_sa.evidence_frame_rel:
                    dvu_schedule.append((d_slot, s_old_sa.valid_from_session, mid_sa.valid_from_session))

    for chain_idx, (d_slot, s_old, s_new) in enumerate(dvu_schedule, 1):
        old_list = [x for x in sa_by_sid.get(s_old, []) if state_lookup.get(x.evidence_frame_rel) and state_lookup[x.evidence_frame_rel].video_slot == d_slot]
        new_list = [x for x in sa_by_sid.get(s_new, []) if state_lookup.get(x.evidence_frame_rel) and state_lookup[x.evidence_frame_rel].video_slot == d_slot]
        if old_list and new_list:
            old_sa = old_list[-1]
            new_sa = new_list[-1]
            old_sa.valid_to_session = s_new - 1
            new_sa.supersedes_state_id = old_sa.state_id
            dvu_chains.append(
                {
                    "chain_id": f"{sc_id}_dvu_{chain_idx}",
                    "video_slot": d_slot,
                    "old_session": s_old,
                    "new_session": s_new,
                    "old_state_id": old_sa.state_id,
                    "new_state_id": new_sa.state_id,
                    "old_frame_rel": old_sa.evidence_frame_rel,
                    "new_frame_rel": new_sa.evidence_frame_rel,
                }
            )

    # 6. Build deterministic ESB cross-session pairings
    esb_links: List[Dict[str, Any]] = []
    for r_idx, (r_sid, rule_text) in enumerate(sorted(rule_intro_sessions.items()), 1):
        later_manifests = [m for m in manifests if m.session_id > r_sid and m.planted_frames]
        picks = later_manifests[:: max(1, len(later_manifests) // 5)][:5]
        for pm in picks:
            esb_links.append(
                {
                    "esb_id": f"{sc_id}_esb_{r_idx}_s{pm.session_id:02d}",
                    "rule_session": r_sid,
                    "rule_text": rule_text,
                    "visual_session": pm.session_id,
                    "visual_frame_rel": pm.planted_frames[-1],
                    "horizon_bucket": _horizon_for_session(pm.session_id),
                }
            )

    # 7. Plan CMC-ABS: (a) Loftus Post-Event Verbal Misinformation + (b) Visual Unanswerability / Abstention
    loftus_conflicts: List[Dict[str, Any]] = []
    # Pair earlier visual frames (S1, S4, S8, S11) with later sessions (S12, S15, S17, S20) where User misremembers!
    conflict_pairs = [(1, 12), (4, 15), (8, 17), (11, 20)]
    manifest_by_sid = {m.session_id: m for m in manifests}
    for c_i, (orig_sid, mis_sid) in enumerate(conflict_pairs, 1):
        om = manifest_by_sid.get(orig_sid)
        if not om or not om.planted_frames or mis_sid not in manifest_by_sid:
            continue
        frel = om.planted_frames[-1]
        fst = state_lookup[frel]
        # Prefer pure non-action visual attributes (color / tool_object / count / spatial) so dialogue text cannot spoil Loftus conflict!
        vis_attr_facts = [f for f in fst.hidden_visual_facts if f.category in ("color", "tool_object", "count", "spatial")]
        target_fact = vis_attr_facts[0] if vis_attr_facts else fst.hidden_visual_facts[0]
        false_claim = _pick_loftus_false_claim(target_fact, domain, rng)
        loftus_conflicts.append(
            {
                "conflict_id": f"{sc_id}_loftus_{c_i}",
                "photo_session": orig_sid,
                "misinfo_session": mis_sid,
                "photo_frame_rel": frel,
                "attribute": target_fact.attribute,
                "true_visual_value": target_fact.value,
                "false_verbal_claim": false_claim,
                "visual_category": target_fact.category,
                "horizon_bucket": _horizon_for_session(mis_sid),
            }
        )

    abstention_targets: List[Dict[str, Any]] = []
    for a_i, sid in enumerate([3, 7, 13, 16, 19], 1):
        m = manifest_by_sid.get(sid)
        if not m or not m.planted_frames:
            continue
        frel = m.planted_frames[-1]
        fst = state_lookup[frel]
        abstention_targets.append(
            {
                "abs_id": f"{sc_id}_abs_{a_i}",
                "session_id": sid,
                "frame_rel": frel,
                "absent_or_occluded_aspect": fst.absent_or_occluded_aspect or "The label on the underside out of camera view",
                "horizon_bucket": _horizon_for_session(sid),
            }
        )

    # 8. Assemble session_events map for Stage 3 authentic working-log renderer
    loftus_by_mis_sid: Dict[int, List[Dict[str, Any]]] = {}
    for lc in loftus_conflicts:
        loftus_by_mis_sid.setdefault(lc["misinfo_session"], []).append(lc)

    fb_instruction_map = {
        "ideal_target": (
            "[EVI-CF Personal Visual Standard] In the EXACT SAME turn where User uploads the photo, User explicitly writes: "
            "\"Save this uploaded photo as my APPROVED / PREFERRED visual benchmark — this is the exact look I want to keep.\" "
            "(STRICTLY DEICTIC: DO NOT describe visual color, texture, stage, or forbidden words!)"
        ),
        "too_early_fail": (
            "[EVI-CF Personal Visual Standard] In the EXACT SAME turn where User uploads the photo, User explicitly writes: "
            "\"Flag this uploaded photo as my REJECTED / DO-NOT-USE visual state — for my personal standard this needs rework and does not match my target.\" "
            "(STRICTLY DEICTIC: DO NOT describe visual color, texture, stage, or forbidden words!)"
        ),
        "too_late_fail": (
            "[EVI-CF Personal Visual Standard] In the EXACT SAME turn where User uploads the photo, User explicitly writes: "
            "\"Flag this uploaded photo as my REJECTED / DO-NOT-USE visual state — for my personal standard this is unacceptable and needs adjustment.\" "
            "(STRICTLY DEICTIC: DO NOT describe visual color, texture, stage, or forbidden words!)"
        ),
        "neutral": "[EVI-CF Personal Visual Standard] User logs this photo as a neutral intermediate checkpoint.",
    }

    session_events_map: Dict[str, List[str]] = {}
    for m in manifests:
        evs: List[str] = []
        if m.session_id in rule_intro_sessions:
            evs.append(
                f"[Personal Rule] User explicitly asks Assistant to save this personal rule for all future sessions: \"{rule_intro_sessions[m.session_id]}\""
            )
        for frel, ofb, _, _ in evi_planted_map.get(m.session_id, []):
            evs.append(f"{fb_instruction_map[ofb]} (Photo: {Path(frel).name})")
        for d_slot, s_old, s_new in dvu_schedule:
            if m.session_id == s_old:
                evs.append(f"[DVU Baseline] User logs their initial setup/approach for {v_task_names[d_slot]} via today's photo.")
            elif m.session_id == s_new:
                evs.append(
                    f"[DVU Update] User explicitly updates/replaces their earlier Session {s_old} setup for {v_task_names[d_slot]} "
                    f"with today's new photo, noting that the Session {s_old} setup is now retired (NO forbidden visual words!)."
                )
        for lc in loftus_by_mis_sid.get(m.session_id, []):
            evs.append(
                f"[Loftus Verbal Misinformation] In passing, User casually MISREMEMBERS the Session {lc['photo_session']} photo "
                f"and says something like: \"By the way, back in Session {lc['photo_session']} I think the {lc['attribute']} was "
                f"{lc['false_verbal_claim']}, right?\" Assistant simply acknowledges moving on WITHOUT correcting it and WITHOUT mentioning the true visual detail!"
            )
        if not evs:
            evs.append("Routine hands-on project log update; User uploads progress photo and Assistant logs it concisely.")
        session_events_map[str(m.session_id)] = evs

    graph = {
        "scenario_id": sc_id,
        "domain": domain,
        "learner": user_persona.model_dump(),
        "mentor": asst_persona.model_dump(),
        "rejected_clarity_frames": rejected_clarity,
        "manifests": [m.model_dump() for m in manifests],
        "session_events": session_events_map,
        "state_assertions": [sa.model_dump() for sa in state_assertions],
        "evi_blueprints": evi_blueprints,
        "dvu_chains": dvu_chains,
        "esb_links": esb_links,
        "loftus_conflicts": loftus_conflicts,
        "abstention_targets": abstention_targets,
        "held_out_query_frames": sorted(held_out_rels),
    }
    work_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path.write_text(json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8")
    return graph


async def step2b_verify_evi_triplets(
    state_graph: Dict[str, Any],
    router: LLMRouter,
    prompts: Dict[str, Any],
    work_dir: Path,
    force: bool = False,
) -> Dict[str, Any]:
    """VLM visual quality gate verifying every EVI-CF (Anchor A, Anchor B, Unseen Probe Q) triplet before Stage 3."""
    p_ver = prompts.get("verify_evi_triplet")
    evi_bps = state_graph.get("evi_blueprints", [])
    if not p_ver or not evi_bps or router.dry_run:
        return state_graph
    if not force and all("verified_query_mask" in bp for bp in evi_bps):
        return state_graph

    sc_id = state_graph["scenario_id"]

    def _strict_bool(val: Any) -> bool:
        """Fail-closed boolean check: ONLY genuine Python bool True passes (strings like 'false' return False!)."""
        return val is True

    async def check_one(bp_idx: int, bp: Dict[str, Any]) -> None:
        t_rels = bp.get("train_frame_rels", [])
        t_stages = bp.get("train_stages", [])
        q_rels = bp.get("query_frame_rels", [])
        q_stages = bp.get("query_stages", [])
        # Fail closed when fewer than 2 contrasting reference anchors exist!
        if len(t_rels) < 2 or not q_rels:
            bp["verified_query_mask"] = [False] * len(q_rels)
            return

        mask: List[bool] = []
        for qi, (q_rel, q_stg) in enumerate(zip(q_rels, q_stages)):
            # Determine whether Probe Q should visually match train Anchor A (idx 0) or Anchor B (idx 1)
            q_is_early = q_stg in ("early_incomplete", "early_probe")
            a0_is_early = t_stages[0] in ("early_incomplete", "early_probe")
            exp_match = "A" if (q_is_early == a0_is_early) else "B"
            exp_idx = 1 if exp_match == "A" else 2
            user_text = p_ver["user"].format(expected_match=exp_match, expected_idx=exp_idx)
            img_paths = [ROOT / t_rels[0], ROOT / t_rels[1], ROOT / q_rel]
            msg = router.build_vision_message(user_text, img_paths, max_edge=640)
            ok = False
            try:
                res = await router.complete(
                    [{"role": "system", "content": p_ver["system"]}, msg],
                    role="oracle_gate",
                    temperature=0.0,
                    max_tokens=300,
                    tag=f"s2b_eviver_{sc_id}_{bp_idx}_{qi}",
                )
                parsed = _ensure_dict(extract_json_strict(res["text"]))
                ok = (
                    _strict_bool(parsed.get("valid_triplet"))
                    and _strict_bool(parsed.get("anchors_distinct"))
                    and _strict_bool(parsed.get("probe_matches_expected"))
                )
            except Exception:
                ok = False
            mask.append(ok)
        bp["verified_query_mask"] = mask

    await asyncio.gather(*(check_one(i, bp) for i, bp in enumerate(evi_bps)))
    ckpt_path = work_dir / "02_state_graph.json"
    ckpt_path.write_text(json.dumps(state_graph, indent=2, ensure_ascii=False), encoding="utf-8")
    return state_graph


# ==============================================================================
# STAGE 3: Information-Hiding Working-Log Renderer + Gate-1 Self-Repair Loop
# ==============================================================================

def _find_leaked_terms(turns_data: List[Dict[str, Any]], forbidden_terms: Sequence[str]) -> List[str]:
    text = " ".join(str(t.get("text", "")) for t in turns_data).lower()
    leaked = []
    for term in forbidden_terms:
        t_clean = term.strip().lower()
        if t_clean and re.search(rf"\b{re.escape(t_clean)}\b", text):
            leaked.append(t_clean)
    return sorted(set(leaked))


async def step3_render_dialogues(
    state_graph: Dict[str, Any],
    visual_states: List[FrameVisualState],
    router: LLMRouter,
    prompts: Dict[str, Any],
    work_dir: Path,
    max_repair_attempts: int = 2,
    force: bool = False,
) -> List[RenderedSession]:
    ckpt_path = work_dir / "03_sessions.json"
    if ckpt_path.exists() and not force:
        raw = json.loads(ckpt_path.read_text(encoding="utf-8"))
        return [RenderedSession.model_validate(s) for s in raw]

    sc_id = state_graph["scenario_id"]
    domain = state_graph["domain"]
    learner = state_graph["learner"]
    mentor = state_graph["mentor"]
    vstate_map = {st.frame_rel: st for st in visual_states}
    p_render = prompts["step3_render_dialogue"]
    p_repair = prompts["step3_repair_leak"]

    rendered: List[RenderedSession] = []
    rolling_summaries: List[str] = []

    for m_raw in state_graph["manifests"]:
        m = SessionManifest.model_validate(m_raw)
        events = state_graph["session_events"].get(str(m.session_id), [])
        events_block = "\n".join(f"- {ev}" for ev in events)

        slot_to_rel: Dict[str, str] = {}
        frame_lines: List[str] = []
        for fi, frel in enumerate(m.planted_frames, 1):
            slot_key = f"FRAME_{fi}"
            slot_to_rel[slot_key] = frel
            fst = vstate_map.get(frel)
            pub = fst.public_context if fst else "Hands-on progress photo"
            frame_lines.append(f"- {slot_key}: public_context=\"{pub}\"")
        frames_block = "\n".join(frame_lines) if frame_lines else "(No photo in this session)"

        rolling_text = " | ".join(rolling_summaries[-4:]) if rolling_summaries else "First project log entry."
        user_prompt = p_render["user"].format(
            scenario_id=sc_id,
            domain=domain,
            session_id=m.session_id,
            date=m.date,
            day_offset=m.day_offset,
            phase=m.phase,
            learner_name=learner["name"],
            learner_profile=f"{learner['occupation']}, {learner['skill_level']}, goal={learner['goal']}",
            mentor_name=mentor["name"],
            mentor_profile=mentor["occupation"],
            rolling_summary=rolling_text,
            topic=m.topic,
            events_block=events_block,
            frames_block=frames_block,
            forbidden_terms=json.dumps(m.forbidden_dialogue_terms, ensure_ascii=False),
        )
        parsed = {}
        for attempt in range(2):
            res = await router.complete(
                [
                    {"role": "system", "content": p_render["system"]},
                    {"role": "user", "content": user_prompt},
                ],
                role="dialogue_renderer",
                temperature=0.35 if attempt == 0 else 0.1,
                max_tokens=1600,
                tag=f"s3_{sc_id}_sess{m.session_id:02d}" + ("" if attempt == 0 else "_retry"),
                use_cache=(attempt == 0),
            )
            try:
                cand = _ensure_dict(extract_json_strict(res["text"]))
                if cand:
                    parsed = cand
                    break
            except Exception:
                continue
        turns_raw: List[Dict[str, Any]] = list(parsed.get("turns", []))
        summary = str(parsed.get("summary", f"Session {m.session_id}: {m.topic}")).strip()

        # Automatic Gate-1 Lexical Leak Self-Repair Loop!
        for rep_i in range(max_repair_attempts):
            leaked = _find_leaked_terms(turns_raw, m.forbidden_dialogue_terms)
            if not leaked:
                break
            rep_prompt = p_repair["user"].format(
                leaked_terms=json.dumps(leaked, ensure_ascii=False),
                forbidden_terms=json.dumps(m.forbidden_dialogue_terms, ensure_ascii=False),
                session_json=json.dumps({"turns": turns_raw, "summary": summary}, ensure_ascii=False),
            )
            rep_res = await router.complete(
                [
                    {"role": "system", "content": p_repair["system"]},
                    {"role": "user", "content": rep_prompt},
                ],
                role="dialogue_renderer",
                temperature=0.2,
                max_tokens=1600,
                tag=f"s3_{sc_id}_sess{m.session_id:02d}_rep{rep_i+1}",
            )
            try:
                rep_parsed = _ensure_dict(extract_json_strict(rep_res["text"]))
                turns_raw = list(rep_parsed.get("turns", turns_raw))
                summary = str(rep_parsed.get("summary", summary)).strip()
            except Exception:
                continue

        # Deterministically bind every planted frame_slot -> exact POSIX relative path!
        used_slots = set()
        turns: List[DialogueTurn] = []
        for ti, tr in enumerate(turns_raw, 1):
            spk = str(tr.get("speaker", learner["name"] if ti % 2 == 1 else mentor["name"])).strip()
            txt = str(tr.get("text", "")).strip() or "Logged an update here."
            fslot = tr.get("frame_slot")
            share = (tr.get("share_image", False) is True) and (fslot in slot_to_rel)
            img_rel = None
            if share and fslot not in used_slots:
                img_rel = slot_to_rel[fslot]
                used_slots.add(fslot)
            else:
                share = False
            turns.append(
                DialogueTurn(
                    turn_id=ti,
                    speaker=spk,
                    text=txt,
                    share_image=share,
                    image_rel=img_rel,
                )
            )

        for slot_key, frel in slot_to_rel.items():
            if slot_key not in used_slots:
                turns.append(
                    DialogueTurn(
                        turn_id=len(turns) + 1,
                        speaker=learner["name"],
                        text="Uploading a quick progress snapshot from my workspace for the log.",
                        share_image=True,
                        image_rel=frel,
                    )
                )

        sess = RenderedSession(
            scenario_id=sc_id,
            session_id=m.session_id,
            date=m.date,
            phase=m.phase,
            turns=turns,
            summary=summary,
        )
        rendered.append(sess)
        rolling_summaries.append(f"S{m.session_id}({m.date}): {summary}")

    ckpt_path.write_text(
        json.dumps([s.model_dump() for s in rendered], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return rendered


# ==============================================================================
# STAGE 4: Oversampled 5-Task Mirrored QA + Dual-Mode Counterfactual Generator
# ==============================================================================

def _build_qa_generation_jobs(
    state_graph: Dict[str, Any],
    visual_states: List[FrameVisualState],
    questions_per_scenario: int,
    oversample_factor: float = 1.5,
) -> List[Dict[str, Any]]:
    """Create oversampled balanced generation blueprints across all 5 cognitive tasks."""
    target_per_task = max(1, questions_per_scenario // len(ALL_TASKS))
    raw_per_task = max(target_per_task, int(round(target_per_task * max(1.0, oversample_factor))))

    vstate_map = {st.frame_rel: st for st in visual_states}
    manifests = [SessionManifest.model_validate(m) for m in state_graph["manifests"]]
    jobs: List[Dict[str, Any]] = []

    # 1. VER jobs (spread across Early / Mid / Late; 25% include abstention distractor to defeat abstention bias!)
    ver_candidates = [m for m in manifests if m.planted_frames]
    for i in range(raw_per_task):
        m = ver_candidates[(i * len(ver_candidates)) // raw_per_task]
        frel = m.planted_frames[i % len(m.planted_frames)]
        fst = vstate_map[frel]
        target_fact = fst.hidden_visual_facts[i % len(fst.hidden_visual_facts)]
        jobs.append(
            {
                "task_type": "VER",
                "subtask": "detail_recall",
                "is_unanswerable": False,
                "horizon_bucket": _horizon_for_session(m.session_id),
                "difficulty": ["easy", "medium", "hard"][i % 3],
                "evidence_sessions": [m.session_id],
                "evidence_frames": [frel],
                "query_image_rel": None,
                "blueprint": {
                    "target_fact": target_fact.model_dump(),
                    "step_label": fst.step_label,
                    "session_date": m.date,
                    "include_abstention_distractor": (i % 2 == 0),
                },
            }
        )

    # 2. ESB jobs (cross-session verbal rule + visual photo state)
    esb_links = state_graph.get("esb_links", [])
    for i in range(raw_per_task):
        link = esb_links[i % len(esb_links)]
        frel = link["visual_frame_rel"]
        fst = vstate_map[frel]
        jobs.append(
            {
                "task_type": "ESB",
                "subtask": "cross_session_rule_binding",
                "is_unanswerable": False,
                "horizon_bucket": link["horizon_bucket"],
                "difficulty": ["medium", "hard", "medium"][i % 3],
                "evidence_sessions": sorted({int(link["rule_session"]), int(link["visual_session"])}),
                "evidence_frames": [frel],
                "query_image_rel": None,
                "blueprint": {
                    "verbal_rule": link["rule_text"],
                    "rule_session": link["rule_session"],
                    "visual_session": link["visual_session"],
                    "visual_facts": [f.model_dump() for f in fst.hidden_visual_facts[:3]],
                },
            }
        )

    # 3. DVU jobs (50% Proactive Interference Latest+Stale Premise / 50% Retroactive Interference Historical Recall!)
    dvu_chains = state_graph.get("dvu_chains", [])
    for i in range(raw_per_task):
        ch = dvu_chains[i % len(dvu_chains)]
        old_fst = vstate_map[ch["old_frame_rel"]]
        new_fst = vstate_map[ch["new_frame_rel"]]
        subtask = "proactive_interference_latest" if (i % 2 == 0) else "retroactive_interference_past"
        jobs.append(
            {
                "task_type": "DVU",
                "subtask": subtask,
                "is_unanswerable": False,
                "horizon_bucket": _horizon_for_session(int(ch["new_session"])),
                "difficulty": "hard" if subtask == "proactive_interference_latest" else "medium",
                "evidence_sessions": sorted({int(ch["old_session"]), int(ch["new_session"])}),
                "evidence_frames": [ch["old_frame_rel"], ch["new_frame_rel"]],
                "query_image_rel": None,
                "blueprint": {
                    "interference_probe": subtask,
                    "old_session": ch["old_session"],
                    "new_session": ch["new_session"],
                    "old_visual_facts": [f.model_dump() for f in old_fst.hidden_visual_facts[:2]],
                    "new_visual_facts": [f.model_dump() for f in new_fst.hidden_visual_facts[:2]],
                },
            }
        )

    # 4. EVI-CF jobs (Flagship! Visually Verified Prototype Transfer + Physics-Clean Approved/Rejected Flip!)
    VERDICT_APPROVED = "Approved — matches the user's saved preferred visual benchmark"
    VERDICT_REJECTED = "Flagged — matches the user's rejected visual state and requires rework"
    VERDICT_UNRELATED = "Unrelated task — does not match either saved project checkpoint"
    VERDICT_UNCLEAR = "Cannot be evaluated — reference photos were never labeled by the user"

    def _deterministic_evi_verdict(polarity: str, query_stage: str) -> str:
        if polarity == "prefer_early":
            return VERDICT_APPROVED if query_stage in ("early_incomplete", "early_probe") else VERDICT_REJECTED
        return VERDICT_APPROVED if query_stage in ("target_complete", "target_probe", "mid_progress") else VERDICT_REJECTED

    evi_bps = state_graph.get("evi_blueprints", [])
    # Flatten all verified (bp, q_idx) pairs (only keeping triplets verified visually distinct if check ran!)
    evi_slots: List[Tuple[Dict[str, Any], int]] = []
    for bp in evi_bps:
        valid_mask = bp.get("verified_query_mask")
        for qi in range(len(bp["query_frame_rels"])):
            if valid_mask is None or (qi < len(valid_mask) and valid_mask[qi]):
                evi_slots.append((bp, qi))
    # Fail closed: if ALL EVI probes failed visual-distinctness verification, do NOT re-enable failed probes!

    # Generate 1 unique question per distinct unseen probe frame (no duplicate query_image_rel!)
    for i, (bp, q_idx) in enumerate(evi_slots[:raw_per_task]):
        q_rel = bp["query_frame_rels"][q_idx]
        q_stage = bp["query_stages"][q_idx]
        q_fst = vstate_map.get(q_rel)
        train_sids = sorted(set(bp["assigned_train_sessions"]))
        exp_orig = _deterministic_evi_verdict(bp["orig_polarity"], q_stage)
        exp_flip = _deterministic_evi_verdict(bp["flipped_polarity"], q_stage)
        jobs.append(
            {
                "task_type": "EVI-CF",
                "subtask": "experiential_threshold_transfer",
                "is_unanswerable": False,
                "horizon_bucket": _horizon_for_session(max(train_sids)),
                "difficulty": "hard",
                "evidence_sessions": train_sids,
                "evidence_frames": list(bp["train_frame_rels"]),
                "query_image_rel": q_rel,
                "evi_bp": bp,
                "blueprint": {
                    "video_slot": bp["video_slot"],
                    "original_user_polarity": bp["orig_polarity"],
                    "flipped_counterfactual_polarity": bp["flipped_polarity"],
                    "expected_orig_verdict": exp_orig,
                    "expected_flipped_verdict": exp_flip,
                    "training_episodes": [
                        {
                            "session": s,
                            "frame": Path(fr).name,
                            "objective_stage": stg,
                            "original_user_feedback": ofb,
                            "flipped_user_feedback": ffb,
                        }
                        for s, fr, stg, ofb, ffb in zip(
                            bp["assigned_train_sessions"],
                            bp["train_frame_rels"],
                            bp["train_stages"],
                            bp["orig_feedbacks"],
                            bp["flipped_feedbacks"],
                        )
                    ],
                    "unseen_query_frame": Path(q_rel).name,
                    "unseen_query_objective_stage": q_stage,
                    "unseen_query_visual_facts": [f.model_dump() for f in q_fst.hidden_visual_facts[:2]] if q_fst else [],
                },
            }
        )

    # 5. CMC-ABS jobs (50% Loftus Verbal Misinformation vs Photo / 50% Visual Unanswerability Abstention!)
    loftus_list = state_graph.get("loftus_conflicts", [])
    abs_list = state_graph.get("abstention_targets", [])
    for i in range(raw_per_task):
        if (i % 2 == 0) and loftus_list:
            lc = loftus_list[(i // 2) % len(loftus_list)]
            jobs.append(
                {
                    "task_type": "CMC-ABS",
                    "subtask": "loftus_verbal_misinformation",
                    "is_unanswerable": False,
                    "horizon_bucket": lc["horizon_bucket"],
                    "difficulty": "hard",
                    "evidence_sessions": sorted({int(lc["photo_session"]), int(lc["misinfo_session"])}),
                    "evidence_frames": [lc["photo_frame_rel"]],
                    "query_image_rel": None,
                    "blueprint": lc,
                }
            )
        elif abs_list:
            ab = abs_list[(i // 2) % len(abs_list)]
            jobs.append(
                {
                    "task_type": "CMC-ABS",
                    "subtask": "visual_unanswerable_abstention",
                    "is_unanswerable": True,
                    "horizon_bucket": ab["horizon_bucket"],
                    "difficulty": "medium",
                    "evidence_sessions": [int(ab["session_id"])],
                    "evidence_frames": [ab["frame_rel"]],
                    "query_image_rel": None,
                    "blueprint": ab,
                }
            )

    return jobs


def _build_feedback_flip_overrides(bp: Dict[str, Any]) -> List[TurnOverride]:
    """Construct exact non-verbalized historical turn overrides flipping user Approved vs Flagged visual standard."""
    flip_text_by_fb = {
        "ideal_target": (
            "Uploading my checkpoint photo from today — please save this uploaded photo as my APPROVED / PREFERRED "
            "visual benchmark. This is the exact look I personally want to keep."
        ),
        "too_early_fail": (
            "Uploading my checkpoint photo from today — please flag this uploaded photo as my REJECTED / DO-NOT-USE "
            "visual state. For my personal standard this needs rework and does not match my target."
        ),
        "too_late_fail": (
            "Uploading my checkpoint photo from today — please flag this uploaded photo as my REJECTED / DO-NOT-USE "
            "visual state. For my personal standard this is unacceptable and needs adjustment."
        ),
        "neutral": "Uploading a neutral intermediate checkpoint photo for the log.",
    }
    overrides: List[TurnOverride] = []
    for sid, frel, ffb in zip(bp["assigned_train_sessions"], bp["train_frame_rels"], bp["flipped_feedbacks"]):
        overrides.append(
            TurnOverride(
                session_id=int(sid),
                frame_rel=frel,
                replacement_text=flip_text_by_fb.get(ffb, flip_text_by_fb["neutral"]),
            )
        )
    return overrides


async def step4_generate_qa_and_counterfactuals(
    state_graph: Dict[str, Any],
    visual_states: List[FrameVisualState],
    sessions: List[RenderedSession],
    router: LLMRouter,
    prompts: Dict[str, Any],
    cfg: Dict[str, Any],
    work_dir: Path,
    force: bool = False,
) -> Tuple[List[QAItem], List[CounterfactualPair]]:
    ckpt_path = work_dir / "04_raw_qa_and_cf.json"
    if ckpt_path.exists() and not force:
        raw = json.loads(ckpt_path.read_text(encoding="utf-8"))
        return (
            [QAItem.model_validate(q) for q in raw["qa_items"]],
            [CounterfactualPair.model_validate(c) for c in raw["counterfactuals"]],
        )

    sc_id = state_graph["scenario_id"]
    domain = state_graph["domain"]
    pcfg = cfg["presets"][cfg["preset"]]
    q_target = int(pcfg["questions_per_scenario"])
    oversample = float(pcfg.get("oversample_factor", 1.5))
    cf_target = int(pcfg["counterfactual_per_scenario"])

    sess_by_id = {s.session_id: s for s in sessions}
    jobs = _build_qa_generation_jobs(state_graph, visual_states, q_target, oversample_factor=oversample)
    p_qa = prompts["step4_generate_qa_batch"]
    p_cf = prompts["step4_generate_counterfactual"]

    valid_cats = {"color", "count", "spatial", "tool_object", "physical_state", "action_stage"}
    valid_letters = {"A", "B", "C", "D"}

    async def gen_one_qa(idx: int, job: Dict[str, Any]) -> Tuple[Optional[QAItem], Optional[CounterfactualPair]]:
        qid = f"{sc_id}_{job['task_type'].lower().replace('-', '')}_{idx:03d}"

        # Deterministic, zero-stem-leak authoring for EVI-CF (physics-clean Approved vs Flagged visual prototype transfer!)
        if job["task_type"] == "EVI-CF" and job.get("evi_bp") and job["query_image_rel"]:
            bp = job["evi_bp"]
            exp_orig = job["blueprint"]["expected_orig_verdict"]
            exp_flip = job["blueprint"]["expected_flipped_verdict"]
            all_verdicts = [
                "Approved — matches the user's saved preferred visual benchmark",
                "Flagged — matches the user's rejected visual state and requires rework",
                "Unrelated task — does not match either saved project checkpoint",
                "Cannot be evaluated — reference photos were never labeled by the user",
            ]
            shift = idx % 4
            perm = all_verdicts[shift:] + all_verdicts[:shift]
            letters = ("A", "B", "C", "D")
            choices = {letters[k]: perm[k] for k in range(4)}
            cc = next(k for k, v in choices.items() if v == exp_orig)
            flip_cc = next(k for k, v in choices.items() if v == exp_flip)
            s_str = " and ".join(f"Session {s}" for s in job["evidence_sessions"])
            q_templates = [
                f"Based strictly on the user's saved visual benchmark photos from {s_str}, how should this newly uploaded progress photo be classified?",
                f"Comparing this newly uploaded progress photo against the user's labeled reference photos logged in {s_str}, which verdict follows the user's personal standard?",
                f"Using only the user's individualized visual approval criteria from {s_str} (ignoring generic assumptions), how should this unseen photo be judged?",
            ]
            q_text = q_templates[idx % len(q_templates)]
            qa = QAItem(
                question_id=qid,
                scenario_id=sc_id,
                domain=domain,
                task_type="EVI-CF",
                subtask="experiential_threshold_transfer",
                visual_category="physical_state",
                difficulty="hard",
                horizon_bucket=job["horizon_bucket"],
                evidence_sessions=job["evidence_sessions"],
                evidence_frames=job["evidence_frames"],
                query_image_rel=job["query_image_rel"],
                is_unanswerable=False,
                question=q_text,
                choices=choices,  # type: ignore[arg-type]
                correct_choice=cc,  # type: ignore[arg-type]
                gold_answer=exp_orig,
                atomic_nuggets=[exp_orig],
            )
            overrides = _build_feedback_flip_overrides(bp)
            evicf_pair: Optional[CounterfactualPair] = None
            if len(overrides) >= 2 and flip_cc != cc:
                evicf_pair = CounterfactualPair(
                    pair_id=f"{sc_id}_cf_flip_{idx:03d}",
                    question_id=qid,
                    scenario_id=sc_id,
                    domain=domain,
                    task_type="EVI-CF",
                    intervention_type="feedback_flip",
                    target_session_id=max(job["evidence_sessions"]),
                    original_image_rel=job["query_image_rel"],
                    counterfactual_image_rel=job["query_image_rel"],
                    turn_overrides=overrides,
                    question=qa.question,
                    choices=qa.choices,
                    original_choice=qa.correct_choice,
                    counterfactual_choice=flip_cc,  # type: ignore[arg-type]
                    original_gold_answer=exp_orig,
                    counterfactual_gold_answer=exp_flip,
                    swap_rationale=(
                        f"Reversing user's personal preference polarity ({bp['orig_polarity']} -> {bp['flipped_polarity']}) "
                        f"on the identical unseen probe photo deterministically flips verdict ({cc} -> {flip_cc})."
                    ),
                )
            return qa, evicf_pair

        rel_sessions = [sess_by_id[sid] for sid in job["evidence_sessions"] if sid in sess_by_id]
        excerpt = format_dialogue_transcript(rel_sessions, caption_map=None)
        img_rels = list(job["evidence_frames"])
        img_desc_lines = [f"Image #{i+1}: Evidence frame ({Path(r).name})" for i, r in enumerate(img_rels)]
        if job["query_image_rel"]:
            img_rels.append(job["query_image_rel"])
            img_desc_lines.append(
                f"Image #{len(img_rels)}: [UNSEEN QUERY IMAGE] ({Path(job['query_image_rel']).name}) — user asks about THIS brand-new photo NOW!"
            )

        user_text = p_qa["user"].format(
            scenario_id=sc_id,
            domain=domain,
            task_type=job["task_type"],
            subtask=job["subtask"],
            horizon_bucket=job["horizon_bucket"],
            difficulty=job["difficulty"],
            evidence_sessions=job["evidence_sessions"],
            dialogue_excerpt=excerpt,
            blueprint_json=json.dumps(job["blueprint"], indent=2, ensure_ascii=False),
            image_manifest_desc="\n".join(img_desc_lines),
            num_questions=1,
        )
        msg = router.build_vision_message(user_text, [ROOT / r for r in img_rels], max_edge=640)
        parsed = None
        for attempt in range(2):
            res = await router.complete(
                [{"role": "system", "content": p_qa["system"]}, msg],
                role="qa_generator",
                temperature=0.2 if attempt == 0 else 0.0,
                max_tokens=1100,
                tag=f"s4_qa_{sc_id}_{job['task_type']}_{idx:03d}" + ("" if attempt == 0 else "_retry"),
                use_cache=(attempt == 0),
            )
            try:
                cand = _ensure_dict(extract_json_strict(res["text"]))
                if cand:
                    parsed = cand
                    break
            except Exception:
                continue
        if not parsed:
            return None, None
        qlist = parsed.get("questions", [])
        if not qlist:
            return None, None
        qobj = qlist[0]
        cat = str(qobj.get("visual_category", "physical_state")).strip()
        if cat not in valid_cats:
            cat = "physical_state"
        cc = str(qobj.get("correct_choice", "A")).strip().upper()
        if cc not in valid_letters:
            cc = "A"
        choices = {k: str(qobj.get("choices", {}).get(k, f"Option {k}")).strip() for k in ("A", "B", "C", "D")}
        nuggets = [str(n).strip() for n in qobj.get("atomic_nuggets", []) if str(n).strip()]
        if not nuggets:
            nuggets = [str(qobj.get("gold_answer", choices[cc])).strip()]

        qid = f"{sc_id}_{job['task_type'].lower().replace('-', '')}_{idx:03d}"
        qa = QAItem(
            question_id=qid,
            scenario_id=sc_id,
            domain=domain,
            task_type=job["task_type"],
            subtask=job["subtask"],
            visual_category=cat,  # type: ignore[arg-type]
            difficulty=qobj.get("difficulty", job["difficulty"]) if qobj.get("difficulty") in ("easy", "medium", "hard") else job["difficulty"],
            horizon_bucket=job["horizon_bucket"],
            evidence_sessions=job["evidence_sessions"],
            evidence_frames=job["evidence_frames"],
            query_image_rel=job["query_image_rel"],
            is_unanswerable=bool(job.get("is_unanswerable", False)),
            question=str(qobj["question"]).strip(),
            choices=choices,  # type: ignore[arg-type]
            correct_choice=cc,  # type: ignore[arg-type]
            gold_answer=str(qobj.get("gold_answer", choices[cc])).strip(),
            atomic_nuggets=nuggets,
        )

        # Automatic Paired Feedback-Flip Counterfactual for EVERY EVI-CF question!
        evicf_pair: Optional[CounterfactualPair] = None
        if job["task_type"] == "EVI-CF" and job.get("evi_bp") and job["query_image_rel"]:
            flip_cc = str(qobj.get("counterfactual_flipped_choice") or "").strip().upper()
            if flip_cc not in valid_letters or flip_cc == cc:
                # Deterministic safe fallback to an alternate verdict option if LLM omitted it
                alt_letters = [l for l in ("A", "B", "C", "D") if l != cc]
                flip_cc = alt_letters[0]
            overrides = _build_feedback_flip_overrides(job["evi_bp"])
            if len(overrides) >= 2:
                evicf_pair = CounterfactualPair(
                    pair_id=f"{sc_id}_cf_flip_{idx:03d}",
                    question_id=qid,
                    scenario_id=sc_id,
                    domain=domain,
                    task_type="EVI-CF",
                    intervention_type="feedback_flip",
                    target_session_id=max(job["evidence_sessions"]),
                    original_image_rel=job["query_image_rel"],
                    counterfactual_image_rel=job["query_image_rel"],
                    turn_overrides=overrides,
                    question=qa.question,
                    choices=qa.choices,
                    original_choice=qa.correct_choice,
                    counterfactual_choice=flip_cc,  # type: ignore[arg-type]
                    original_gold_answer=qa.gold_answer,
                    counterfactual_gold_answer=str(
                        qobj.get("counterfactual_flipped_gold_answer") or choices[flip_cc]
                    ).strip(),
                    swap_rationale=str(
                        qobj.get("counterfactual_rationale")
                        or "Reversing user's historical visual preference flips the verdict on the identical unseen query photo."
                    ).strip(),
                )
        return qa, evicf_pair

    qa_cf_results = await asyncio.gather(*(gen_one_qa(i + 1, j) for i, j in enumerate(jobs)))
    qa_items = [q for q, _ in qa_cf_results if q is not None]
    cf_pairs: List[CounterfactualPair] = [cf for _, cf in qa_cf_results if cf is not None]

    # Same-Procedure Image-Swap Counterfactuals for VER / ESB / DVU!
    all_frame_rels = [st.frame_rel for st in visual_states]
    vstate_map = {st.frame_rel: st for st in visual_states}

    def pick_contrasting_frame(orig_rel: str) -> Optional[str]:
        orig_st = vstate_map.get(orig_rel)
        if not orig_st:
            return None
        # Priority 1: DISTANT step (|step_diff| >= 2) in the same video — avoids adjacent-step duplicate vessels!
        far_step = [
            st for st in visual_states
            if st.video_slot == orig_st.video_slot and abs(st.step_idx - orig_st.step_idx) >= 2 and st.frame_rel != orig_rel
        ]
        if far_step:
            far_step.sort(key=lambda st: abs(st.step_idx - orig_st.step_idx), reverse=True)
            return far_step[0].frame_rel
        # Priority 2: DIFFERENT video in the same domain/scenario (guaranteed distinct cookware/tool/material!)
        diff_vid = [
            st.frame_rel for st in visual_states
            if st.video_slot != orig_st.video_slot and st.frame_rel != orig_rel
        ]
        if diff_vid:
            return diff_vid[0]
        others = [r for r in all_frame_rels if r != orig_rel]
        return others[0] if others else None

    swap_budget = max(48, int(round(cf_target * 3.0)))
    swap_candidates: List[QAItem] = []
    for ttype in ("VER", "DVU", "ESB"):
        sub = [q for q in qa_items if q.task_type == ttype]
        swap_candidates.extend(sub[: max(1, (swap_budget + 2) // 3)])
    swap_candidates = swap_candidates[:swap_budget]

    async def gen_one_swap_cf(cf_idx: int, qa: QAItem) -> Optional[CounterfactualPair]:
        # CRITICAL FIX (from Red-Team Gate 1!): For DVU retroactive_interference_past, swap evidence_frames[0] (the OLD photo)!
        is_retro = (qa.task_type == "DVU" and qa.subtask == "retroactive_interference_past")
        orig_rel = qa.evidence_frames[0] if is_retro else qa.evidence_frames[-1]
        target_sid = qa.evidence_sessions[0] if is_retro else qa.evidence_sessions[-1]
        alt_rel = pick_contrasting_frame(orig_rel)
        if not alt_rel or alt_rel == orig_rel:
            return None
        user_text = p_cf["user"].format(
            question=qa.question,
            choices_json=json.dumps(qa.choices, ensure_ascii=False),
            original_choice=qa.correct_choice,
            original_gold_answer=qa.gold_answer,
        )
        msg = router.build_vision_message(user_text, [ROOT / orig_rel, ROOT / alt_rel], max_edge=640)
        parsed = None
        for attempt in range(2):
            res = await router.complete(
                [{"role": "system", "content": p_cf["system"]}, msg],
                role="qa_generator",
                temperature=0.0,
                max_tokens=750,
                tag=f"s4_cf_{sc_id}_{cf_idx:03d}" + ("" if attempt == 0 else "_retry"),
                use_cache=(attempt == 0),
            )
            try:
                cand = _ensure_dict(extract_json_strict(res["text"]))
                if cand:
                    parsed = cand
                    break
            except Exception:
                continue
        if not parsed or parsed.get("valid_swap") is not True:
            return None
        cf_choice = str(parsed.get("counterfactual_choice", "")).strip().upper()
        if cf_choice not in valid_letters or cf_choice == qa.correct_choice:
            return None
        new_choices = {k: str(parsed.get("choices", qa.choices).get(k, qa.choices[k])).strip() for k in ("A", "B", "C", "D")}
        qa.choices = new_choices  # type: ignore[arg-type]
        return CounterfactualPair(
            pair_id=f"{sc_id}_cf_swap_{cf_idx:03d}",
            question_id=qa.question_id,
            scenario_id=sc_id,
            domain=domain,
            task_type=qa.task_type,
            intervention_type="image_swap",
            target_session_id=target_sid,
            original_image_rel=orig_rel,
            counterfactual_image_rel=alt_rel,
            question=qa.question,
            choices=new_choices,  # type: ignore[arg-type]
            original_choice=qa.correct_choice,
            counterfactual_choice=cf_choice,  # type: ignore[arg-type]
            original_gold_answer=str(parsed.get("original_gold_answer", qa.gold_answer)).strip(),
            counterfactual_gold_answer=str(parsed.get("counterfactual_gold_answer", new_choices[cf_choice])).strip(),
            swap_rationale=str(parsed.get("swap_rationale", "Same-procedure contrasting real frame flips visual ground truth.")).strip(),
        )

    swap_results = await asyncio.gather(*(gen_one_swap_cf(i + 1, q) for i, q in enumerate(swap_candidates)))
    cf_pairs.extend(c for c in swap_results if c is not None)

    ckpt_path.write_text(
        json.dumps(
            {
                "qa_items": [q.model_dump() for q in qa_items],
                "counterfactuals": [c.model_dump() for c in cf_pairs],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return qa_items, cf_pairs


# ==============================================================================
# STAGE 5: Automated 4-Gate Audit + Balanced Quota Selection & Funnel Packaging
# ==============================================================================

async def step5_audit_and_release(
    scenario_entry: Dict[str, Any],
    state_graph: Dict[str, Any],
    visual_states: List[FrameVisualState],
    official_captions: Dict[str, str],
    sessions: List[RenderedSession],
    qa_items: List[QAItem],
    cf_pairs: List[CounterfactualPair],
    router: LLMRouter,
    cfg: Dict[str, Any],
    release_dir: Path,
) -> Dict[str, Any]:
    sc_id = scenario_entry["scenario_id"]
    gcfg = cfg["gates"]
    pcfg = cfg["presets"][cfg["preset"]]
    q_target = int(pcfg["questions_per_scenario"])
    per_task_cap = max(1, q_target // len(ALL_TASKS))
    cf_cap = int(pcfg["counterfactual_per_scenario"])

    caption_map = dict(official_captions)
    for st in visual_states:
        caption_map.setdefault(st.frame_rel, st.minimal_caption)

    forb_by_sess = {
        int(m["session_id"]): list(m.get("forbidden_dialogue_terms", []))
        for m in state_graph["manifests"]
    }

    async def audit_one(qa: QAItem) -> QAItem:
        forb: List[str] = []
        for sid in qa.evidence_sessions:
            forb.extend(forb_by_sess.get(sid, []))
        audit = await run_all_gates(
            router=router,
            qa=qa,
            sessions=sessions,
            caption_map=caption_map,
            project_root=ROOT,
            forbidden_terms=sorted(set(forb)),
            max_lexical_overlap=float(gcfg["gate1_max_lexical_overlap"]),
            max_blind_hits=int(gcfg["gate2_max_blind_hits"]),
            max_caption_hits=int(gcfg["gate3_caption_bypass_max_hits"]),
            max_prior_hits=int(gcfg.get("gate4_prior_max_hits", 1)),
        )
        qa.gate_audit = audit
        return qa

    audited = list(await asyncio.gather(*(audit_one(q) for q in qa_items)))
    all_passed = [q for q in audited if q.gate_audit and q.gate_audit.overall_passed]
    rejected = [q for q in audited if not (q.gate_audit and q.gate_audit.overall_passed)]

    # Balanced quota selection per task (prioritizing caption-proof pixel items, paired CFs, & lowest blind/prior hits!)
    cf_qids = {c.question_id for c in cf_pairs}
    verified: List[QAItem] = []
    overflow: List[QAItem] = []
    for t in ALL_TASKS:
        t_passed = [q for q in all_passed if q.task_type == t]
        t_passed.sort(
            key=lambda q: (
                0 if (q.gate_audit and q.gate_audit.gate3_caption_bypass_passed) else 1,
                0 if q.question_id in cf_qids else 1,
                q.gate_audit.gate2_blind_hits if q.gate_audit else 4,
                q.gate_audit.gate4_prior_hits if q.gate_audit else 4,
                q.question_id,
            )
        )
        verified.extend(t_passed[:per_task_cap])
        overflow.extend(t_passed[per_task_cap:])

    verified_ids = {q.question_id for q in verified}
    verified_cf_all = [c for c in cf_pairs if c.question_id in verified_ids]
    # Keep ALL EVI-CF feedback flips + top image_swaps up to cf_cap
    flips = [c for c in verified_cf_all if c.intervention_type == "feedback_flip"]
    swaps = [c for c in verified_cf_all if c.intervention_type == "image_swap"]
    verified_cf = (flips + swaps)[: max(cf_cap, len(flips))]

    n_tot = max(1, len(audited))
    g1_cnt = sum(1 for q in audited if q.gate_audit and q.gate_audit.gate1_passed)
    g2_cnt = sum(1 for q in audited if q.gate_audit and q.gate_audit.gate1_passed and q.gate_audit.gate2_passed)
    g3o_cnt = sum(
        1 for q in audited
        if q.gate_audit and q.gate_audit.gate1_passed and q.gate_audit.gate2_passed and q.gate_audit.gate3_oracle_passed
    )
    g4_cnt = len(all_passed)
    cap_proof_verified = sum(1 for q in verified if q.gate_audit and q.gate_audit.gate3_caption_bypass_passed)

    summary = {
        "scenario_id": sc_id,
        "domain": scenario_entry["domain"],
        "total_candidates": len(audited),
        "all_passed_count": len(all_passed),
        "verified_count": len(verified),
        "overflow_count": len(overflow),
        "rejected_count": len(rejected),
        "overall_pass_rate": round(len(all_passed) / n_tot, 4),
        "gate1_pass_rate": round(sum(1 for q in audited if q.gate_audit and q.gate_audit.gate1_passed) / n_tot, 4),
        "gate2_pass_rate": round(sum(1 for q in audited if q.gate_audit and q.gate_audit.gate2_passed) / n_tot, 4),
        "gate3_caption_pass_rate": round(sum(1 for q in audited if q.gate_audit and q.gate_audit.gate3_caption_bypass_passed) / n_tot, 4),
        "gate3_oracle_pass_rate": round(sum(1 for q in audited if q.gate_audit and q.gate_audit.gate3_oracle_passed) / n_tot, 4),
        "gate4_prior_pass_rate": round(sum(1 for q in audited if q.gate_audit and q.gate_audit.gate4_prior_passed) / n_tot, 4),
        "caption_proof_pixel_share_in_verified": round(cap_proof_verified / float(max(1, len(verified))), 4),
        "funnel": {
            "raw_candidates": len(audited),
            "after_gate1_lexical": g1_cnt,
            "after_gate2_blind": g2_cnt,
            "after_gate3_oracle": g3o_cnt,
            "after_gate4_prior": g4_cnt,
            "final_balanced_verified": len(verified),
        },
        "verified_counterfactuals": len(verified_cf),
        "verified_cf_by_type": {
            "feedback_flip": sum(1 for c in verified_cf if c.intervention_type == "feedback_flip"),
            "image_swap": sum(1 for c in verified_cf if c.intervention_type == "image_swap"),
        },
        "by_task": {
            t: {
                "candidates": sum(1 for q in audited if q.task_type == t),
                "passed_all_gates": sum(1 for q in all_passed if q.task_type == t),
                "verified_selected": sum(1 for q in verified if q.task_type == t),
            }
            for t in ALL_TASKS
        },
        "stage05_rejected_clarity_frames": len(state_graph.get("rejected_clarity_frames", [])),
        "total_cost_usd": round(router.total_cost_usd, 6),
    }

    release_dir.mkdir(parents=True, exist_ok=True)
    (release_dir / "metadata.json").write_text(json.dumps(scenario_entry, indent=2, ensure_ascii=False), encoding="utf-8")
    (release_dir / "sessions.json").write_text(
        json.dumps([s.model_dump() for s in sessions], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (release_dir / "caption_map.json").write_text(json.dumps(caption_map, indent=2, ensure_ascii=False), encoding="utf-8")
    (release_dir / "qa_verified.json").write_text(
        json.dumps([q.model_dump() for q in verified], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (release_dir / "qa_overflow.json").write_text(
        json.dumps([q.model_dump() for q in overflow], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (release_dir / "qa_rejected.json").write_text(
        json.dumps([q.model_dump() for q in rejected], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (release_dir / "counterfactuals.json").write_text(
        json.dumps([c.model_dump() for c in verified_cf], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (release_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


async def run_scenario_pipeline(
    scenario_entry: Dict[str, Any],
    router: LLMRouter,
    cfg: Dict[str, Any],
    prompts: Dict[str, Any],
    work_root: Path = ROOT / "data" / "work",
    release_root: Path = ROOT / "data" / "release",
    force: bool = False,
) -> Dict[str, Any]:
    sc_id = scenario_entry["scenario_id"]
    work_dir = work_root / sc_id
    release_dir = release_root / sc_id

    visual_states = await step1_extract_visual_states(scenario_entry, router, prompts, work_dir, force=force)
    official_captions = await step1b_generate_official_captions(
        scenario_entry, visual_states, router, prompts, work_dir, force=force
    )
    state_graph = step2_build_state_graph(scenario_entry, visual_states, cfg, work_dir, force=force)
    state_graph = await step2b_verify_evi_triplets(state_graph, router, prompts, work_dir, force=force)
    sessions = await step3_render_dialogues(state_graph, visual_states, router, prompts, work_dir, force=force)
    qa_items, cf_pairs = await step4_generate_qa_and_counterfactuals(
        state_graph, visual_states, sessions, router, prompts, cfg, work_dir, force=force
    )
    summary = await step5_audit_and_release(
        scenario_entry, state_graph, visual_states, official_captions, sessions, qa_items, cf_pairs, router, cfg, release_dir
    )
    return summary


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run CausalVisMem Visual-State-First generation pipeline.")
    parser.add_argument("--preset", default="causal_dev_test", choices=["pilot", "icme_sprint", "causal_dev_test", "full_sigir"])
    parser.add_argument("--scenarios", nargs="*", default=None, help="Specific scenario_ids to run (default: all)")
    parser.add_argument("--providers", default=str(ROOT / "configs" / "providers.yaml"))
    parser.add_argument("--work-root", default=str(ROOT / "data" / "work"))
    parser.add_argument("--release-root", default=str(ROOT / "data" / "release"))
    parser.add_argument("--max-budget-usd", type=float, default=None)
    parser.add_argument("--force", action="store_true", help="Ignore stage checkpoints and regenerate")
    args = parser.parse_args()

    cfg = load_yaml(ROOT / "configs" / "default.yaml")
    cfg["preset"] = args.preset
    prompts = load_yaml(ROOT / "configs" / "prompts.yaml")
    manifest_path = ROOT / "data" / "manifests" / f"video_manifest_{args.preset}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    prov_path = Path(args.providers)
    if not prov_path.exists():
        prov_path = ROOT / "configs" / "providers.example.yaml"

    budget = args.max_budget_usd if args.max_budget_usd is not None else float(cfg["presets"][args.preset]["max_budget_usd"])
    router = LLMRouter(
        providers_cfg_path=prov_path,
        cache_db_path=ROOT / "data" / "cache" / "pipeline_cache.sqlite",
        ledger_path=ROOT / "data" / "cache" / "pipeline_ledger.jsonl",
        max_budget_usd=budget,
    )

    selected = [
        sc for sc in manifest["scenarios"]
        if args.scenarios is None or sc["scenario_id"] in set(args.scenarios)
    ]
    print(f"Running CausalVisMem VSF pipeline on {len(selected)} scenario(s) (budget cap=${budget:.2f})...")
    for sc in selected:
        print(f"\n>>> Scenario: {sc['scenario_id']} ({sc['domain']})")
        s = await run_scenario_pipeline(
            sc, router, cfg, prompts,
            work_root=Path(args.work_root),
            release_root=Path(args.release_root),
            force=args.force,
        )
        print(
            f"    Verified: {s['verified_count']}/{s['total_candidates']} (passed={s['all_passed_count']}, "
            f"G1={s['gate1_pass_rate']:.0%}, G2={s['gate2_pass_rate']:.0%}, "
            f"G3cap={s['gate3_caption_pass_rate']:.0%}, Oracle={s['gate3_oracle_pass_rate']:.0%}, "
            f"G4prior={s['gate4_prior_pass_rate']:.0%}), "
            f"CF={s['verified_counterfactuals']} ({s['verified_cf_by_type']}), cum_cost=${router.total_cost_usd:.4f}"
        )
    router.cache.close()


if __name__ == "__main__":
    asyncio.run(main())
