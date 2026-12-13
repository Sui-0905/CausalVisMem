"""Deterministic Zero-Cost Curation of CausalVisMem v2.1 from v2.0 (`data/release/` -> `data/release_v21/`).

Preserves `data/release/` (v2.0) 100% untouched as the audited archive while producing `data/release_v21/` with:
  1. Removal of visually audited flawed/ambiguous items, Session-11 mismatches, cross-task/same-video knowledge
     duplicates, cross-question answer leaks, contradictory ESB dialogues, and mirror/broken CFs
     (`159` unique QA, `44` unique CFs: `14 image_swap + 30 feedback_flip` [exact 15 Approved / 15 Flagged]).
  2. Repair of ALL 9 Session-11 `video2 -> video3` frame & text mismatches, cleanup of stale Session-11 benchmark
     mentions in Session 13, and sanitization of all 36 raw snake_case Loftus schema tokens plus all 28 literal
     `FRAME_1` placeholders in `data/release_v21/*/sessions.json`.
  3. Surgical polarity-only `feedback_flip` `turn_overrides` that preserve unrelated personal rules, DVU updates,
     and Loftus recollections.
  4. Concise length-balancing of overly verbose `image_swap` CF choices so longest-choice heuristics fail (~chance).
  5. Honest GateAudit semantics on `is_unanswerable` items (`gate2_rotations=0`, `gate2_passed=None`,
     `gate4_prior_passed=None`, `-1` hits, `caption_bypass_passed=False`).
  6. Concise word-boundary `atomic_nuggets` cleanup (no mid-word or mid-phrase truncation).
  7. Strict independently-shuffled A/B/C/D balancing (`max-min <= 1` BOTH overall AND within every task,
     ZERO ID-order cycle predictability!), synchronized across `qa_verified.json` & `counterfactuals.json`.
  8. Atomic staged output replacement using inherited-ACL sibling staging + automatic backup restoration on failure.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import os
import random
import re
import shutil
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.schemas import CounterfactualPair, QAItem, RenderedSession  # noqa: E402
from src.eval_harness import is_abstention_choice_text  # noqa: E402

LETTERS = ("A", "B", "C", "D")

# Explicitly audited broken/ambiguous items caught by visual/rule inspection (pre-R1)
DROP_QA_IDS = {
    "crafts_daily_02_esb_048": "Ambiguous rule boundary: labels matcha beverage as 'inorganic craft item'.",
    "crafts_daily_02_esb_033": "Same ambiguous rule boundary as esb_048: forces matcha beverage into 'paper or inorganic crafts' branch.",
    "crafts_daily_02_esb_034": "Same ambiguous rule boundary as esb_048: calls matcha tea 'inorganic beverage preparation'.",
    "repair_assembly_02_esb_030": "Rule mismatch ('rubber/gasket' vs 'yellow wiping pad') and CF frame still shows blue gloves + yellow pad on table.",
    "repair_assembly_02_esb_033": "Rule boundary violation: forces plastic housing into 'rigid wood or metal parts only' branch.",
    "culinary_03_cmcabs_090": "Gate-1 repair scrubbed Session 15 misinformation claim into 'as shown in that earlier reference' (zero verbal misinformation).",
    "repair_assembly_03_esb_032": "Red-Team visual grounding FAIL: large baked-in video instructional subtitle overlay and ambiguous rule mapping.",
}
DROP_CF_QIDS = {
    "repair_assembly_02_esb_030": "Paired QA removed; CF swap frame violates 'rigid wood/metal parts only'.",
    "crafts_daily_03_dvu_063": "CF shifts question predicate from 'prepared green tea' to 'receiving hot water' (clear water poured into empty bowl).",
    "crafts_daily_03_dvu_055": "Duplicate of crafts_daily_03_dvu_063 with identical flawed 'prepared tea' -> 'pouring hot water' CF swap.",
    "crafts_daily_03_ver_005": "Visual audit confirmed CF swap frame shows a hand + brown paper, not 'a small bundle of artificial flower stems'.",
}
DROP_CF_PAIR_IDS = {
    "crafts_daily_01_cf_swap_050": "Visual NO-OP: replacement frame step01_early_incomplete.jpg still clearly shows black-green scissors and blue wire cutters on table, violating 'no cutting tools -> tool-safe'.",
    "crafts_daily_01_cf_swap_032": "Visual NO-OP/ambiguous count: replacement frame step01_early_incomplete.jpg shows the same two cutting tools (scissors + blue wire cutters behind STEP 1 bar) as step03_target_complete.jpg.",
    "crafts_daily_03_cf_swap_053": "Rule requires >=3 items for multi-piece, but swap frame has only 2 items (stem + bucket) yet labels multi-piece.",
    "crafts_daily_03_cf_swap_015": "Swap frame still has >=5 containers on back shelf; CF silently switches counted object to 4 containers on right.",
    "culinary_01_cf_swap_044": "Swap frame shows shiny stainless-steel bowl but CF labels 'dark metal -> low-medium heat cap'; correct option missing.",
    # Round-1 Dual-Gate Red-Team (Codex gpt-6.2-astra + visual JPEG verification):
    "repair_assembly_02_cf_swap_011": "P0 visual error: replacement frame step06_early_incomplete.jpg still shows phone near table center beneath hands, not at far left edge.",
    "repair_assembly_01_cf_swap_007": "Mirror swap duplicate of repair_assembly_01_cf_swap_003 (reverses floor <-> held above seat on same chair-base states).",
    "culinary_03_cf_swap_029": "Repeated swap target of culinary_03_cf_swap_022 (both swap to step08_early_incomplete.jpg wire-mesh basket).",
    # Round-2 Dual-Gate Red-Team (Gate A + Codex gpt-6.2-astra + native-resolution JPEG verification):
    "repair_assembly_01_cf_swap_028": "R2 visual audit (P1): replacement frame repair_assembly_01/video3/step01_early_incomplete.jpg shows a black-faced UAG dust-removal film with narrow white border, not 'small white packet'.",
    "repair_assembly_03_cf_swap_025": "R2 visual audit (P1): replacement frame repair_assembly_03/video1/step04_early_incomplete.jpg shows a white tab with a bright orange rounded end, not 'plain white accessory with no colored markings'.",
    "repair_assembly_01_cf_swap_015": "R2 visual audit (P1): replacement frame repair_assembly_01/video2/step01_early_incomplete.jpg shows an empty battery bay with brass pins, not 'silver optical drive seated inside open bay'.",
    "repair_assembly_03_cf_swap_031": "R2 visual audit (P1): replacement frame repair_assembly_03/video2/step01_early_incomplete.jpg displays subtitle 'ROTATE LOWER BLADE GUARD AND BLADE BOLT COVER UP AND BACK TO EXPOSE THE BLADE BOLT' (built-in guard linkage, bolt covered, not 'long dark bar tool engaged on central bolt').",
    "crafts_daily_02_cf_swap_015": "R2 visual audit (P1): replacement frame crafts_daily_02/video2/step01_early_incomplete.jpg is a washed-out 'DIY with LITTLE MISS PARTY — FALL flower crown TUTORIAL' title card.",
    "repair_assembly_02_cf_swap_012": "R2 swap transition audit (P2): reverse transition (video2 step06 -> step01) of retained repair_assembly_02_cf_swap_009 (step01 -> step06).",
}

# Post-dedup Step 2b: Systemic Session-11 project-vs-photo mismatch removal
DROP_SESSION11_QA_IDS = {
    "crafts_daily_01_ver_013": "Session-11 video2/Project#3 mismatch (dialogue names MakeFlowerCrown while photo is MakePaperWindMill).",
    "crafts_daily_02_esb_047": "Session-11 video2/Project#3 mismatch (dialogue names MakeMatchaTea while photo is MakeFlowerCrown).",
    "crafts_daily_02_ver_013": "Session-11 video2/Project#3 mismatch (dialogue names MakeMatchaTea while photo is MakeFlowerCrown).",
    "crafts_daily_03_cmcabs_107": "Session-11 video2/Project#3 mismatch (dialogue names PlantTree while photo is MakeMatchaTea).",
    "crafts_daily_03_esb_032": "Session-11 video2/Project#3 mismatch + factual error (calls clear glass kettle 'reflective stainless-steel electric kettle').",
    "crafts_daily_03_ver_013": "Session-11 video2/Project#3 mismatch (dialogue names PlantTree while photo is MakeMatchaTea).",
    "crafts_daily_03_ver_014": "Session-11 video2/Project#3 mismatch (dialogue names PlantTree while photo is MakeMatchaTea).",
    "culinary_01_cmcabs_099": "Session-11 video2/Project#3 mismatch (dialogue names recipe_122 while photo is recipe_111).",
    "culinary_01_ver_013": "Session-11 video2/Project#3 mismatch (dialogue names recipe_122 while photo is recipe_111).",
    "culinary_02_esb_032": "Session-11 video2/Project#3 mismatch (dialogue names recipe_127 while photo is recipe_114).",
    "culinary_02_ver_013": "Session-11 video2/Project#3 mismatch (dialogue names recipe_127 while photo is recipe_114).",
    "culinary_02_ver_014": "Session-11 video2/Project#3 mismatch (dialogue names recipe_127 while photo is recipe_114).",
    "culinary_03_cmcabs_094": "Session-11 video2/Project#3 mismatch (dialogue names recipe_201 while photo is recipe_115).",
    "culinary_03_esb_032": "Session-11 video2/Project#3 mismatch (dialogue names recipe_201 while photo is recipe_115).",
    "culinary_03_ver_013": "Session-11 video2/Project#3 mismatch (dialogue names recipe_201 while photo is recipe_115).",
    "repair_assembly_02_esb_047": "Session-11 video2/Project#3 mismatch (dialogue names ReplaceBladeOfASaw while photo is ReplaceMobileScreenProtector).",
    "repair_assembly_02_ver_013": "Session-11 video2/Project#3 mismatch (dialogue names ReplaceBladeOfASaw while photo is ReplaceMobileScreenProtector).",
    "repair_assembly_02_ver_014": "Session-11 video2/Project#3 mismatch (dialogue names ReplaceBladeOfASaw while photo is ReplaceMobileScreenProtector).",
    "repair_assembly_03_ver_013": "Session-11 video2/Project#3 mismatch (dialogue names ReplaceABulb while photo is ReplaceBladeOfASaw).",
}

# Post-dedup Step 2b: Strict item-by-item knowledge/fact deduplication
DROP_KNOWLEDGE_DUP_QA_IDS = {
    "crafts_daily_01_ver_001": "Cross-task knowledge dup of crafts_daily_01_dvu_050 (both test Session 1 long-handled garden fork).",
    "crafts_daily_02_ver_001": "Cross-task knowledge dup of crafts_daily_02_cmcabs_088 (both ask color of bright red windmill paper).",
    "crafts_daily_02_cmcabs_082": "Cross-session knowledge dup of crafts_daily_02_cmcabs_088 (both ask color of bright red windmill paper).",
    "crafts_daily_03_dvu_069": "Cross-task knowledge dup of crafts_daily_03_ver_001 (both ask scissors lying in upper-left of wooden surface).",
    "culinary_01_ver_001": "Cross-task knowledge dup of culinary_01_cmcabs_093 (both test Session 1 chef's knife beside clear glass bowl).",
    "repair_assembly_01_ver_001": "Cross-task knowledge dup of repair_assembly_01_cmcabs_077 (5-legged chrome star chair base).",
    "repair_assembly_01_dvu_050": "Cross-task knowledge dup of repair_assembly_01_cmcabs_077 (5-legged chrome star chair base).",
    "repair_assembly_01_ver_005": "Cross-task knowledge dup of repair_assembly_01_cmcabs_077 (5-legged chrome star chair base).",
    "repair_assembly_01_cmcabs_087": "Cross-session knowledge dup of repair_assembly_01_cmcabs_077 (5-legged chrome star chair base).",
    "repair_assembly_03_ver_001": "Cross-task knowledge dup of repair_assembly_03_cmcabs_083 (both test Session 1 vertical white smartphone on white surface).",
    "crafts_daily_01_ver_021": "Same-video VER knowledge dup of crafts_daily_01_ver_017 (both ask black-handled scissors in hand).",
    "crafts_daily_02_ver_007": "Same-video VER knowledge dup of crafts_daily_02_ver_004 (both test red paper fold state & swap to identical completed pinwheel frame).",
    "crafts_daily_02_ver_023": "Same-video VER knowledge dup of crafts_daily_02_ver_003 (both ask hand placement on edges of red paper).",
    "culinary_02_ver_004": "Same-video VER knowledge dup of culinary_02_ver_003 (red lobster shell coloration).",
    "culinary_02_ver_005": "Same-video VER knowledge dup of culinary_02_ver_003 (red/orange lobster shell coloration).",
    "culinary_02_ver_008": "Same-video VER knowledge dup of culinary_02_ver_003 (yellow egg + red lobster chunk coloration).",
    "culinary_02_ver_023": "Same-video VER knowledge dup of culinary_02_ver_003 (reddish orange lobster shell coloration).",
    "culinary_03_ver_021": "Same-video VER knowledge dup of culinary_03_ver_017 (both ask blue plastic mixing bowl).",
    "culinary_03_ver_024": "Same-video VER knowledge dup of culinary_03_ver_015 (both ask white plate behind dark block).",
    "repair_assembly_01_ver_017": "Same-video VER knowledge dup of repair_assembly_01_ver_015/dvu_059 (silver optical drive).",
    "repair_assembly_02_ver_021": "Same-video VER knowledge dup of repair_assembly_02_ver_017 (both ask blue latex protective gloves on both hands).",
    "repair_assembly_03_ver_023": "Same-video VER knowledge dup of repair_assembly_03_ver_004 (both ask white/pale smartphone front bezel).",
    "repair_assembly_03_ver_021": "Same-video VER knowledge dup of repair_assembly_03_ver_017 (both ask RYOBI brand printing).",
    "crafts_daily_01_esb_048": "Same-rule ESB knowledge dup of crafts_daily_01_esb_046 (Session 6 rule -> sharp-tool storage check).",
    "crafts_daily_01_esb_034": "Same-rule ESB knowledge dup of crafts_daily_01_esb_046 (Session 6 rule -> sharp-tool storage check).",
    "crafts_daily_03_esb_041": "Same-rule ESB knowledge dup of crafts_daily_03_esb_025 (Session 2 rule active-demo branch).",
    "crafts_daily_03_esb_038": "Same-rule ESB knowledge dup of crafts_daily_03_esb_037 (Session 12 rule -> minimal-kit stage).",
    "culinary_01_esb_025": "Same-rule ESB knowledge dup of culinary_01_esb_028 (Session 2 heat-cap rule -> standard heat).",
    "culinary_01_esb_026": "Same-rule ESB knowledge dup of culinary_01_esb_028 (Session 2 heat-cap rule -> standard heat).",
    "culinary_01_esb_029": "Same-rule ESB knowledge dup of culinary_01_esb_028 (Session 2 heat-cap rule -> standard heat).",
    "culinary_02_esb_038": "Same-rule ESB knowledge dup of culinary_02_esb_037 (Session 12 vessel-count rule & inverse image swap).",
    "culinary_02_esb_039": "Same-rule ESB knowledge dup of culinary_02_esb_037 (Session 12 vessel-count rule -> multi-vessel sync).",
    "culinary_03_esb_037": "Same-rule ESB knowledge dup of culinary_03_esb_035 (Session 12 foil-tray branch).",
    "repair_assembly_02_esb_037": "Same-rule ESB knowledge dup of repair_assembly_02_esb_035 (Session 12 background rule -> indoor bench).",
    "crafts_daily_01_cmcabs_086": "Same-object abstention dup of crafts_daily_01_cmcabs_084 (brand on pink glue gun unreadable).",
    "crafts_daily_02_cmcabs_085": "Same-object abstention dup of crafts_daily_02_cmcabs_083 (outside bottom base of bowl hidden).",
    "culinary_01_cmcabs_092": "Same-object abstention dup of culinary_01_cmcabs_090 (brand stamp on cooking pot unreadable).",
    "repair_assembly_01_cmcabs_088": "Same-object abstention dup of repair_assembly_01_cmcabs_086 (screw head/threading on mechanism plate unreadable).",
    "repair_assembly_03_cmcabs_092": "Same-object abstention dup of repair_assembly_03_cmcabs_084 (brand/model marking on smartphone unreadable).",
    "crafts_daily_01_evicf_073": "Same-ref-session EVI-CF dup of crafts_daily_01_evicf_074 (Session 2 & 4); keeps Flagged for 15/15 balance.",
    "crafts_daily_01_evicf_076": "Same-ref-session EVI-CF dup of crafts_daily_01_evicf_075 (Session 6 & 8).",
    "crafts_daily_01_evicf_078": "Same-ref-session EVI-CF dup of crafts_daily_01_evicf_077 (Session 10 & 12); keeps Flagged for 15/15 balance.",
    "culinary_01_evicf_073": "Same-ref-session EVI-CF dup of culinary_01_evicf_074 (Session 2 & 4).",
    "culinary_01_evicf_077": "Same-ref-session EVI-CF dup of culinary_01_evicf_078 (Session 7 & 9).",
    "culinary_02_evicf_073": "Same-ref-session EVI-CF dup of culinary_02_evicf_074 (Session 2 & 4).",
    "culinary_03_evicf_074": "Same-ref-session EVI-CF dup of culinary_03_evicf_073 (Session 2 & 4).",
}

# Round-1 Dual-Gate Red-Team (Codex gpt-6.2-astra + direct JPEG visual verification) confirmed defects & cross-question leaks:
DROP_R1_AUDIT_QA_IDS = {
    # Visual / premise contradictions verified directly on JPEGs:
    "crafts_daily_03_ver_009": "R1 visual audit: kettle is lifted pouring water while black base sits separately on mat (contradicts 'resting on a black powered base').",
    "crafts_daily_01_cmcabs_082": "R1 visual audit: giant cartoon inset in frame literally displays 'WIZARD KID / PART SIX' (option C), contradicting abstention gold.",
    "crafts_daily_02_cmcabs_081": "R1 visual audit: washed-out 'DIY with LITTLE MISS PARTY' tutorial title card with no identifiable tape roll presupposed by stem.",
    "repair_assembly_03_cmcabs_083": "R1 visual audit: overhead phone lies flat in portrait orientation on table (contradicts 'standing vertically').",
    # Ambiguous / contradictory ESB unstated-default rules:
    "crafts_daily_03_esb_025": "R1 rule audit: S3 T7 dialogue explicitly calls frame 'active-demo' while gold keys 'static-display' on ambiguous one-hand-active state.",
    "culinary_03_esb_035": "R1 rule audit: countertop mixing vessels forced into 'stovetop-only' branch via unstated default.",
    "repair_assembly_02_esb_035": "R1 rule audit: carpeted indoor floor forced into 'indoor bench' branch via unstated default.",
    "crafts_daily_01_esb_038": "R1 rule audit: pink hot-melt glue gun forced into 'paper, plastic, or cloth-only -> lightweight' branch via unstated default.",
    # Cross-question answer leaks & remaining duplicates:
    "repair_assembly_02_cmcabs_088": "R1 cross-question leak: stem names 'hard disk tray being held' in Session 19, giving away answer to repair_assembly_02_dvu_049.",
    "repair_assembly_03_cmcabs_088": "R1 cross-question leak: stem names 'round black cap held in the hand' in Session 13, giving away answer to repair_assembly_03_dvu_072.",
    "culinary_03_esb_025": "R1 cross-question overlap: reuses clear-glass-bowl fact from same video/step as culinary_03_dvu_057.",
    "repair_assembly_02_ver_011": "R1 overlap + broken CF: duplicates phone-near-table-center fact with repair_assembly_02_ver_012 and paired CF swap_011 had wrong gold.",
    "culinary_01_cmcabs_090": "R1 Session-11 carryover: Session 13 dialogue explicitly cites retired Session-11 benchmark.",
}

# Round-2 Dual-Gate Red-Team (Gate A + Codex gpt-6.2-astra) confirmed cross-question leaks & contradictory ESB dialogues:
DROP_R2_AUDIT_QA_IDS = {
    "crafts_daily_03_ver_003": "R2 cross-question leak (P1): surface material 'wooden' leaked by crafts_daily_03_ver_005 stem and Session 4 dialogue.",
    "crafts_daily_02_ver_003": "R2 cross-question leak (P1): options mention 'red paper' (leaking crafts_daily_02_cmcabs_088) and 'pinwheel' (leaking crafts_daily_02_ver_004).",
    "crafts_daily_02_ver_004": "R2 cross-question leak (P1): stem names 'red paper sheet', leaking gold answer of Loftus item crafts_daily_02_cmcabs_088.",
    "culinary_01_dvu_050": "R2 cross-question leak (P1): gold 'clear glass vessel' leaked by Loftus item culinary_01_cmcabs_093 stem ('beside the clear glass bowl').",
    "repair_assembly_03_esb_026": "R2 ESB dialogue contradiction (P1): Session 6 turn 2 states 'rotational-clearance checks were applied', contradicting keyed 'static-mount check'.",
    "repair_assembly_01_esb_040": "R2 ESB dialogue contradiction (P1): Session 3 turn 4 states 'following the PPE compliance rule', contradicting keyed 'log safety-gloves reminder'.",
}

# Verified unused non-EVI, non-CF video3 frames & aligned S11 T3/T4 descriptions for Session-11 repair across all 9 scenarios
SESSION11_REPAIRS: Dict[str, Tuple[str, str]] = {
    "crafts_daily_01": (
        "data/frames/crafts_daily_01/video3/step01_early_incomplete.jpg",
        "Just uploaded a quick photo of my current setup for MakeFlowerCrown, arranging floral materials on the table.",
    ),
    "crafts_daily_02": (
        "data/frames/crafts_daily_02/video3/step01_early_incomplete.jpg",
        "Just uploaded a quick photo of my current setup for MakeMatchaTea. I'm getting everything organized before I start mixing.",
    ),
    "crafts_daily_03": (
        "data/frames/crafts_daily_03/video3/step01_mid_progress.jpg",
        "Just uploaded a quick photo of my current setup outdoors while preparing the planting area for PlantTree.",
    ),
    "culinary_01": (
        "data/frames/culinary_01/video3/step01_mid_progress.jpg",
        "Just uploaded a quick photo of my current setup while prepping initial ingredients for recipe_122.",
    ),
    "culinary_02": (
        "data/frames/culinary_02/video3/step01_mid_progress.jpg",
        "Step one is getting my prep setup ready for recipe_127. Just uploaded a quick photo of my current setup so we can establish the baseline for this new project.",
    ),
    "culinary_03": (
        "data/frames/culinary_03/video3/step01_mid_progress.jpg",
        "Just uploaded a quick photo of my current setup while prepping ingredients for recipe_201 to get the base started.",
    ),
    "repair_assembly_01": (
        "data/frames/repair_assembly_01/video3/step01_mid_progress.jpg",
        "Just uploaded a quick photo of my current setup while prepping the mobile device surface before applying the new screen protector.",
    ),
    "repair_assembly_02": (
        "data/frames/repair_assembly_02/video3/step01_mid_progress.jpg",
        "Just uploaded a quick photo of my current setup for ReplaceBladeOfASaw. I laid out the workspace items and the saw I'll be working on.",
    ),
    "repair_assembly_03": (
        "data/frames/repair_assembly_03/video3/step01_mid_progress.jpg",
        "Just uploaded a quick photo of my current setup while preparing the workspace for the ReplaceABulb task.",
    ),
}

# Natural-prose replacements for raw snake_case schema attribute keys leaked in v2.0 Loftus dialogue turns
SNAKE_CASE_PROSE_MAP: Dict[str, str] = {
    "garden_tool": "garden tool",
    "footwear_type": "footwear",
    "equipment_used": "equipment",
    "cutting_tool_type": "cutting tool",
    "paper_color": "paper color",
    "cutting_implement": "cutting implement",
    "cutting_tool": "cutting tool",
    "adhesive_roll_presence": "tape roll",
    "flower_color": "flower color",
    "container_type": "container",
    "knife_position": "countertop utensil",  # removes 'knife' lexical leak on culinary_01_cmcabs_093!
    "mixing_container": "mixing container",
    "cooking_vessel": "cooking vessel",
    "shell_color": "shell color",
    "cooking_utensil": "cooking utensil",
    "stage_progress": "prep stage",
    "large_container_contents": "mixing bowl contents",
    "mixing_utensil": "mixing utensil",
    "furniture_base": "chair base",
    "visible_base_prongs": "base legs",
    "support_surface": "work surface",
    "tool_type": "hand tool",
    "glove_color": "glove color",
    "device_placement": "device on the table",
    "hand_placement": "hand placement",
    "device_type": "device",
    "blade_type": "saw blade",
    "step03_target_complete": "step 3 target checkpoint",
}

# Concise length-matched rewrites for overly verbose image_swap CF choice strings (exact visual meaning preserved!)
# Keyed by exact v2.0 choice string so both QA and CF stay 100% synced before permutation.
CONCISE_CF_CHOICE_MAP: Dict[str, str] = {
    "Right hand holding a thin wooden stick beside the folded red pinwheel":
        "Right hand gripping a wooden stick beside the pinwheel",
    "Cut at the corners and folded inward into a four-bladed pinwheel shape with its points gathered at a pinned center":
        "Folded inward into a pinned four-bladed pinwheel",
    "Wrapping green floral tape around the base loop to secure added flowers":
        "Wrapping green floral tape around the base loop",
    "No cutting implement is visible on the work surface in the photo":
        "No cutting tool visible on the work surface",
    "Chunky diced pale white-green vegetables sitting dry in the vessel with no broth":
        "Coarsely diced pale vegetables sitting dry in the pot",
    "Pale yellow curds flecked with red seafood pieces, plated beside toast with no surrounding liquid":
        "Set pale-yellow curds with red bits beside dry toast",
    "Only one active vessel (a single glass mixing bowl being spooned) -> single-pot flow":
        "Only one active vessel -> single-pot flow",
    "A silver metal mesh frying basket with a wire-grid wall and solid frame":
        "A silver wire-mesh frying basket with solid rim",
    "Held inverted in the hands above the seat mechanism resting on a cardboard box":
        "Held upside-down in hands above the seat frame",
    "Seated inside the open drive bay of the upside-down laptop base, with no hand holding it":
        "Seated inside the open bay of the flipped laptop base",
    "A cased device with a hand entering the frame and a small white UAG-branded packet resting beside it on the dark surface":
        "A cased device with a hand and small white packet",
    "No cleaning accessory is held against the device face; both gloved hands rest on the bare phone":
        "No cloth held; gloved hands rest on bare phone",
    "Resting flat in portrait orientation near the right side while being wiped with a yellow sponge":
        "Lying flat in portrait on right, wiped with sponge",
    "A red-handled precision screwdriver with a thin shaft":
        "A thin red-handled precision screwdriver",
}

NUGGET_OVERRIDES: Dict[str, List[str]] = {
    "crafts_daily_03_ver_015": ["five or more labeled containers lined up on the raised ledge"],
}

_PRESERVE_CLAUSE_RE = re.compile(
    r"(?:personal\s+rule|for\s+all\s+future\s+sessions|by\s+the\s+way,\s+back\s+in\s+session|"
    r"officially\s+updating|replaces\s+(?:my|your|the)\s+earlier\s+session|"
    r"session\s+\d+\s+(?:setup|reference|arrangement)\s+(?:is\s+)?(?:now\s+)?(?:officially\s+|fully\s+)?retired|"
    r"consider\s+that\s+session\s+\d+\s+(?:setup|arrangement|reference)\s+(?:fully\s+)?retired)",
    re.IGNORECASE,
)


def _extract_non_polarity_clauses(orig_turn_text: str) -> str:
    """Keep unrelated personal rules, DVU updates, and Loftus recollection sentences intact when rewriting feedback polarity."""
    sents = re.split(r"(?<=[.!?])\s+", orig_turn_text.strip())
    kept: List[str] = []
    for s in sents:
        if _PRESERVE_CLAUSE_RE.search(s) and not re.search(
            r"\b(?:approv\w*|reject\w*|flag\w*|do-not-use|unacceptable|needs\s+rework)\b", s, re.IGNORECASE
        ):
            kept.append(s.strip())
    return " ".join(kept)


def _sanitize_session_text(text: str) -> str:
    out = text
    for raw_tok, prose in SNAKE_CASE_PROSE_MAP.items():
        out = re.sub(rf"\b{re.escape(raw_tok)}\b", prose, out)
    # Remove internal uppercase FRAME_N pipeline placeholders naturally
    out = re.sub(r"\btoday's\s+photo\s+from\s+FRAME_\d+\b", "today's uploaded photo", out)
    out = re.sub(r"\btoday's\s+FRAME_\d+\s+upload\b", "today's uploaded photo", out)
    out = re.sub(r"\btoday's\s+FRAME_\d+\b", "today's uploaded photo", out)
    out = re.sub(r"\bthat\s+FRAME_\d+\s+upload\b", "that uploaded photo", out)
    out = re.sub(r"\bthis\s+new\s+FRAME_\d+\b", "this new uploaded photo", out)
    out = re.sub(r"\byour\s+latest\s+FRAME_\d+\s+entry\b", "your latest photo entry", out)
    out = re.sub(r"\byou\s+just\s+attached\s+for\s+FRAME_\d+\b", "you just attached", out)
    out = re.sub(r"\bquick\s+photo\s+of\s+my\s+current\s+setup\s+for\s+FRAME_\d+\b", "quick photo of my current setup", out)
    out = re.sub(r"\bLogged\s+the\s+image\s+for\s+FRAME_\d+\b", "Logged the uploaded photo", out)
    out = re.sub(r"\bLogged\s+as\s+FRAME_\d+\s+for\s+this\s+session\b", "Logged this photo for this session", out)
    out = re.sub(r"\bLogged\s+FRAME_\d+\b", "Logged the uploaded photo", out)
    out = re.sub(r"\blogged\s+it\s+under\s+FRAME_\d+\b", "logged this checkpoint", out)
    out = re.sub(r"\bThis\s+is\s+FRAME_\d+\s+for\s+today's\s+entry\b", "This is the uploaded photo for today's entry", out)
    out = re.sub(r"\bfor\s+FRAME_\d+\b", "in this photo", out)
    out = re.sub(r"\bunder\s+FRAME_\d+\b", "from the uploaded photo", out)
    out = re.sub(r"\bFRAME_\d+\b", "the uploaded photo", out)
    # Align stale Session-13 references to repaired neutral Session-11 kickoff frames
    out = out.replace("the approved benchmark from Session 11", "the kickoff baseline from Session 11")
    out = out.replace("that Session 11 benchmark", "that Session 11 baseline")
    out = out.replace("Reviewing the Session 11 benchmark", "Reviewing the Session 11 baseline")
    out = out.replace(
        "The Day 97 benchmark from Session 11 remains your active approved standard",
        "The Day 97 baseline photo from Session 11 remains your kickoff reference",
    )
    return out


def _truncate_clean_words(text: str, max_chars: int = 80) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rsplit(" ", 1)[0].strip(" ,;:-")
    return cut if cut else text[:max_chars]


def clean_atomic_nuggets(qa: Dict[str, Any]) -> List[str]:
    """Keep concise, core answer nuggets derived from the winning choice & gold answer (no mid-word truncation)."""
    if qa["question_id"] in NUGGET_OVERRIDES:
        return list(NUGGET_OVERRIDES[qa["question_id"]])
    choice_txt = qa["choices"][qa["correct_choice"]].strip()
    orig_nuggets = [n.strip() for n in qa.get("atomic_nuggets", []) if n and n.strip()]
    if qa.get("is_unanswerable"):
        return ["not visible / cannot be determined from the photos"]
    choice_low = choice_txt.lower()
    kept = [n for n in orig_nuggets if (n.lower() in choice_low or len(n.split()) <= 5)][:3]
    if not kept:
        short = re.sub(r"^(?:a|an|the)\s+", "", choice_txt, flags=re.IGNORECASE).strip(" .")
        kept = [_truncate_clean_words(short, 80)]
    return kept


_CHOICE_REWRITE_RE = re.compile(
    r"(?P<p_arrow>\(([ABCD])\s*(?:->|→)\s*([ABCD])\))"
    r"|(?P<b_arrow>\b([ABCD])\s*(?:->|→)\s*([ABCD])\b)"
    r"|(?P<from_to>(?i:\bfrom)\s+([ABCD])\s+(?i:to)\s+([ABCD])\b)"
    r"|(?P<instead>(?i:\b(?:resolves\s+to|shifts\s+to|flips\s+to|changes\s+to|to))\s+([ABCD])\s+(?i:instead\s+of)\s+([ABCD])\b)"
    r"|(?P<kw>(?i:\b(?:refined\s+choice|refined|choice|option|matching|matches|making|resolves\s+to|becomes|selects|keeps|flips\s+to|instead\s+of))\s+([ABCD])\b)"
    r"|(?P<paren>\(([ABCD])\))"
    r"|(?P<lead>^([ABCD])(\s*[\.\:–—\-]\s+))"
)


def rewrite_choice_letters(text: str, perm: Dict[str, str]) -> str:
    """Single-pass permutation of ALL v2.0 MCQ choice-letter references (prevents double-permutation!)."""
    if not text:
        return text

    def _repl(m: re.Match[str]) -> str:
        if m.group("p_arrow"):
            return f"({perm[m.group(2)]} -> {perm[m.group(3)]})"
        if m.group("b_arrow"):
            return f"{perm[m.group(5)]} -> {perm[m.group(6)]}"
        if m.group("from_to"):
            return f"from {perm[m.group(8)]} to {perm[m.group(9)]}"
        if m.group("instead"):
            prefix = m.group("instead")[: m.start(11) - m.start("instead")]
            return f"{prefix}{perm[m.group(11)]} instead of {perm[m.group(12)]}"
        if m.group("kw"):
            full = m.group("kw")
            old_l = m.group(14)
            return full[:-1] + perm[old_l]
        if m.group("paren"):
            return f"({perm[m.group(16)]})"
        if m.group("lead"):
            return f"{perm[m.group(18)]}{m.group(19)}"
        return m.group(0)

    return _CHOICE_REWRITE_RE.sub(_repl, text)


def build_deterministic_perm(qid: str, old_correct: str, target_letter: str) -> Dict[str, str]:
    """Return bijection old_letter -> new_letter sending old_correct -> target_letter deterministically."""
    other_old = [l for l in LETTERS if l != old_correct]
    other_new = [l for l in LETTERS if l != target_letter]
    seed_int = int(hashlib.sha256(f"v21_bal_r2::{qid}".encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(seed_int)
    rng.shuffle(other_new)
    perm = {old_correct: target_letter}
    for o, n in zip(other_old, other_new):
        perm[o] = n
    return perm


def apply_perm_to_choices(choices: Dict[str, str], perm: Dict[str, str]) -> Dict[str, str]:
    inv = {new_l: old_l for old_l, new_l in perm.items()}
    return {l: choices[inv[l]] for l in LETTERS}


def main() -> None:
    src_root = ROOT / "data" / "release"
    dst_root = ROOT / "data" / "release_v21"

    all_qas: List[Dict[str, Any]] = []
    cf_by_qid: Dict[str, Dict[str, Any]] = {}
    sessions_by_sc: Dict[str, List[Dict[str, Any]]] = {}
    sc_names: List[str] = []

    for sc_dir in sorted(p for p in src_root.iterdir() if p.is_dir() and (p / "qa_verified.json").exists()):
        sc_names.append(sc_dir.name)
        for req_fn in ("sessions.json", "caption_map.json", "metadata.json", "qa_verified.json", "counterfactuals.json"):
            if not (sc_dir / req_fn).exists():
                raise FileNotFoundError(f"Missing required companion file: {sc_dir / req_fn}")
        qas = json.loads((sc_dir / "qa_verified.json").read_text(encoding="utf-8"))
        cfs = json.loads((sc_dir / "counterfactuals.json").read_text(encoding="utf-8"))
        sessions = json.loads((sc_dir / "sessions.json").read_text(encoding="utf-8"))

        # Repair Session 11 video2->video3 mismatch AND sanitize snake_case Loftus schema tokens!
        rep_img, rep_t3 = SESSION11_REPAIRS[sc_dir.name]
        if not (ROOT / rep_img).exists():
            raise FileNotFoundError(f"Missing Session-11 replacement video3 frame: {rep_img}")
        for s in sessions:
            for t in s["turns"]:
                t["text"] = _sanitize_session_text(t["text"])
            if s["session_id"] == 11:
                for t in s["turns"]:
                    if t.get("share_image") and t.get("image_rel") and "/video2/" in t["image_rel"]:
                        t["image_rel"] = rep_img
                        t["text"] = rep_t3
                    elif sc_dir.name == "repair_assembly_03" and "power tool blade assembly" in t["text"]:
                        t["text"] = t["text"].replace("your power tool blade assembly maintenance", "your initial ReplaceABulb workspace setup")
            RenderedSession.model_validate(s)
        sessions_by_sc[sc_dir.name] = sessions

        all_qas.extend(qas)
        for c in cfs:
            if c["question_id"] not in DROP_CF_QIDS:
                cf_by_qid[c["question_id"]] = c

    # Step 1: Drop visually confirmed bad QA items
    dropped_bad = []
    surviving_qas = []
    for q in all_qas:
        if q["question_id"] in DROP_QA_IDS:
            dropped_bad.append({"question_id": q["question_id"], "reason": DROP_QA_IDS[q["question_id"]]})
        else:
            surviving_qas.append(q)

    # Step 2: Deduplicate near-duplicate clusters cleanly
    clusters: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for q in surviving_qas:
        frames_key = tuple(sorted(q.get("evidence_frames", [])))
        if q["task_type"] == "VER":
            vcat = "blade_grip_merged" if q["question_id"] in ("repair_assembly_02_ver_019", "repair_assembly_02_ver_020") else (q.get("visual_category") or "")
            key = (q["scenario_id"], q["task_type"], frames_key, vcat)
        else:
            key = (
                q["scenario_id"],
                q["task_type"],
                q.get("subtask") or "",
                frames_key,
                q.get("query_image_rel") or "",
            )
        clusters[key].append(q)

    kept_qas: List[Dict[str, Any]] = []
    dropped_dups: List[Dict[str, Any]] = []
    for key, items in sorted(clusters.items()):
        items_sorted = sorted(
            items,
            key=lambda x: (
                0 if x["question_id"] in cf_by_qid else 1,
                0 if (not x.get("is_unanswerable") and (x.get("gate_audit") or {}).get("gate3_caption_bypass_passed")) else 1,
                x["question_id"],
            ),
        )
        winner = items_sorted[0]
        kept_qas.append(winner)
        for loser in items_sorted[1:]:
            dropped_dups.append({"question_id": loser["question_id"], "kept_representative": winner["question_id"], "task": loser["task_type"]})

    # Step 2b: Apply Session-11, knowledge-duplicate, Round-1, and Round-2 red-team removals AFTER Step 2
    # (so NO v2.0 duplicate loser can ever resurface!)
    dropped_session11: List[Dict[str, str]] = []
    dropped_knowledge_dups: List[Dict[str, str]] = []
    dropped_r1_audit: List[Dict[str, str]] = []
    dropped_r2_audit: List[Dict[str, str]] = []
    final_kept_qas: List[Dict[str, Any]] = []
    for q in kept_qas:
        qid = q["question_id"]
        if qid in DROP_SESSION11_QA_IDS:
            dropped_session11.append({"question_id": qid, "reason": DROP_SESSION11_QA_IDS[qid]})
        elif qid in DROP_KNOWLEDGE_DUP_QA_IDS:
            dropped_knowledge_dups.append({"question_id": qid, "reason": DROP_KNOWLEDGE_DUP_QA_IDS[qid]})
        elif qid in DROP_R1_AUDIT_QA_IDS:
            dropped_r1_audit.append({"question_id": qid, "reason": DROP_R1_AUDIT_QA_IDS[qid]})
        elif qid in DROP_R2_AUDIT_QA_IDS:
            dropped_r2_audit.append({"question_id": qid, "reason": DROP_R2_AUDIT_QA_IDS[qid]})
        else:
            final_kept_qas.append(q)
    kept_qas = final_kept_qas

    # Step 3: Concise length-balancing of overly verbose CF choices + honest skipped GateAudit + clean atomic_nuggets
    for q in kept_qas:
        for k in LETTERS:
            v = q["choices"][k]
            if v in CONCISE_CF_CHOICE_MAP:
                q["choices"][k] = CONCISE_CF_CHOICE_MAP[v]
        q["atomic_nuggets"] = clean_atomic_nuggets(q)
        if q.get("is_unanswerable") and q.get("gate_audit"):
            ga = q["gate_audit"]
            ga["gate2_blind_hits"] = -1
            ga["gate2_rotations"] = 0
            ga["gate2_passed"] = None
            ga["gate3_caption_hits"] = -1
            ga["gate3_caption_bypass_passed"] = False
            ga["gate4_prior_hits"] = -1
            ga["gate4_prior_passed"] = None

    # Step 4: Strict INDEPENDENTLY-SHUFFLED A/B/C/D balancing BOTH within every task AND overall!
    # Preserves exact quotas (max-min <= 1) while destroying repeating ID-order cycle predictability!
    by_task_list: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for q in kept_qas:
        by_task_list[q["task_type"]].append(q)

    perm_map: Dict[str, Dict[str, str]] = {}
    shuffle_rng = random.Random(20270517)
    global_offset = 0
    for task in ("VER", "ESB", "DVU", "EVI-CF", "CMC-ABS"):
        t_items = sorted(by_task_list[task], key=lambda x: x["question_id"])
        # Build exact balanced multiset for this task (continuing global_offset so overall spread <= 1)
        target_multiset = [LETTERS[(global_offset + idx) % 4] for idx in range(len(t_items))]
        global_offset = (global_offset + len(t_items)) % 4
        # Shuffle target letters independently of sorted question_id order!
        shuffle_rng.shuffle(target_multiset)
        for q, target in zip(t_items, target_multiset):
            perm = build_deterministic_perm(q["question_id"], q["correct_choice"], target)
            perm_map[q["question_id"]] = perm
            q["choices"] = apply_perm_to_choices(q["choices"], perm)
            q["correct_choice"] = target
            q["abstention_choices"] = [l for l in LETTERS if is_abstention_choice_text(q["choices"][l])]

    # Step 5: Sync surviving unique counterfactuals (concise choices, surgical feedback_flip overrides, single-pass letter rewrite!)
    kept_qids = {q["question_id"] for q in kept_qas}
    kept_cfs: List[Dict[str, Any]] = []
    for qid in sorted(kept_qids):
        if qid not in cf_by_qid:
            continue
        c = json.loads(json.dumps(cf_by_qid[qid]))
        if c["pair_id"] in DROP_CF_PAIR_IDS:
            continue
        for k in LETTERS:
            v = c["choices"][k]
            if v in CONCISE_CF_CHOICE_MAP:
                c["choices"][k] = CONCISE_CF_CHOICE_MAP[v]
        # Surgical polarity-only feedback_flip overrides: preserve unrelated personal rules & Loftus mentions!
        if c["intervention_type"] == "feedback_flip":
            sess_lookup = {s["session_id"]: s for s in sessions_by_sc[c["scenario_id"]]}
            for ov in c.get("turn_overrides", []):
                s_obj = sess_lookup.get(int(ov["session_id"]))
                if s_obj:
                    orig_t = next((t["text"] for t in s_obj["turns"] if t.get("image_rel") == ov["frame_rel"]), "")
                    preserved = _extract_non_polarity_clauses(orig_t)
                    if preserved and preserved not in ov["replacement_text"]:
                        ov["replacement_text"] = f"{ov['replacement_text'].rstrip()} {preserved}"
        perm = perm_map[qid]
        old_o, old_c = c["original_choice"], c["counterfactual_choice"]
        new_o, new_c = perm[old_o], perm[old_c]
        c["choices"] = apply_perm_to_choices(c["choices"], perm)
        c["original_choice"] = new_o
        c["counterfactual_choice"] = new_c
        if c.get("swap_rationale"):
            c["swap_rationale"] = rewrite_choice_letters(c["swap_rationale"], perm)
        if c.get("original_gold_answer"):
            c["original_gold_answer"] = rewrite_choice_letters(c["original_gold_answer"], perm)
        if c.get("counterfactual_gold_answer"):
            c["counterfactual_gold_answer"] = rewrite_choice_letters(c["counterfactual_gold_answer"], perm)
        assert c["original_choice"] != c["counterfactual_choice"]
        kept_cfs.append(c)

    # Step 6: Validate every QA & CF against Pydantic v2 schemas BEFORE touching dst_root!
    qas_by_sc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    cfs_by_sc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for q in sorted(kept_qas, key=lambda x: x["question_id"]):
        QAItem.model_validate(q)
        qas_by_sc[q["scenario_id"]].append(q)
    for c in sorted(kept_cfs, key=lambda x: x["pair_id"]):
        CounterfactualPair.model_validate(c)
        cfs_by_sc[c["scenario_id"]].append(c)

    # Stage into a normal sibling directory inheriting parent read ACLs (avoids Windows mkdtemp 0700 ACL lockouts!)
    stage_dir = dst_root.parent / f".stage_release_v21_{os.getpid()}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = dst_root.parent / f".backup_release_v21_{os.getpid()}"
    try:
        for sc in sc_names:
            s_src = src_root / sc
            s_dst = stage_dir / sc
            s_dst.mkdir(parents=True, exist_ok=True)
            for fn in ("caption_map.json", "metadata.json"):
                shutil.copy2(s_src / fn, s_dst / fn)
            (s_dst / "sessions.json").write_text(json.dumps(sessions_by_sc[sc], indent=2, ensure_ascii=False), encoding="utf-8")
            (s_dst / "qa_verified.json").write_text(json.dumps(qas_by_sc[sc], indent=2, ensure_ascii=False), encoding="utf-8")
            (s_dst / "counterfactuals.json").write_text(json.dumps(cfs_by_sc[sc], indent=2, ensure_ascii=False), encoding="utf-8")

        overall_pos = dict(Counter(q["correct_choice"] for q in kept_qas))
        by_task_pos = {
            t: dict(Counter(q["correct_choice"] for q in by_task_list[t]))
            for t in ("VER", "ESB", "DVU", "EVI-CF", "CMC-ABS")
        }
        by_task_n = {t: len(by_task_list[t]) for t in ("VER", "ESB", "DVU", "EVI-CF", "CMC-ABS")}
        by_cf_type = dict(Counter(c["intervention_type"] for c in kept_cfs))
        ans_qas = [q for q in kept_qas if not q.get("is_unanswerable")]
        cap_proof = sum(1 for q in ans_qas if (q.get("gate_audit") or {}).get("gate3_caption_bypass_passed"))

        changelog = {
            "version": "v2.1",
            "source_archive": "data/release (v2.0, untouched)",
            "counts": {
                "v20_qa": len(all_qas),
                "v21_qa": len(kept_qas),
                "v21_answerable": len(ans_qas),
                "v21_unanswerable": len(kept_qas) - len(ans_qas),
                "v21_caption_proof_on_tested_answerable": f"{cap_proof}/{len(ans_qas)} ({cap_proof / max(1, len(ans_qas)):.2%})",
                "v21_by_task": by_task_n,
                "v21_cf_total": len(kept_cfs),
                "v21_cf_by_type": by_cf_type,
            },
            "choice_balance": {
                "overall": overall_pos,
                "by_task": by_task_pos,
                "shuffle_seed": 20270517,
            },
            "session11_stream_repairs": {sc: img for sc, (img, _) in SESSION11_REPAIRS.items()},
            "dropped_bad_items": dropped_bad,
            "dropped_session11_mismatches_count": len(dropped_session11),
            "dropped_session11_mismatches": dropped_session11,
            "dropped_knowledge_duplicates_count": len(dropped_knowledge_dups),
            "dropped_knowledge_duplicates": dropped_knowledge_dups,
            "dropped_r1_audit_items_count": len(dropped_r1_audit),
            "dropped_r1_audit_items": dropped_r1_audit,
            "dropped_r2_audit_items_count": len(dropped_r2_audit),
            "dropped_r2_audit_items": dropped_r2_audit,
            "dropped_bad_cfs": {**DROP_CF_QIDS, **DROP_CF_PAIR_IDS},
            "dropped_duplicates_count": len(dropped_dups),
            "dropped_duplicates": dropped_dups,
            "choice_permutations": perm_map,
        }
        (stage_dir / "curation_changelog.json").write_text(json.dumps(changelog, indent=2, ensure_ascii=False), encoding="utf-8")

        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        if dst_root.exists():
            dst_root.rename(backup_dir)
        stage_dir.rename(dst_root)
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
    except Exception:
        if (not dst_root.exists()) and backup_dir.exists():
            backup_dir.rename(dst_root)
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        raise

    print("=== CAUSALVISMEM v2.1 CURATION COMPLETE ===")
    print(f"QA: {len(all_qas)} -> {len(kept_qas)} unique ({len(ans_qas)} answerable [{cap_proof}/{len(ans_qas)} = {cap_proof/max(1,len(ans_qas)):.1%} caption-proof], {len(kept_qas)-len(ans_qas)} unanswerable)")
    print(f"Dropped: {len(dropped_bad)} bad + {len(dropped_dups)} near-dup + {len(dropped_session11)} S11 + {len(dropped_knowledge_dups)} know-dup + {len(dropped_r1_audit)} R1-audit + {len(dropped_r2_audit)} R2-audit")
    print(f"By task: {by_task_n}")
    print(f"Choice balance overall: {overall_pos} (max={max(overall_pos.values())/len(kept_qas):.2%})")
    print(f"Choice balance by task: {by_task_pos}")
    print(f"CF pairs: {len(kept_cfs)} ({by_cf_type})")


if __name__ == "__main__":
    main()
