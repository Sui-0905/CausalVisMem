"""Unified Streaming Multimodal Memory Systems for CausalVisMem (v2.0).

Implements 6 controlled architectures on identical session streams:
  1. FullContextMLLM       — Full 20-session history (NO image truncation: max_history_images=64!), supports all 5 causal arms:
                             `full`, `text_blind`, `caption_only`, `memory_blind`, `counterfactual_swap`
  2. CaptionRAGAgent       — Write-time image -> official caption + retrieval -> text-only delivery
  3. RawPixelDeliveryAgent — IDENTICAL retrieval to CaptionRAGAgent, but delivers RAW PIXELS (DeliverMem-style Delivery Gain!)
  4. StructuredUpdateAgent — Mem0-style streaming fact consolidation & temporal summary ledger
  5. VisStateMemAgent      — OUR PROPOSED Native Visual-State Memory Reference Agent with 3 ablatable modules:
                             (a) Native Visual-State Units (raw-pixel pointer + structured state tag, never destroying pixels)
                             (b) Bi-Temporal Visual Superseding & Source-Provenance Conflict Verification (DVU + CMC-ABS)
                             (c) Contrastive Experiential Visual Anchor Delivery (retrieves positive+negative feedback photos
                                 side-by-side with unseen query photo for EVI-CF!)
  6. OracleCeilingAgent    — ONLY gold evidence_sessions + gold evidence_frames (defines Context Saturation Gap!)
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .leak_gates import LETTERS, format_dialogue_transcript, parse_choice_and_confidence
from .llm_router import LLMRouter, encode_image_resized
from .schemas import ChoiceLetter, DialogueTurn, QAItem, RenderedSession, TurnOverride


@dataclass
class AgentAnswer:
    pred_choice: Optional[ChoiceLetter]
    confidence: Optional[float] = None
    open_prediction: Optional[str] = None
    retrieved_sessions: List[int] = field(default_factory=list)
    delivered_images: List[str] = field(default_factory=list)
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    write_tokens: int = 0
    write_latency_ms: float = 0.0
    latency_ms: float = 0.0
    cost_usd: float = 0.0


def _tokenize_bm25(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(w) > 1]


_POLARITY_SENTENCE_PAT = re.compile(
    r"\b(?:"
    r"approv\w*|prefer\w*|reject\w*|flag\w*|benchmark\w*|rework\w*|do-not-use|unacceptable|"
    r"sweet\s+spot|adjust\w*|failed|failure|mistake|went\s+wrong|"
    r"(?:was|were)\s+off|isn't\s+working|isn't\s+where\s+i\s+want|"
    r"didn't\s+(?:work|go\s+well|meet|hit|pass)|doesn't\s+(?:meet|match|work)|does\s+not\s+match|"
    r"went\s+too\s+far|too\s+early|wasn't\s+quite\s+right|not\s+quite\s+right|"
    r"rethink\w*|redo\w*|start\s+over|scrap\s+this|reset(?:ting)?\s+(?:everything|the|my)|"
    r"re-seat\w*|re-measur\w*|reposition\w*|realign\w*|recalibrat\w*|tweak\s+the|refin(?:e|ing|ement)|"
    r"corrected|correct\s+(?:it|this|the\s+(?:setup|alignment|layout|arrangement))|felt\s+off|revised|retry|try\s+again|next\s+attempt|another\s+attempt|new\s+attempt|"
    r"updated\s+(?:photo|upload|attempt|setup|configuration|checkpoint)|"
    r"fresh\s+(?:photo|attempt)|fixed\s+everything|rushed\s+the|"
    r"keep\s+(?:the|this)\s+(?:log|session)\s+open|session\s+remains\s+active|"
    r"standing\s+by\s+for\s+your\s+next|wait\s+for\s+your|"
    r"won't\s+use|will\s+not\s+(?:be\s+used|use)|exclude\s+this|won't\s+interfere|"
    r"hits?\s+(?:the|my)\s+(?:mark|standard|target)|meets?\s+(?:my|your)\s+(?:standard|target)|"
    r"solid\s+(?:reference|improvement)|reliable\s+(?:visual|baseline|step|reference)|"
    r"teaching\s+reference|main\s+reference|primary\s+reference|active\s+mastery\s+reference|definitive|reference\s+(?:point|standard|state|shot|image)|"
    r"now\s+the\s+standard|standard\s+we'll\s+use|serve\s+as\s+(?:your|the)\s+standard|"
    r"good\s+work\s+getting\s+past|earlier\s+hurdle|much\s+better|paid\s+off|dialed\s+in|locked\s+in|"
    r"successful|success|exactly\s+where\s+i\s+need|matches\s+what\s+i|"
    r"aligns?\s+(?:perfectly|well)|clearly\s+progressed|really\s+improved|"
    r"great\s+progress|good\s+progress|excellent\s+progress|looks\s+solid|properly\s+paced|fit\s+is\s+solid|"
    r"feel(?:s|ing)?\s+much\s+(?:better|more\s+confident)|no\s+need\s+to\s+tweak|"
    r"stick\s+to\s+this\s+exact|use\s+this\s+(?:as\s+my|tool\s+configuration|vessel\s+setup|reference)|"
    r"left\s+it\s+on\s+the\s+heat\s+too\s+long|made\s+all\s+the\s+difference|"
    r"the\s+issue\s+was\s+mostly\s+pacing|pacing\s+changes\s+worked\s+out|about\s+the\s+timing\s+issue|"
    r"will\s+slow\s+down\s+on\s+the\s+next\s+pass|"
    r"compare\s+[^.!?]*\bagainst\b"
    r")\b",
    re.IGNORECASE,
)

_UPLOAD_BOILERPLATE_PAT = re.compile(
    r"^(?:just\s+uploaded|uploading)\s+(?:a\s+)?(?:quick\s+)?(?:checkpoint\s+)?photo\s+of\s+my\s+current\s+setup"
    r"(?:\s+(?:to\s+establish\s+the\s+baseline\s+for\s+this\s+session|for\s+today|now))?[.!]?$",
    re.IGNORECASE,
)

_DAY_PHRASE_PAT = re.compile(
    r"\bday\s+(?:\d+|(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)"
    r"(?:[\s-]+(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
    r"sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred))*)\b",
    re.IGNORECASE,
)

_PRIOR_VERDICT_REF_PAT = re.compile(
    r"\b(?:"
    r"reject\w*|flag\w*|failed|rework\w*|retry\b|didn't\s+pass|approved\s+benchmark|"
    r"previous\s+attempt|last\s+attempt|refining\s+[^.!?]*\bsince\b|fix\s+the\s+issue\s+from|"
    r"picking\s+up\s+where\s+we\s+left\s+off\s+in\s+session\s+\d+\s+after\s+that"
    r")\b",
    re.IGNORECASE,
)

_PRESERVE_SENTENCE_PAT = re.compile(
    r"(?:"
    r"personal\s+rule|rule\s+regarding|for\s+all\s+future\s+sessions|tagging\s+rule|tagging\s+protocol|"
    r"tagging\s+method|newly\s+saved\s+rule|saved\s+[^.!?]*\brule\b|new\s+rule|"
    r"prior\s+rules|having\s+these\s+rules|categorized\s+correctly|routine\s+hands-on\s+protocol|"
    r"by\s+the\s+way,\s+back\s+in\s+session|noted\s+(?:on\s+)?(?:your|the)\s+[^.!?]*\bsession\s+\d+|"
    r"memory\s+(?:about|of)\s+(?:the\s+)?session|recollection|regarding\s+session\s+\d+|about\s+session\s+\d+|"
    r"officially\s+updating|formal\s+dvu\s+update|replaces\s+(?:my|your|the)\s+(?:earlier\s+session|previous\s+baseline|previous\s+reference|rejected\s+checkpoint)|"
    r"replacing\s+the\s+(?:rejected|retired)\s+session\s+\d+|retirement\s+of\s+the\s+old\s+session\s+\d+|"
    r"retired\s+(?:on\s+day|in\s+session|day\s+\d+)|alongside\s+the\s+retired|"
    r"keep\s+all\s+small\s+hardware\s+secured|keeping\s+everything\s+contained|loosening\s+the\s+fasteners\s+first|"
    r"ensure\s+all\s+small\s+parts\s+are\s+secured|circle\s+back\s+to\s+the\s+\w+\s+project|before\s+I\s+switch\s+over\s+to|"
    r"tool\s+visibility\s+check|compliance\s+check|bracket\s+extraction\s+process|"
    r"session\s+\d+\s+(?:setup|reference|arrangement|baseline)\s+(?:is\s+)?(?:now\s+)?(?:officially\s+|fully\s+)?retired|"
    r"consider\s+that\s+session\s+\d+\s+(?:setup|arrangement|reference)\s+(?:fully\s+)?retired|"
    r"only\s+one\s+(?:cup|item)|minimal-kit|multi-piece\s+kit|"
    r"waterproof-mat|torque-verification|ppe\s+compliance|magnetic-tray|loose\s+fasteners|"
    r"thermal-shock|direct-heat\s+safe|sodium-check|packaged\s+dry|stir\s+check|simmering\s+liquid|"
    r"power-isolation|mechanical-only|active-demo|static-display|dry-craft|botanical-freshness|"
    r"non-botanical|pet-safe\s+mix|sharp-tool\s+storage|tool-safe|fragile-vessel|lightweight\s+handling|"
    r"produce-first|main-cookware|preheat\s+(?:oil-shimmer|parameters|notes)|spice-sensitive|mild-base|"
    r"rotational-clearance|surface\s+residue|flex-material|rigid-frame|degreaser\s+cleanup|"
    r"dry-assembly\s+clean|tool\s+visibility\s+protocol|containment\s+rule|ingredient\s+protocol"
    r")",
    re.IGNORECASE,
)

_PURE_RULE_OR_DVU_OR_LOFTUS_PAT = re.compile(
    r"(?:"
    r"personal\s+rule|for\s+all\s+future\s+sessions|by\s+the\s+way,\s+back\s+in\s+session|"
    r"officially\s+updating|replaces\s+(?:my|your|the)\s+earlier\s+session|"
    r"session\s+\d+\s+(?:setup|reference|arrangement)\s+(?:is\s+)?(?:now\s+)?(?:officially\s+|fully\s+)?retired|"
    r"consider\s+that\s+session\s+\d+\s+(?:setup|arrangement|reference)\s+(?:fully\s+)?retired"
    r")",
    re.IGNORECASE,
)


def _split_sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def _scrub_verdict_phrases_in_preserved(sent: str, is_approved: bool) -> str:
    """Surgically align verdict noun phrases inside a preserved rule/observation/DVU sentence without losing facts."""
    status_np = "approved visual benchmark" if is_approved else "flagged visual state"
    out = sent
    if is_approved:
        out = re.sub(
            r"\b(?:your\s+|the\s+|today's\s+|this\s+|an?\s+|one\s+)?(?:rejected\s+(?:visual\s+state|visual\s+standard|state|frame|attempt|baseline|checkpoint)|rejection\s+note|rework\s+flag)\b",
            f"the {status_np}",
            out,
            flags=re.IGNORECASE,
        )
        out = re.sub(
            r"^Take\s+your\s+time\s+to\s+adjust\s+your\s+setup,\s+ensure\s+all\s+small\s+parts\s+are\s+secured\s+in\s+your\s+current\s+vessel,\s+and\s+capture\s+a\s+new\s+photo\s+when\s+you're\s+satisfied\s+with\s+the\s+arrangement\.?$",
            "Make sure all small parts are secured in your current vessel.",
            out,
            flags=re.IGNORECASE,
        )
        out = re.sub(r"\s+during\s+the\s+adjustment\b", "", out, flags=re.IGNORECASE)
        out = re.sub(r"\bto\s+correct\s+the\s+alignment\b", "to align", out, flags=re.IGNORECASE)
        out = re.sub(r"\bwhile\s+you\s+correct\s+this\s+setup\b", "for this setup", out, flags=re.IGNORECASE)
        out = re.sub(r"\bonce\s+you're\s+ready\s+to\s+proceed\s+with\s+the\s+corrected\s+version\b", "for this checkpoint", out, flags=re.IGNORECASE)
        out = re.sub(r"\bsince\s+that\s+last\s+attempt\s+didn't\s+hit\s+my\s+mark,\s*", "", out, flags=re.IGNORECASE)
        out = re.sub(r"\bBefore\s+I\s+try\s+again,\s*", "Before we continue, ", out, flags=re.IGNORECASE)
        out = re.sub(r"\bI'll\s+adjust\s+my\s+pacing\s+again\s+before\s+the\s+next\s+attempt\.?", "", out, flags=re.IGNORECASE)
    else:
        out = re.sub(
            r"\breplaces\s+the\s+rejected\s+checkpoint\b",
            "replaces the checkpoint",
            out,
            flags=re.IGNORECASE,
        )
        out = re.sub(
            r"\breplacing\s+the\s+rejected\s+(Session\s+\d+\s+state)\b",
            r"replacing the \1",
            out,
            flags=re.IGNORECASE,
        )
        out = re.sub(r",\s+but\s+the\s+PlantTree\s+archive\s+is\s+exactly\s+where\s+I\s+need\s+it\s+to\s+be\.?", ".", out, flags=re.IGNORECASE)
        out = re.sub(
            r"^Good\s+to\s+have\s+another\s+successful\s+weeknight\s+log\s+in\s+the\s+books\s+before\s+I\s+switch\s+over\s+to\s+",
            "I'll switch over to ",
            out,
            flags=re.IGNORECASE,
        )
        out = re.sub(r"\bprevents\s+rework\s+and\s+", "", out, flags=re.IGNORECASE)
        out = re.sub(
            r"\bI've\s+saved\s+the\s+image\s+you\s+just\s+attached\s+as\s+your\s+new\s+approved\s+visual\s+benchmark\b",
            f"I've recorded the image you just attached as today's {status_np}",
            out,
            flags=re.IGNORECASE,
        )
        out = re.sub(
            r"\band\s+will\s+serve\s+as\s+(?:the\s+primary\s+reference\s+for\s+your\s+upcoming\s+workshop\s+demonstrations|(?:your|the)\s+standard\s+going\s+forward)\b",
            f"and has been recorded as today's {status_np}",
            out,
            flags=re.IGNORECASE,
        )
        out = re.sub(
            r"\b(?:your|the)\s+(Day\s+\d+)\s+benchmark\b",
            r"Your \1 checkpoint",
            out,
            flags=re.IGNORECASE,
        )
        out = re.sub(
            r"\b(?:your\s+|the\s+|today's\s+|this\s+|an?\s+)?(?:new\s+)?(?:approved|preferred)\s+(?:and\s+preferred\s+)?(?:mastery-phase\s+)?(?:visual\s+)?(?:benchmark|standard|reference)(?:\s+from\s+today)?\b",
            f"today's {status_np}",
            out,
            flags=re.IGNORECASE,
        )
        out = re.sub(
            r"\b(?:your\s+|the\s+|today's\s+|this\s+|that\s+|an?\s+)?(?:new\s+)?benchmark(?:\s+reference)?(?:\s+from\s+today)?\b",
            f"today's {status_np}",
            out,
            flags=re.IGNORECASE,
        )
        out = re.sub(r"\blocked\s+in\b", "logged", out, flags=re.IGNORECASE)
        out = re.sub(
            r"^It\s+took\s+a\s+few\s+tries\s+since\s+that\s+rework\s+flag\s+on\s+Day\s+\d+,\s+but\s+",
            "",
            out,
            flags=re.IGNORECASE,
        )
        out = re.sub(r"\bsince\s+that\s+rework\s+flag\s+on\s+Day\s+\d+,?\s*", "", out, flags=re.IGNORECASE)
        out = re.sub(r"\bcompared\s+to\s+the\s+setup\s+you\s+flagged\s+previously\b", "for today's checkpoint", out, flags=re.IGNORECASE)
        out = re.sub(r"\baccording\s+to\s+your\s+preferred\s+framework\b", "according to your saved rule", out, flags=re.IGNORECASE)
    out = re.sub(r"\s{2,}", " ", out).strip()
    if sent and sent[0].isupper() and out and out[0].islower():
        out = out[0].upper() + out[1:]
    return out


def _split_upload_context_and_preserved(text: str) -> Tuple[List[str], List[str]]:
    """Split an overridden upload turn into pre-verdict context sentences and post-verdict preserved clauses.

    Preserves 100% of independent observations (e.g., location, phase, day, project, personal rules, DVU
    retirements, and Loftus recollections) while dropping ONLY pure upload boilerplate and polarity verdict sentences.
    """
    pre: List[str] = []
    post: List[str] = []
    saw_verdict_or_upload = False
    for s in _split_sentences(text):
        s = re.sub(r",\s+but\s+looking\s+at\s+the\s+image\s+you\s+just\s+attached\.{2,3}$", ".", s, flags=re.IGNORECASE)
        is_upload_bp = bool(_UPLOAD_BOILERPLATE_PAT.match(s))
        is_verdict = bool(_POLARITY_SENTENCE_PAT.search(s))
        if is_upload_bp or (is_verdict and not _PURE_RULE_OR_DVU_OR_LOFTUS_PAT.search(s)):
            saw_verdict_or_upload = True
            continue
        if is_verdict and _PURE_RULE_OR_DVU_OR_LOFTUS_PAT.search(s):
            # Only drop if verdict words contaminate the sentence directly
            if re.search(r"\b(?:approv\w*|reject\w*|flag\w*|do-not-use|unacceptable|needs\s+rework)\b", s, re.IGNORECASE):
                saw_verdict_or_upload = True
                continue
        if saw_verdict_or_upload:
            post.append(s)
        else:
            pre.append(s)
    return pre, post


def _extract_own_day_tokens(session: RenderedSession) -> List[str]:
    """Extract the session's OWN day identifier (e.g. 'day 27', 'day twenty-seven') from its opening turn."""
    if not session.turns:
        return []
    m = _DAY_PHRASE_PAT.search(session.turns[0].text)
    if m:
        return [m.group(0).lower()]
    if len(session.turns) > 1:
        m2 = _DAY_PHRASE_PAT.search(session.turns[1].text)
        if m2 and not re.search(r"\b(?:retir\w*|previous|earlier|from)\s+" + re.escape(m2.group(0)), session.turns[1].text, re.IGNORECASE):
            return [m2.group(0).lower()]
    return []


def _day_token_to_regex(tok: str) -> str:
    """Convert a normalized day token like 'day twenty-seven' into a flexible regex pattern."""
    parts = re.split(r"[\s-]+", tok.strip().lower())
    return r"\b" + r"[\s-]+".join(re.escape(p) for p in parts if p) + r"\b"


def _rewrite_downstream_clause(clause: str, ref_pat: str, new_approved: bool) -> Tuple[str, bool]:
    """Rewrite opposing-polarity phrasing inside a single clause that references an overridden session/day."""
    if not re.search(ref_pat, clause, re.IGNORECASE):
        return clause, False
    mod = clause
    if new_approved:
        # Overridden earlier session flipped REJECTED -> APPROVED: neutralize historical rejection phrasing on that ref
        mod = re.sub(
            rf"\bfix\s+the\s+issue\s+from\s+({ref_pat})\s+where\s+my\s+last\s+attempt\s+didn't\s+pass\s+my\s+visual\s+check\b",
            r"follow up on the checkpoint from \1",
            mod,
            flags=re.IGNORECASE,
        )
        mod = re.sub(
            rf"\blogged\s+that\s+rejection\s+in\s+({ref_pat})\b",
            r"logged that checkpoint in \1",
            mod,
            flags=re.IGNORECASE,
        )
        mod = re.sub(
            rf"\b(that|the)\s+rejected\s+(?:state|baseline|attempt|checkpoint|frame|reference|standard|outcome)(?=\s+(?:on|in|from)\s+{ref_pat})",
            r"\1 logged checkpoint",
            mod,
            flags=re.IGNORECASE,
        )
        mod = re.sub(
            rf"\brejected\s+(?:state|baseline|attempt|checkpoint|frame|reference|standard|outcome)(?=\s+(?:on|in|from)\s+{ref_pat})",
            "logged checkpoint",
            mod,
            flags=re.IGNORECASE,
        )
        mod = re.sub(
            rf"\b(?:the\s+)?rejection\s+logged\s+(?:back\s+)?on\s+({ref_pat})\b",
            r"the checkpoint logged back on \1",
            mod,
            flags=re.IGNORECASE,
        )
        mod = re.sub(
            rf"({ref_pat})\s+rejection\b",
            r"\1 checkpoint",
            mod,
            flags=re.IGNORECASE,
        )
        mod = re.sub(
            r"\b(?:prevent\s+another|avoid\s+that)\s+rejected\s+(?:visual\s+state|outcome(?:\s+from\s+earlier\s+sessions)?)\b",
            "maintain consistent visual results",
            mod,
            flags=re.IGNORECASE,
        )
        mod = re.sub(
            r"\b(?:rejected|flagged|failed)\s+(?:visual\s+)?(?:state|baseline|attempt|checkpoint|frame|reference|standard)\b",
            "logged checkpoint",
            mod,
            flags=re.IGNORECASE,
        )
    else:
        # Overridden earlier session flipped APPROVED -> REJECTED: neutralize historical approval/benchmark phrasing on that ref
        mod = re.sub(
            rf"\b(?:approved|preferred)\s+({ref_pat})\s+(?:visual\s+)?(?:benchmark|standard|baseline|reference)\b",
            r"\1 checkpoint",
            mod,
            flags=re.IGNORECASE,
        )
        mod = re.sub(
            rf"({ref_pat})\s+(?:approved|preferred)\s+(?:visual\s+)?(?:benchmark|standard|baseline|reference)\b",
            r"\1 checkpoint",
            mod,
            flags=re.IGNORECASE,
        )
        mod = re.sub(
            rf"({ref_pat})\s+(?:visual\s+)?(?:benchmark|standard)\b",
            r"\1 checkpoint",
            mod,
            flags=re.IGNORECASE,
        )
        mod = re.sub(
            rf"\b(configuration|setup|arrangement|frame|photo)\s+we\s+(?:approved|preferred)\s+(?:on|in)\s+({ref_pat})\b",
            r"\1 we logged on \2",
            mod,
            flags=re.IGNORECASE,
        )
        mod = re.sub(
            rf"\btiming\s+we\s+locked\s+in\s+during\s+({ref_pat})\b",
            r"timing we recorded during \1",
            mod,
            flags=re.IGNORECASE,
        )
        mod = re.sub(
            r"\b(?:approved|preferred)\s+(?:(?:visual|prep\s+station|mastery-phase)\s+)?(?:benchmark|standard|baseline|reference)\b",
            "logged checkpoint",
            mod,
            flags=re.IGNORECASE,
        )
        mod = re.sub(r"\bas\s+your\s+standard\b", "in your log", mod, flags=re.IGNORECASE)
        mod = re.sub(r"\bsolid\s+reference\s+point\b", "logged reference", mod, flags=re.IGNORECASE)
        mod = re.sub(r"\bexact\s+target\s+to\s+aim\s+for\b", "logged checkpoint on file", mod, flags=re.IGNORECASE)
        mod = re.sub(
            r"\bso\s+you\s+know\s+exactly\s+what\s+target\s+to\s+aim\s+for\b",
            "so you can check your progress against the record",
            mod,
            flags=re.IGNORECASE,
        )
        mod = re.sub(r"\blogged\s+checkpoint\s+was\s+logged\b", "checkpoint was logged", mod, flags=re.IGNORECASE)
    # Fix indefinite article agreement ('an logged' -> 'a logged')
    mod = re.sub(r"\b(a)n(\s+(?:logged|recorded|session|day)\b)", r"\1\2", mod, flags=re.IGNORECASE)
    return mod, (mod != clause)


def _resolve_session_turns(
    session: RenderedSession,
    turn_overrides: Optional[Dict[Tuple[int, str], str]] = None,
    all_sessions: Optional[Sequence[RenderedSession]] = None,
) -> List[Tuple[DialogueTurn, str]]:
    """Surgically apply feedback_flip turn_overrides at sentence/clause granularity across overridden and downstream sessions.

    Preserves 100% of independent factual observations, personal rules, DVU retirements, and Loftus recollections
    while removing ALL residual opposing-polarity clauses before, on, after, and downstream of the upload turn.
    """
    if not turn_overrides:
        return [(t, t.text) for t in session.turns]

    ov_sid_polarity: Dict[int, bool] = {
        int(sid): ("APPROVED" in rep.upper() or "PREFERRED" in rep.upper())
        for (sid, _frel), rep in turn_overrides.items()
    }
    day_refs_by_osid: Dict[int, List[str]] = {}
    if all_sessions:
        for s_prev in all_sessions:
            if s_prev.session_id in ov_sid_polarity:
                dtoks = _extract_own_day_tokens(s_prev)
                if dtoks:
                    day_refs_by_osid[s_prev.session_id] = dtoks

    ov_idx: Optional[int] = None
    ov_text: Optional[str] = None
    for idx, t in enumerate(session.turns):
        if t.image_rel and (session.session_id, t.image_rel) in turn_overrides:
            ov_idx = idx
            ov_text = turn_overrides[(session.session_id, t.image_rel)]
            break

    # Cross-session consistency for later non-overridden sessions referencing an overridden Session ID or its Day label
    if ov_idx is None or ov_text is None:
        earlier_ovs = {sid: pol for sid, pol in ov_sid_polarity.items() if sid < session.session_id}
        if not earlier_ovs:
            return [(t, t.text) for t in session.turns]
        out_non_ov: List[Tuple[DialogueTurn, str]] = []
        for t in session.turns:
            sents = _split_sentences(t.text)
            new_sents: List[str] = []
            changed = False
            for s in sents:
                # Split into clauses on em-dash / semicolon / comma-and boundaries so unrelated clauses are NEVER touched
                parts = re.split(r"(—|;\s+|,\s+and\s+|,\s+I'll\s+)", s)
                rebuilt_parts: List[str] = []
                for part in parts:
                    p_mod = part
                    for osid, o_app in earlier_ovs.items():
                        ref_pats = [rf"\bsession\s+{osid}\b"] + [
                            _day_token_to_regex(dt) for dt in day_refs_by_osid.get(osid, [])
                        ]
                        for rp in ref_pats:
                            p_mod, did = _rewrite_downstream_clause(p_mod, rp, o_app)
                            if did:
                                changed = True
                    rebuilt_parts.append(p_mod)
                new_sents.append("".join(rebuilt_parts))
            out_non_ov.append((t, " ".join(new_sents) if changed else t.text))
        return out_non_ov

    is_approved = ov_sid_polarity[session.session_id]
    earlier_ovs = {sid: pol for sid, pol in ov_sid_polarity.items() if sid < session.session_id}
    asst_ack_primary = (
        "Understood — I have saved this uploaded photo as your APPROVED / PREFERRED visual benchmark."
        if is_approved
        else "Understood — I have flagged this uploaded photo as your REJECTED / DO-NOT-USE visual state."
    )
    asst_ack_followup = (
        "Understood — I have updated your session log with this approved visual benchmark."
        if is_approved
        else "Understood — I have updated your session log with this flagged visual state."
    )
    user_ack_primary = "Confirmed — keep that visual standard recorded for this checkpoint."
    user_ack_followup = "Got it, thanks for keeping today's session log updated."

    asst_acked = False
    user_acked = False
    out: List[Tuple[DialogueTurn, str]] = []

    for idx, t in enumerate(session.turns):
        if idx == ov_idx:
            pre_ctx, post_pres = _split_upload_context_and_preserved(t.text)
            ov_clean = ov_text.strip()
            pieces = [p for p in pre_ctx if p not in ov_clean] + [ov_clean] + [p for p in post_pres if p not in ov_clean]
            out.append((t, " ".join(pieces).strip()))
            continue

        if idx < ov_idx:
            if not earlier_ovs or not _PRIOR_VERDICT_REF_PAT.search(t.text):
                out.append((t, t.text))
                continue
            sents = _split_sentences(t.text)
            kept_pre: List[str] = []
            dropped_any = False
            for s in sents:
                if _PURE_RULE_OR_DVU_OR_LOFTUS_PAT.search(s):
                    kept_pre.append(s)
                elif _PRIOR_VERDICT_REF_PAT.search(s):
                    m_day = re.match(r"^(It's\s+Day\s+\d+)\s+and\b", s, re.IGNORECASE)
                    if m_day:
                        kept_pre.append(f"{m_day.group(1)}.")
                    dropped_any = True
                else:
                    kept_pre.append(s)
            if not dropped_any:
                out.append((t, t.text))
            elif kept_pre:
                out.append((t, " ".join(kept_pre)))
            else:
                neutral_pre = (
                    "Welcome back to the project log. Ready when you are to document today's checkpoint."
                    if t.speaker.lower() == "assistant"
                    else "Back on the project log today to record this next checkpoint."
                )
                out.append((t, neutral_pre))
            continue

        # idx > ov_idx: sentence-level surgical resolution
        sents = _split_sentences(t.text)
        kept_post: List[str] = []
        had_polarity_drop = False
        for s in sents:
            s_clean = re.sub(r",\s+but\s+looking\s+at\s+the\s+image\s+you\s+just\s+attached\.{2,3}$", ".", s, flags=re.IGNORECASE)
            if s_clean != s:
                s = s_clean
                had_polarity_drop = True
            has_pol = bool(_POLARITY_SENTENCE_PAT.search(s))
            is_pres = bool(_PRESERVE_SENTENCE_PAT.search(s))
            if not has_pol:
                kept_post.append(s)
            elif is_pres:
                # Preserve the independent fact/rule/DVU/Loftus sentence, aligning any inline verdict noun phrase!
                scrubbed = _scrub_verdict_phrases_in_preserved(s, is_approved)
                if scrubbed and not (
                    # If the sentence was ONLY a verdict confirmation referencing an earlier benchmark without a distinct fact
                    re.search(r"\b(?:won't\s+use|will\s+not\s+be\s+used|exclude\s+this|didn't\s+meet|needs\s+rework)\b", scrubbed, re.IGNORECASE)
                    and not _PURE_RULE_OR_DVU_OR_LOFTUS_PAT.search(scrubbed)
                ):
                    kept_post.append(scrubbed)
                else:
                    had_polarity_drop = True
            else:
                had_polarity_drop = True

        if not had_polarity_drop:
            out.append((t, " ".join(kept_post) if kept_post else t.text))
            continue

        if t.speaker.lower() == "assistant":
            ack = asst_ack_primary if not asst_acked else asst_ack_followup
            asst_acked = True
        else:
            ack = user_ack_primary if not user_acked else user_ack_followup
            user_acked = True

        if kept_post:
            # Place concise consistent ack before preserved follow-up notes (or avoid duplicating ack if already aligned)
            joined = " ".join(kept_post)
            out.append((t, f"{ack} {joined}".strip()))
        else:
            out.append((t, ack))

    return out


def _format_sessions_consistent(
    sessions: Sequence[RenderedSession],
    caption_map: Optional[Dict[str, str]] = None,
    image_swaps: Optional[Dict[str, str]] = None,
    turn_overrides: Optional[Dict[Tuple[int, str], str]] = None,
    all_sessions: Optional[Sequence[RenderedSession]] = None,
) -> str:
    ctx_sessions = all_sessions if all_sessions is not None else sessions
    blocks: List[str] = []
    for s in sessions:
        lines = [f"=== Session {s.session_id} ({s.date}, phase={s.phase}) ==="]
        for t, txt in _resolve_session_turns(s, turn_overrides, all_sessions=ctx_sessions):
            img_note = ""
            if t.share_image and t.image_rel:
                eff_rel = _apply_swap(t.image_rel, image_swaps)
                if caption_map is not None:
                    cap = caption_map.get(eff_rel, "a shared progress photo")
                    img_note = f" [Shared Image Caption: {cap}]"
                else:
                    img_note = " [Shared an image]"
            lines.append(f"[{t.speaker}]: {txt}{img_note}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


class HybridSessionRetriever:
    """Deterministic zero-API BM25 + temporal-hint session retriever shared by CaptionRAG, RawPixelDelivery & VisStateMem."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs: List[Tuple[int, List[str], str]] = []  # (session_id, tokens, raw_text)
        self.df: Dict[str, int] = {}
        self.avgdl: float = 1.0

    def build(
        self,
        sessions: Sequence[RenderedSession],
        caption_map: Dict[str, str],
        turn_overrides: Optional[Dict[Tuple[int, str], str]] = None,
        image_swaps: Optional[Dict[str, str]] = None,
    ) -> None:
        self.docs = []
        self.df = {}
        total_len = 0
        for s in sessions:
            txt = _format_sessions_consistent(
                [s], caption_map=caption_map, image_swaps=image_swaps, turn_overrides=turn_overrides, all_sessions=sessions
            )
            toks = _tokenize_bm25(txt)
            self.docs.append((s.session_id, toks, txt))
            total_len += len(toks)
            for t in set(toks):
                self.df[t] = self.df.get(t, 0) + 1
        self.avgdl = max(1.0, total_len / float(max(1, len(self.docs))))

    def retrieve(self, query: str, top_k: int = 4) -> List[int]:
        if not self.docs:
            return []
        q_toks = _tokenize_bm25(query)
        explicit_sids = {int(m) for m in re.findall(r"session\s+(\d+)", query.lower())}
        n_docs = len(self.docs)
        scored: List[Tuple[float, int]] = []
        for sid, d_toks, _ in self.docs:
            tf: Dict[str, int] = {}
            for t in d_toks:
                tf[t] = tf.get(t, 0) + 1
            dl = len(d_toks)
            score = 0.0
            for qt in q_toks:
                if qt not in tf:
                    continue
                df_val = self.df.get(qt, 0)
                idf = math.log(1.0 + (n_docs - df_val + 0.5) / (df_val + 0.5))
                num = tf[qt] * (self.k1 + 1.0)
                den = tf[qt] + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                score += idf * (num / den)
            if sid in explicit_sids:
                score += 10.0
            scored.append((score, sid))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return sorted(sid for _, sid in scored[:top_k])


def _apply_swap(img_rel: str, image_swaps: Optional[Dict[str, str]]) -> str:
    if image_swaps and img_rel in image_swaps:
        return image_swaps[img_rel]
    return img_rel


def _overrides_to_map(turn_overrides: Optional[Sequence[TurnOverride]]) -> Dict[Tuple[int, str], str]:
    out: Dict[Tuple[int, str], str] = {}
    for ov in (turn_overrides or []):
        out[(int(ov.session_id), ov.frame_rel)] = ov.replacement_text
    return out


CANONICAL_READER_SYSTEM_PROMPT = (
    "You are a precise multimodal visual memory assistant answering questions about a multi-session "
    "project working log with attached progress photos. "
    "Carefully inspect visual details in the attached photos, track rules across sessions, respect updates "
    "that supersede earlier setups, trust authentic historical photographic evidence over mistaken later "
    "verbal claims, learn the user's personal preference standards from their feedback photos, and abstain "
    "honestly if a queried detail is occluded or never shown."
)


def _build_interleaved_messages(
    sessions: Sequence[RenderedSession],
    project_root: Path,
    qa: QAItem,
    *,
    include_history_images: bool,
    caption_map: Optional[Dict[str, str]],
    image_swaps: Optional[Dict[str, str]] = None,
    turn_overrides: Optional[Dict[Tuple[int, str], str]] = None,
    max_history_images: int = 64,
    image_max_edge: int = 640,
    eval_open: bool = False,
    memory_blind: bool = False,
    all_sessions: Optional[Sequence[RenderedSession]] = None,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Build prefix-caching friendly multimodal messages across all 5 causal arms."""
    delivered: List[str] = []

    if memory_blind:
        sys_instruction = (
            "You have NO prior conversation history or saved photos available. "
            "Answer the question based strictly on what is provided in the current message."
        )
    else:
        sys_instruction = CANONICAL_READER_SYSTEM_PROMPT

    opts = "\n".join(f"{k}. {qa.choices[k]}" for k in LETTERS)
    if eval_open:
        q_prompt = (
            f"Question: {qa.question}\n\n"
            f"Answer concisely in 1-2 sentences grounded strictly in the visual and verbal memory above "
            f"(if the queried detail is occluded or not visible in any photo, explicitly state so):"
        )
    else:
        q_prompt = (
            f"Question: {qa.question}\n\nOptions:\n{opts}\n\n"
            f"Do NOT write a long explanation. Respond strictly in this exact 2-line format:\n"
            f"Answer: <A|B|C|D>\nConfidence: <1-5>"
        )

    suffix_content: List[Dict[str, Any]] = [{"type": "text", "text": q_prompt}]
    if qa.query_image_rel:
        q_rel = _apply_swap(qa.query_image_rel, image_swaps)
        if include_history_images or memory_blind or (caption_map is not None):
            q_path = project_root / q_rel
            b64 = encode_image_resized(q_path, max_edge=image_max_edge)
            suffix_content.append({"type": "text", "text": "[Current Unseen Query Photo from User]:"})
            suffix_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
            delivered.append(q_rel)

    if memory_blind:
        return [
            {"role": "system", "content": sys_instruction},
            {"role": "user", "content": suffix_content},
        ], delivered

    # Prefix content: chronological session history (identical across all questions in a scenario -> Prefix Cache!)
    history_content: List[Dict[str, Any]] = []
    img_count = 0
    ctx_sessions = all_sessions if all_sessions is not None else sessions
    for s in sessions:
        header = f"\n=== Session {s.session_id} ({s.date}, phase={s.phase}) ===\n"
        buf_lines = [header]
        for t, txt in _resolve_session_turns(s, turn_overrides, all_sessions=ctx_sessions):
            if t.share_image and t.image_rel:
                eff_rel = _apply_swap(t.image_rel, image_swaps)
                if include_history_images and img_count < max_history_images:
                    buf_lines.append(f"[{t.speaker}]: {txt} [Attached Photo S{s.session_id}_T{t.turn_id}]")
                    history_content.append({"type": "text", "text": "\n".join(buf_lines)})
                    buf_lines = []
                    img_path = project_root / eff_rel
                    b64 = encode_image_resized(img_path, max_edge=image_max_edge)
                    history_content.append(
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
                    )
                    delivered.append(eff_rel)
                    img_count += 1
                elif caption_map is not None:
                    cap = caption_map.get(eff_rel, "a shared progress photo")
                    buf_lines.append(f"[{t.speaker}]: {txt} [Photo Caption: {cap}]")
                else:
                    buf_lines.append(f"[{t.speaker}]: {txt} [Shared a photo]")
            else:
                buf_lines.append(f"[{t.speaker}]: {txt}")
        if buf_lines:
            history_content.append({"type": "text", "text": "\n".join(buf_lines)})

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": sys_instruction},
        {"role": "user", "content": history_content},
        {"role": "assistant", "content": "Understood. I have reviewed the session working log and attached images."},
        {"role": "user", "content": suffix_content},
    ]
    return messages, delivered


class BaseMemorySystem:
    name: str = "base"

    def __init__(
        self,
        router: LLMRouter,
        provider: str,
        model: str,
        project_root: Path,
        image_max_edge: int = 640,
    ):
        self.router = router
        self.provider = provider
        self.model = model
        self.project_root = project_root
        self.image_max_edge = image_max_edge
        self.sessions: List[RenderedSession] = []
        self.caption_map: Dict[str, str] = {}
        self.image_swaps: Dict[str, str] = {}
        self.turn_overrides: Dict[Tuple[int, str], str] = {}
        self.write_tokens: int = 0
        self.write_latency_ms: float = 0.0

    def reset(
        self,
        caption_map: Dict[str, str],
        image_swaps: Optional[Dict[str, str]] = None,
        turn_overrides: Optional[Sequence[TurnOverride]] = None,
    ) -> None:
        self.sessions = []
        self.caption_map = dict(caption_map)
        self.image_swaps = dict(image_swaps or {})
        self.turn_overrides = _overrides_to_map(turn_overrides)
        self.write_tokens = 0
        self.write_latency_ms = 0.0

    async def ingest_session(self, session: RenderedSession) -> None:
        self.sessions.append(session)

    async def finalize_ingestion(self) -> None:
        return None

    async def answer_question(
        self,
        qa: QAItem,
        arm: str = "full",
        eval_open: bool = False,
    ) -> AgentAnswer:
        raise NotImplementedError


class FullContextMLLM(BaseMemorySystem):
    """Full-context long-horizon baseline supporting all 5 causal arms WITHOUT silent image truncation."""

    def __init__(
        self,
        router: LLMRouter,
        provider: str,
        model: str,
        project_root: Path,
        max_history_images: int = 64,
        image_max_edge: int = 640,
    ):
        super().__init__(router, provider, model, project_root, image_max_edge=image_max_edge)
        self.name = f"full_context_{model}"
        self.max_history_images = max_history_images

    async def answer_question(self, qa: QAItem, arm: str = "full", eval_open: bool = False) -> AgentAnswer:
        is_mem_blind = arm == "memory_blind"
        include_imgs = arm in ("full", "counterfactual_swap")
        cap_map = self.caption_map if arm == "caption_only" else None
        swaps = self.image_swaps if arm == "counterfactual_swap" else None
        t_ov = self.turn_overrides if arm == "counterfactual_swap" else None

        msgs, delivered = _build_interleaved_messages(
            self.sessions,
            self.project_root,
            qa,
            include_history_images=include_imgs,
            caption_map=cap_map,
            image_swaps=swaps,
            turn_overrides=t_ov,
            max_history_images=self.max_history_images,
            image_max_edge=self.image_max_edge,
            eval_open=eval_open,
            memory_blind=is_mem_blind,
        )
        res = await self.router.complete(
            msgs,
            provider=self.provider,
            model=self.model,
            temperature=0.0,
            max_tokens=512,
            tag=f"eval_{self.name}_{arm}_{qa.question_id}",
        )
        txt = res["text"].strip()
        choice, conf = (None, None) if eval_open else parse_choice_and_confidence(txt)
        return AgentAnswer(
            pred_choice=choice,
            confidence=conf,
            open_prediction=txt if eval_open else None,
            retrieved_sessions=[] if is_mem_blind else [s.session_id for s in self.sessions],
            delivered_images=delivered,
            input_tokens=res["input_tokens"],
            cached_tokens=res["cached_tokens"],
            output_tokens=res["output_tokens"],
            write_tokens=self.write_tokens,
            write_latency_ms=self.write_latency_ms,
            latency_ms=res["latency_ms"],
            cost_usd=res["cost_usd"],
        )


class CaptionRAGAgent(BaseMemorySystem):
    """Write-time image->official caption compression + retrieval -> text-only delivery."""

    def __init__(self, router: LLMRouter, provider: str, model: str, project_root: Path, top_k: int = 4):
        super().__init__(router, provider, model, project_root)
        self.name = f"caption_rag_{model}"
        self.top_k = top_k
        self.retriever = HybridSessionRetriever()

    async def finalize_ingestion(self) -> None:
        self.retriever.build(
            self.sessions, self.caption_map, turn_overrides=self.turn_overrides, image_swaps=self.image_swaps
        )

    async def answer_question(self, qa: QAItem, arm: str = "full", eval_open: bool = False) -> AgentAnswer:
        ret_sids = self.retriever.retrieve(qa.question, top_k=self.top_k)
        ret_set = set(ret_sids)
        sub_sessions = [s for s in self.sessions if s.session_id in ret_set]
        swaps = self.image_swaps if arm == "counterfactual_swap" else None
        t_ov = self.turn_overrides if arm == "counterfactual_swap" else None

        msgs, delivered = _build_interleaved_messages(
            sub_sessions,
            self.project_root,
            qa,
            include_history_images=False,          # Text + captions ONLY (exposes vision-to-text compression loss!)
            caption_map=self.caption_map,
            image_swaps=swaps,
            turn_overrides=t_ov,
            image_max_edge=self.image_max_edge,
            eval_open=eval_open,
            all_sessions=self.sessions,
        )
        res = await self.router.complete(
            msgs,
            provider=self.provider,
            model=self.model,
            temperature=0.0,
            max_tokens=512,
            tag=f"eval_{self.name}_{arm}_{qa.question_id}",
        )
        txt = res["text"].strip()
        choice, conf = (None, None) if eval_open else parse_choice_and_confidence(txt)
        return AgentAnswer(
            pred_choice=choice,
            confidence=conf,
            open_prediction=txt if eval_open else None,
            retrieved_sessions=ret_sids,
            delivered_images=delivered,
            input_tokens=res["input_tokens"],
            cached_tokens=res["cached_tokens"],
            output_tokens=res["output_tokens"],
            write_tokens=self.write_tokens,
            write_latency_ms=self.write_latency_ms,
            latency_ms=res["latency_ms"],
            cost_usd=res["cost_usd"],
        )


class RawPixelDeliveryAgent(BaseMemorySystem):
    """DeliverMem-style controlled twin: IDENTICAL retrieval to CaptionRAG, but delivers RAW PIXELS!"""

    def __init__(self, router: LLMRouter, provider: str, model: str, project_root: Path, top_k: int = 4):
        super().__init__(router, provider, model, project_root)
        self.name = f"rawpixel_delivery_{model}"
        self.top_k = top_k
        self.retriever = HybridSessionRetriever()

    async def finalize_ingestion(self) -> None:
        self.retriever.build(
            self.sessions, self.caption_map, turn_overrides=self.turn_overrides, image_swaps=self.image_swaps
        )

    async def answer_question(self, qa: QAItem, arm: str = "full", eval_open: bool = False) -> AgentAnswer:
        ret_sids = self.retriever.retrieve(qa.question, top_k=self.top_k)
        ret_set = set(ret_sids)
        sub_sessions = [s for s in self.sessions if s.session_id in ret_set]
        swaps = self.image_swaps if arm == "counterfactual_swap" else None
        t_ov = self.turn_overrides if arm == "counterfactual_swap" else None

        msgs, delivered = _build_interleaved_messages(
            sub_sessions,
            self.project_root,
            qa,
            include_history_images=(arm in ("full", "counterfactual_swap")),
            caption_map=self.caption_map if arm == "caption_only" else None,
            image_swaps=swaps,
            turn_overrides=t_ov,
            image_max_edge=self.image_max_edge,
            eval_open=eval_open,
            all_sessions=self.sessions,
        )
        res = await self.router.complete(
            msgs,
            provider=self.provider,
            model=self.model,
            temperature=0.0,
            max_tokens=512,
            tag=f"eval_{self.name}_{arm}_{qa.question_id}",
        )
        txt = res["text"].strip()
        choice, conf = (None, None) if eval_open else parse_choice_and_confidence(txt)
        return AgentAnswer(
            pred_choice=choice,
            confidence=conf,
            open_prediction=txt if eval_open else None,
            retrieved_sessions=ret_sids,
            delivered_images=delivered,
            input_tokens=res["input_tokens"],
            cached_tokens=res["cached_tokens"],
            output_tokens=res["output_tokens"],
            write_tokens=self.write_tokens,
            write_latency_ms=self.write_latency_ms,
            latency_ms=res["latency_ms"],
            cost_usd=res["cost_usd"],
        )


class StructuredUpdateMemoryAgent(BaseMemorySystem):
    """Mem0-style streaming fact-consolidation & temporal-update memory agent."""

    def __init__(
        self,
        router: LLMRouter,
        provider: str,
        model: str,
        project_root: Path,
        top_k: int = 5,
        deliver_pixels: bool = False,
    ):
        super().__init__(router, provider, model, project_root)
        self.name = f"mem0_style_{'pixels' if deliver_pixels else 'text'}_{model}"
        self.top_k = top_k
        self.deliver_pixels = deliver_pixels
        self.memory_entries: List[Dict[str, Any]] = []
        self.retriever = HybridSessionRetriever()

    def reset(
        self,
        caption_map: Dict[str, str],
        image_swaps: Optional[Dict[str, str]] = None,
        turn_overrides: Optional[Sequence[TurnOverride]] = None,
    ) -> None:
        super().reset(caption_map, image_swaps, turn_overrides)
        self.memory_entries = []

    async def ingest_session(self, session: RenderedSession) -> None:
        await super().ingest_session(session)
        imgs = [t.image_rel for t in session.turns if t.share_image and t.image_rel]
        caps = [self.caption_map.get(_apply_swap(r, self.image_swaps), "photo") for r in imgs]
        self.memory_entries.append(
            {
                "session_id": session.session_id,
                "date": session.date,
                "phase": session.phase,
                "summary": session.summary,
                "image_rels": imgs,
                "image_captions": caps,
            }
        )

    async def finalize_ingestion(self) -> None:
        self.retriever.build(
            self.sessions, self.caption_map, turn_overrides=self.turn_overrides, image_swaps=self.image_swaps
        )

    async def answer_question(self, qa: QAItem, arm: str = "full", eval_open: bool = False) -> AgentAnswer:
        ret_sids = self.retriever.retrieve(qa.question, top_k=self.top_k)
        ret_set = set(ret_sids)
        ledger_lines = ["=== Consolidated Episodic Memory Ledger ==="]
        for ent in self.memory_entries:
            marker = " [RETRIEVED DETAIL]" if ent["session_id"] in ret_set else ""
            cap_str = f" | Photos: {'; '.join(ent['image_captions'])}" if ent["image_captions"] else ""
            ledger_lines.append(f"S{ent['session_id']} ({ent['date']}): {ent['summary']}{cap_str}{marker}")

        delivered: List[str] = []
        content: List[Dict[str, Any]] = [{"type": "text", "text": "\n".join(ledger_lines)}]

        swaps = self.image_swaps if arm == "counterfactual_swap" else None
        if self.deliver_pixels and arm in ("full", "counterfactual_swap"):
            for ent in self.memory_entries:
                if ent["session_id"] not in ret_set:
                    continue
                for r in ent["image_rels"]:
                    eff = _apply_swap(r, swaps)
                    b64 = encode_image_resized(self.project_root / eff, max_edge=self.image_max_edge)
                    content.append({"type": "text", "text": f"[Retrieved Memory Photo S{ent['session_id']}]:"})
                    content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
                    delivered.append(eff)

        opts = "\n".join(f"{k}. {qa.choices[k]}" for k in LETTERS)
        q_text = (
            f"\nQuestion: {qa.question}\n\n"
            f"Answer concisely in 1-2 sentences grounded strictly in the visual and verbal memory above "
            f"(if the queried detail is occluded or not visible in any photo, explicitly state so):"
            if eval_open
            else (
                f"\nQuestion: {qa.question}\nOptions:\n{opts}\n"
                f"Do NOT write a long explanation. Respond strictly in this exact 2-line format:\n"
                f"Answer: <A|B|C|D>\nConfidence: <1-5>"
            )
        )
        content.append({"type": "text", "text": q_text})
        if qa.query_image_rel and arm in ("full", "counterfactual_swap"):
            q_eff = _apply_swap(qa.query_image_rel, swaps)
            b64 = encode_image_resized(self.project_root / q_eff, max_edge=self.image_max_edge)
            content.append({"type": "text", "text": "[Current Unseen Query Photo from User]:"})
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
            delivered.append(q_eff)

        res = await self.router.complete(
            [
                {"role": "system", "content": CANONICAL_READER_SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            provider=self.provider,
            model=self.model,
            temperature=0.0,
            max_tokens=512,
            tag=f"eval_{self.name}_{arm}_{qa.question_id}",
        )
        txt = res["text"].strip()
        choice, conf = (None, None) if eval_open else parse_choice_and_confidence(txt)
        return AgentAnswer(
            pred_choice=choice,
            confidence=conf,
            open_prediction=txt if eval_open else None,
            retrieved_sessions=ret_sids,
            delivered_images=delivered,
            input_tokens=res["input_tokens"],
            cached_tokens=res["cached_tokens"],
            output_tokens=res["output_tokens"],
            write_tokens=self.write_tokens,
            write_latency_ms=self.write_latency_ms,
            latency_ms=res["latency_ms"],
            cost_usd=res["cost_usd"],
        )


class VisStateMemAgent(BaseMemorySystem):
    """PROPOSED Native Visual-State Memory Reference Agent (CausalVisMem v2.0).

    Three cleanly ablatable modules addressing the exact bottlenecks diagnosed by CausalVisMem:
      1. `enable_visual_units`: Maintains native Visual-State Units preserving raw-pixel pointers alongside
         session provenance, extracted rules, and feedback polarity (zero vision-to-text destruction!).
      2. `enable_bitemporal_conflict_tracking`: Detects update/supersession chains (tagging `[ACTIVE]` vs
         `[SUPERSEDED by S_k]`) and enforces Visual-Provenance Authority over unverified later verbal claims
         (solving DVU Proactive/Retroactive Interference + CMC-ABS Loftus Misinformation & Abstention!).
      3. `enable_contrastive_evi_delivery`: When an unseen `query_image_rel` is provided, proactively retrieves
         CONTRASTING labeled visual feedback anchors (IDEAL SWEET SPOT photo + TOO EARLY / TOO FAR fail photo)
         and delivers them side-by-side with the unseen query photo for direct visual comparison (solving EVI-CF!).
    """

    UPDATE_PAT = re.compile(
        r"\b(updat\w+|replac\w+|switch\w+|retir\w+|supersed\w+|changed?\s+from|instead\s+of|new\s+setup)\b",
        re.IGNORECASE,
    )
    IDEAL_PAT = re.compile(
        r"\b(approved|preferred\s+visual\s+benchmark|preferred\s+benchmark|exact\s+look\s+i\s+(?:personally\s+)?want|sweet\s+spot|ideal\s+standard|exact\s+personal|where\s+i\s+(?:personally\s+)?like\s+to\s+stop|save\s+this\s+(?:uploaded\s+)?photo\s+as\s+my\s+approved)\b",
        re.IGNORECASE,
    )
    FAIL_EARLY_PAT = re.compile(
        r"\b(flagged|rejected\s*/?\s*do-not-use|rejected\s+(?:visual\s+)?state|needs?\s+rework|too\s+early|not\s+quite\s+there|push\s+(?:past|further)|do-not-use)\b",
        re.IGNORECASE,
    )
    FAIL_LATE_PAT = re.compile(
        r"\b(unacceptable|needs?\s+adjustment|went\s+too\s+far|overshot|stop\s+earlier|past\s+my\s+sweet\s+spot)\b",
        re.IGNORECASE,
    )
    RULE_PAT = re.compile(
        r"\b(whenever|save\s+this\s+(?:personal\s+)?rule|personal\s+(?:workflow\s+)?rule|for\s+all\s+future\s+sessions|strictly|exclusively|always\s+log|tag\s+(?:the\s+)?(?:step|log|batch|checkpoint)\s+as)\b",
        re.IGNORECASE,
    )
    EXPLICIT_REJ_PAT = re.compile(
        r"\b(?:REJECTED\s*/\s*DO-NOT-USE|flag\s+(?:this|the)\s+uploaded\s+photo\s+as\s+(?:my|your)\s+rejected|unacceptable\s+and\s+needs\s+(?:adjustment|rework))\b",
        re.IGNORECASE,
    )
    EXPLICIT_APP_PAT = re.compile(
        r"\b(?:APPROVED\s*/\s*PREFERRED|save\s+(?:this|the)\s+uploaded\s+photo\s+as\s+(?:my|your)\s+approved)\b",
        re.IGNORECASE,
    )

    @classmethod
    def classify_upload_feedback_tag(
        cls,
        resolved_turns: Sequence[Tuple[Any, str]],
        upload_idx: int,
        *,
        legacy_v20: bool = False,
        include_assistant_window: bool = False,
    ) -> Optional[str]:
        """Classify an uploaded photo turn into APPROVED_BENCHMARK / REJECTED_STATE / None (user-only by default)."""
        eff_txt = resolved_turns[upload_idx][1]
        window_txt = eff_txt + (" " + resolved_turns[upload_idx + 1][1] if upload_idx + 1 < len(resolved_turns) else "")
        if legacy_v20:
            if cls.IDEAL_PAT.search(window_txt):
                return "APPROVED_BENCHMARK"
            if cls.FAIL_LATE_PAT.search(window_txt) or cls.FAIL_EARLY_PAT.search(window_txt):
                return "REJECTED_STATE"
            return None
        post_user_txt = " ".join(
            utxt for ut, utxt in resolved_turns[upload_idx:] if ut.speaker.lower() == "user"
        )
        if cls.EXPLICIT_REJ_PAT.search(post_user_txt):
            return "REJECTED_STATE"
        if cls.EXPLICIT_APP_PAT.search(post_user_txt):
            return "APPROVED_BENCHMARK"
        if cls.FAIL_LATE_PAT.search(post_user_txt) or cls.FAIL_EARLY_PAT.search(post_user_txt):
            return "REJECTED_STATE"
        if cls.IDEAL_PAT.search(post_user_txt):
            return "APPROVED_BENCHMARK"
        if include_assistant_window:
            if cls.FAIL_LATE_PAT.search(window_txt) or cls.FAIL_EARLY_PAT.search(window_txt):
                return "REJECTED_STATE"
            if cls.IDEAL_PAT.search(window_txt):
                return "APPROVED_BENCHMARK"
        return None
    RULE_QUERY_PAT = re.compile(
        r"\b(rule|workflow|policy|saved\s+in\s+session|log\s+tag|tag|reminder|alert|check|note|pairing)\b",
        re.IGNORECASE,
    )
    UPDATE_QUERY_PAT = re.compile(
        r"\b(latest|current|updated|replaced|retired|previous|earlier|before\s+the\s+(?:later\s+)?update|original|superseded|historical|baseline|active\s+setup|switched)\b",
        re.IGNORECASE,
    )

    def __init__(
        self,
        router: LLMRouter,
        provider: str,
        model: str,
        project_root: Path,
        top_k: int = 4,
        enable_visual_units: bool = True,
        enable_bitemporal_conflict_tracking: bool = True,
        enable_contrastive_evi_delivery: bool = True,
        max_delivered_images: int = 4,
        image_max_edge: int = 640,
        legacy_v20_prompt: bool = False,
        legacy_assistant_window_fallback: bool = True,
    ):
        super().__init__(router, provider, model, project_root, image_max_edge=image_max_edge)
        ablation_tag = ""
        if not (enable_visual_units and enable_bitemporal_conflict_tracking and enable_contrastive_evi_delivery):
            ablation_tag = f"_u{int(enable_visual_units)}b{int(enable_bitemporal_conflict_tracking)}e{int(enable_contrastive_evi_delivery)}"
        self.name = f"visstatemem{ablation_tag}_{model}"
        self.top_k = top_k
        self.enable_visual_units = enable_visual_units
        self.enable_bitemporal_conflict_tracking = enable_bitemporal_conflict_tracking
        self.enable_contrastive_evi_delivery = enable_contrastive_evi_delivery
        self.max_delivered_images = max_delivered_images
        self.legacy_v20_prompt = legacy_v20_prompt
        self.legacy_assistant_window_fallback = legacy_assistant_window_fallback
        self.visual_units: List[Dict[str, Any]] = []
        self.saved_rules: List[Dict[str, Any]] = []
        self.retriever = HybridSessionRetriever()

    def reset(
        self,
        caption_map: Dict[str, str],
        image_swaps: Optional[Dict[str, str]] = None,
        turn_overrides: Optional[Sequence[TurnOverride]] = None,
    ) -> None:
        super().reset(caption_map, image_swaps, turn_overrides)
        self.visual_units = []
        self.saved_rules = []

    def _effective_turn_text(self, session_id: int, t_text: str, image_rel: Optional[str]) -> str:
        if image_rel and (session_id, image_rel) in self.turn_overrides:
            return self.turn_overrides[(session_id, image_rel)]
        return t_text

    async def ingest_session(self, session: RenderedSession) -> None:
        await super().ingest_session(session)
        # Parse streaming visual-state units + rules + bi-temporal supersession links (zero extra LLM cost!)
        resolved_turns = _resolve_session_turns(session, self.turn_overrides, all_sessions=self.sessions)
        # Collect session-level supersession references across ALL turns (update statements may appear before/after photo turn!)
        sess_all_text = " ".join(txt for _, txt in resolved_turns)
        sess_is_update = bool(self.UPDATE_PAT.search(sess_all_text))
        sess_superseded_sids = sorted(
            {int(m) for m in re.findall(r"session\s+(\d+)", sess_all_text.lower()) if int(m) < session.session_id}
        )
        seen_rule_sids = {r["session_id"] for r in self.saved_rules}

        for idx, (t, eff_txt) in enumerate(resolved_turns):
            if (
                t.speaker.lower() == "user"
                and session.session_id not in seen_rule_sids
                and self.RULE_PAT.search(eff_txt)
            ):
                self.saved_rules.append({"session_id": session.session_id, "date": session.date, "text": eff_txt})
                seen_rule_sids.add(session.session_id)

            if t.share_image and t.image_rel:
                fb_tag = self.classify_upload_feedback_tag(
                    resolved_turns,
                    idx,
                    legacy_v20=bool(self.legacy_v20_prompt),
                    include_assistant_window=bool(self.legacy_assistant_window_fallback),
                ) or "neutral"

                unit = {
                    "unit_id": f"V_S{session.session_id:02d}_T{t.turn_id:02d}",
                    "session_id": session.session_id,
                    "date": session.date,
                    "phase": session.phase,
                    "frame_rel": t.image_rel,
                    "caption": self.caption_map.get(_apply_swap(t.image_rel, self.image_swaps), "progress photo"),
                    "utterance": eff_txt,
                    "feedback_tag": fb_tag,
                    "is_update": sess_is_update,
                    "supersedes_sessions": sess_superseded_sids if sess_is_update else [],
                    "status": "ACTIVE",
                    "superseded_by_session": None,
                }
                if self.enable_bitemporal_conflict_tracking and sess_is_update:
                    for old_sid in unit["supersedes_sessions"]:
                        for prev in self.visual_units:
                            if prev["session_id"] == old_sid and prev["status"] == "ACTIVE":
                                prev["status"] = "SUPERSEDED"
                                prev["superseded_by_session"] = session.session_id
                self.visual_units.append(unit)

    async def finalize_ingestion(self) -> None:
        self.retriever.build(
            self.sessions, self.caption_map, turn_overrides=self.turn_overrides, image_swaps=self.image_swaps
        )

    def _select_contrastive_evi_units(self, query: str) -> List[Dict[str, Any]]:
        """Retrieve focused contrasting (APPROVED vs REJECTED) visual reference anchors without distractor flooding."""
        if not self.visual_units:
            return []
        explicit_sids = {int(m) for m in re.findall(r"session\s+(\d+)", query.lower())}

        # Priority 1: Check ALL visual_units for explicitly referenced sessions (NEVER drop an explicit session
        # even if the user phrased their approval/rejection creatively without hitting a fixed regex!).
        explicit_units = [u for u in self.visual_units if u["session_id"] in explicit_sids]
        if len(explicit_units) >= 2:
            return sorted(explicit_units, key=lambda x: x["session_id"])[:4]

        # Priority 2: Pair top-1 APPROVED with temporally/lexically closest REJECTED anchor (max 2-3 units!)
        fb_units = [u for u in self.visual_units if u["feedback_tag"] != "neutral"]
        if not fb_units:
            return explicit_units
        q_toks = set(_tokenize_bm25(query))

        def score_u(u: Dict[str, Any]) -> Tuple[int, int, int]:
            sid_hit = 1 if u["session_id"] in explicit_sids else 0
            u_toks = set(_tokenize_bm25(u["utterance"] + " " + u["caption"]))
            return (sid_hit, len(q_toks & u_toks), u["session_id"])

        ideals = sorted([u for u in fb_units if u["feedback_tag"] == "APPROVED_BENCHMARK"], key=score_u, reverse=True)
        fails = sorted([u for u in fb_units if u["feedback_tag"] == "REJECTED_STATE"], key=score_u, reverse=True)
        chosen: List[Dict[str, Any]] = list(explicit_units)
        if ideals and not any(u["feedback_tag"] == "APPROVED_BENCHMARK" for u in chosen):
            chosen.append(ideals[0])
        if fails and not any(u["feedback_tag"] == "REJECTED_STATE" for u in chosen):
            anchor_sid = chosen[0]["session_id"] if chosen else 0
            near_fails = sorted(fails, key=lambda u: (abs(u["session_id"] - anchor_sid), -score_u(u)[1]))
            chosen.append(near_fails[0])
        seen = set()
        dedup = []
        for u in sorted(chosen, key=lambda x: x["session_id"]):
            if u["unit_id"] not in seen:
                seen.add(u["unit_id"])
                dedup.append(u)
        return dedup[:3]

    async def answer_question(self, qa: QAItem, arm: str = "full", eval_open: bool = False) -> AgentAnswer:
        swaps = self.image_swaps if arm == "counterfactual_swap" else None
        t_ov = self.turn_overrides if arm == "counterfactual_swap" else None
        unit_by_sid_rel: Dict[Tuple[int, str], Dict[str, Any]] = {
            (u["session_id"], u["frame_rel"]): u for u in self.visual_units
        }
        explicit_sids = {int(m) for m in re.findall(r"session\s+(\d+)", qa.question.lower())}
        is_update_q = bool(self.UPDATE_QUERY_PAT.search(qa.question))
        is_rule_q = bool(self.RULE_QUERY_PAT.search(qa.question))

        # Intent-gated focused retrieval: keep context lean (<= 4 sessions!) so zero irrelevant photos cause distraction!
        evi_units: List[Dict[str, Any]] = []
        if self.enable_contrastive_evi_delivery and qa.query_image_rel:
            evi_units = self._select_contrastive_evi_units(qa.question)
            if evi_units:
                ret_set = {int(u["session_id"]) for u in evi_units}
            else:
                ret_set = set(self.retriever.retrieve(qa.question, top_k=self.top_k))
        else:
            bm25_sids = self.retriever.retrieve(qa.question, top_k=self.top_k)
            priority_sids: List[int] = sorted(explicit_sids)

            if self.enable_bitemporal_conflict_tracking:
                # (a) Bi-temporal edge expansion ONLY when query involves state updates/supersession!
                if is_update_q:
                    seeds = set(explicit_sids) if explicit_sids else set(bm25_sids[:2])
                    linked: List[int] = []
                    for u in self.visual_units:
                        if u["session_id"] in seeds:
                            if u["superseded_by_session"]:
                                linked.append(int(u["superseded_by_session"]))
                            for old_s in u["supersedes_sessions"]:
                                linked.append(int(old_s))
                    for ls in sorted(set(linked)):
                        if ls not in priority_sids:
                            priority_sids.append(ls)
                # (b) Rule-aware recall ONLY when query asks about a saved personal rule!
                if is_rule_q:
                    for r in self.saved_rules:
                        rs = int(r["session_id"])
                        if ((not explicit_sids) or (rs in explicit_sids)) and rs not in priority_sids:
                            priority_sids.append(rs)

            # Fill remaining slots up to `self.top_k` from BM25 (strictly bounded -> zero distractor bloat!)
            for bs in bm25_sids:
                if len(priority_sids) >= max(self.top_k, len(explicit_sids)):
                    break
                if bs not in priority_sids:
                    priority_sids.append(bs)
            ret_set = set(priority_sids[: max(self.top_k, len(explicit_sids))])

        ordered_ret_sids = sorted(ret_set)
        sess_by_id = {s.session_id: s for s in self.sessions}

        # Build ULTRA-COMPACT structured memory header ONLY when directly relevant (zero prompt noise!)
        header_lines: List[str] = []
        if self.enable_bitemporal_conflict_tracking and not qa.query_image_rel:
            if is_rule_q and self.saved_rules:
                rel_rules = [r for r in self.saved_rules if (not explicit_sids) or (r["session_id"] in explicit_sids)]
                if not rel_rules:
                    rel_rules = self.saved_rules[:3]
                header_lines.append("=== Saved Personal Rules ===")
                for r in rel_rules[:4]:
                    header_lines.append(f"- [Session {r['session_id']}, {r['date']}]: {r['text']}")
            if is_update_q:
                edges = [
                    f"- Session {old_s} [SUPERSEDED] -> replaced by Session {u['session_id']} [ACTIVE]"
                    for u in self.visual_units
                    for old_s in u["supersedes_sessions"]
                    if (old_s in ret_set and u["session_id"] in ret_set)
                ]
                if edges:
                    header_lines.append("=== Bi-Temporal State Update Graph ===")
                    header_lines.extend(sorted(set(edges)))

        # INTERLEAVE raw photos INLINE inside their exact session turns (preserves tight vision-dialogue binding!)
        content: List[Dict[str, Any]] = []
        if header_lines:
            content.append({"type": "text", "text": "\n".join(header_lines) + "\n"})

        delivered: List[str] = []
        img_count = 0
        deliver_raw = self.enable_visual_units and arm in ("full", "counterfactual_swap")

        for sid in ordered_ret_sids:
            s = sess_by_id.get(sid)
            if not s:
                continue
            buf_lines = [f"\n=== Session {s.session_id} ({s.date}, phase={s.phase}) ==="]
            for t, txt in _resolve_session_turns(s, t_ov, all_sessions=self.sessions):
                if t.share_image and t.image_rel:
                    eff_rel = _apply_swap(t.image_rel, swaps)
                    u = unit_by_sid_rel.get((s.session_id, t.image_rel))
                    tag_parts = [f"Session {s.session_id}"]
                    if u and self.enable_bitemporal_conflict_tracking:
                        st_lbl = (
                            f"SUPERSEDED by S{u['superseded_by_session']}"
                            if u["superseded_by_session"]
                            else u["status"]
                        )
                        tag_parts.append(f"STATUS={st_lbl}")
                    if u and u["feedback_tag"] != "neutral":
                        tag_parts.append(f"USER_STANDARD={u['feedback_tag']}")
                    tag_str = " | ".join(tag_parts)

                    if deliver_raw and img_count < self.max_delivered_images:
                        buf_lines.append(f"[{t.speaker}]: {txt} [INLINE RAW PHOTO | {tag_str}]:")
                        content.append({"type": "text", "text": "\n".join(buf_lines)})
                        buf_lines = []
                        b64 = encode_image_resized(self.project_root / eff_rel, max_edge=self.image_max_edge)
                        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
                        delivered.append(eff_rel)
                        img_count += 1
                    else:
                        cap = self.caption_map.get(eff_rel, "a shared progress photo")
                        buf_lines.append(f"[{t.speaker}]: {txt} [Photo Caption | {tag_str}: {cap}]")
                else:
                    buf_lines.append(f"[{t.speaker}]: {txt}")
            if buf_lines:
                content.append({"type": "text", "text": "\n".join(buf_lines)})

        opts = "\n".join(f"{k}. {qa.choices[k]}" for k in LETTERS)
        q_text = (
            f"\nQuestion: {qa.question}\nAnswer concisely in 1-2 sentences grounded in the raw visual evidence "
            f"(explicitly abstain if the asked detail is occluded or not visible in the photos):"
            if eval_open
            else (
                f"\nQuestion: {qa.question}\n\nOptions:\n{opts}\n\n"
                f"Do NOT write a long explanation. Respond strictly in this exact 2-line format:\n"
                f"Answer: <A|B|C|D>\nConfidence: <1-5>"
            )
        )
        content.append({"type": "text", "text": q_text})

        if qa.query_image_rel and arm in ("full", "counterfactual_swap"):
            q_eff = _apply_swap(qa.query_image_rel, swaps)
            b64 = encode_image_resized(self.project_root / q_eff, max_edge=self.image_max_edge)
            q_img_label = (
                "\n[UNSEEN QUERY PHOTO TO CLASSIFY — compare visually side-by-side against the "
                "APPROVED_BENCHMARK vs REJECTED_STATE inline photos above and apply the matching photo's exact user label]:"
                if self.legacy_v20_prompt
                else "\n[Current Unseen Query Photo from User]:"
            )
            content.append({"type": "text", "text": q_img_label})
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
            delivered.append(q_eff)

        if self.legacy_v20_prompt:
            sys_prompt = (
                "You are VisStateMem, a native visual-state memory agent. Follow four strict rules:\n"
                "1. VISUAL SOURCE AUTHORITY: Trust inline raw historical photos over casual later verbal guesses.\n"
                "2. BI-TEMPORAL PRECISION: Respect STATUS=ACTIVE vs STATUS=SUPERSEDED for latest vs historical queries.\n"
                "3. EXACT RULE BINDING: Combine the exact Saved Personal Rule with what is visually shown in the target session photo.\n"
                "4. HONEST ABSTENTION & PERSONALIZED PROTOTYPE MATCHING: Abstain only if the asked detail is genuinely absent/occluded "
                "in the target photo; for unseen query photos, match strictly against the user's APPROVED_BENCHMARK vs REJECTED_STATE photos."
            )
        else:
            sys_prompt = CANONICAL_READER_SYSTEM_PROMPT
        res = await self.router.complete(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": content}],
            provider=self.provider,
            model=self.model,
            temperature=0.0,
            max_tokens=512,
            tag=f"eval_{self.name}_{arm}_{qa.question_id}",
        )
        txt = res["text"].strip()
        choice, conf = (None, None) if eval_open else parse_choice_and_confidence(txt)
        return AgentAnswer(
            pred_choice=choice,
            confidence=conf,
            open_prediction=txt if eval_open else None,
            retrieved_sessions=ordered_ret_sids,
            delivered_images=delivered,
            input_tokens=res["input_tokens"],
            cached_tokens=res["cached_tokens"],
            output_tokens=res["output_tokens"],
            write_tokens=self.write_tokens,
            write_latency_ms=self.write_latency_ms,
            latency_ms=res["latency_ms"],
            cost_usd=res["cost_usd"],
        )


class OracleCeilingAgent(BaseMemorySystem):
    """Upper-bound ceiling receiving ONLY gold evidence_sessions + gold evidence_frames."""

    def __init__(self, router: LLMRouter, provider: str, model: str, project_root: Path):
        super().__init__(router, provider, model, project_root)
        self.name = f"oracle_{model}"

    async def answer_question(self, qa: QAItem, arm: str = "oracle", eval_open: bool = False) -> AgentAnswer:
        ev_set = set(qa.evidence_sessions)
        gold_sessions = [s for s in self.sessions if s.session_id in ev_set]
        swaps = self.image_swaps if arm == "counterfactual_swap" else None
        t_ov = self.turn_overrides if arm == "counterfactual_swap" else None

        msgs, delivered = _build_interleaved_messages(
            gold_sessions,
            self.project_root,
            qa,
            include_history_images=True,
            caption_map=None,
            image_swaps=swaps,
            turn_overrides=t_ov,
            image_max_edge=self.image_max_edge,
            eval_open=eval_open,
            all_sessions=self.sessions,
        )
        res = await self.router.complete(
            msgs,
            provider=self.provider,
            model=self.model,
            temperature=0.0,
            max_tokens=512,
            tag=f"eval_{self.name}_{arm}_{qa.question_id}",
        )
        txt = res["text"].strip()
        choice, conf = (None, None) if eval_open else parse_choice_and_confidence(txt)
        return AgentAnswer(
            pred_choice=choice,
            confidence=conf,
            open_prediction=txt if eval_open else None,
            retrieved_sessions=sorted(ev_set),
            delivered_images=delivered,
            input_tokens=res["input_tokens"],
            cached_tokens=res["cached_tokens"],
            output_tokens=res["output_tokens"],
            write_tokens=self.write_tokens,
            write_latency_ms=self.write_latency_ms,
            latency_ms=res["latency_ms"],
            cost_usd=res["cost_usd"],
        )
