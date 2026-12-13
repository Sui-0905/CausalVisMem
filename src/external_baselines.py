"""External & Open-Ecosystem Baselines for CausalVisMem (v2.0 — SIGIR 2027 Resources Track).

Kept in a dedicated module outside the preregistration-locked `src/memory_agents.py` so the
frozen `VisStateMem v3` SHA256 hash in `results/preregistration.json` stays 100% intact!

Provides:
  1. `DenseMultimodalRetriever`:
       - Supports local HuggingFace dense encoders (`BAAI/bge-m3`, `all-MiniLM-L6-v2`) +
         Vision encoders (`google/siglip2-base-patch16-384`, `openai/clip-vit-base-patch32`),
         AND API dense embeddings (`openai:text-embedding-3-small`, cached locally, ~$0.002/full-test).
       - Supports BOTH standard retrieval AND a **No-Session-Hint Stress Test** (`mask_session_hints=True`)
         where BOTH the dense retriever AND VisStateMem's session router are 100% blind to explicit
         `"Session k"` cues while keeping the reader LLM's question text intact & unambiguous!
  2. `DenseRawPixelAgent` & `DenseVisStateMemAgent`:
       - Drop-in dense-retrieval counterparts to `RawPixelDeliveryAgent` and `VisStateMemAgent`.
  3. `RealMem0LibraryAgent`:
       - Wraps the official unmodified `mem0ai` Python library (`from mem0 import Memory`) with
         in-memory Qdrant vector store and OpenAI-compatible LLM backend (local vLLM or OpenAI).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import uuid

import numpy as np
from PIL import Image

from .llm_router import LLMRouter, encode_image_resized
from .leak_gates import LETTERS, parse_choice_and_confidence
from .memory_agents import (
    AgentAnswer,
    BaseMemorySystem,
    CANONICAL_READER_SYSTEM_PROMPT,
    HybridSessionRetriever,
    RawPixelDeliveryAgent,
    VisStateMemAgent,
    _apply_swap,
    _build_interleaved_messages,
    _format_sessions_consistent,
    _resolve_session_turns,
)
from .schemas import QAItem, RenderedSession, TurnOverride

_MONTH_NAMES = (
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
)
_NUM_WORDS = (
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
    r"sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)"
)
_DET_PAT = r"(?:your|my|its|the|that|this)"

POSS_SESSION_HINT_PAT = re.compile(
    rf"\b({_DET_PAT})\s+((?:(?:earlier|original|historical|latest|previous|prior|approved|retired|first)\s+)*)session\s+\d+\b",
    re.IGNORECASE,
)
PREP_SESSION_HINT_PAT = re.compile(
    r"\b(in|from|during|at|of)\s+session\s+\d+\b",
    re.IGNORECASE,
)
SESSION_HINT_PAT = re.compile(r"\bsession\s+\d+\b", re.IGNORECASE)

POSS_ISO_DATE_PAT = re.compile(rf"\b({_DET_PAT})\s+20\d{{2}}-\d{{2}}-\d{{2}}\b", re.IGNORECASE)
ISO_DATE_PAT = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")

POSS_MONTH_DATE_PAT = re.compile(
    rf"\b({_DET_PAT})\s+{_MONTH_NAMES}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,\s*20\d{{2}})?\b",
    re.IGNORECASE,
)
MONTH_DATE_PAT = re.compile(
    rf"\b{_MONTH_NAMES}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,\s*20\d{{2}})?\b",
    re.IGNORECASE,
)

POSS_DAY_NUM_PAT = re.compile(rf"\b({_DET_PAT})\s+day\s+\d+\b", re.IGNORECASE)
DAY_NUM_PAT = re.compile(r"\bday\s+\d+\b", re.IGNORECASE)
POSS_DAY_WORDS_PAT = re.compile(
    rf"\b({_DET_PAT})\s+day\s+{_NUM_WORDS}(?:[\s-]+(?:and\s+)?{_NUM_WORDS})*\b",
    re.IGNORECASE,
)
DAY_WORDS_PAT = re.compile(
    rf"\bday\s+{_NUM_WORDS}(?:[\s-]+(?:and\s+)?{_NUM_WORDS})*\b",
    re.IGNORECASE,
)


def mask_explicit_session_hints(query: str) -> str:
    """Strip explicit 'Session k', ISO dates, month-name dates, and numeric/written 'Day N' temporal address hints grammatically."""
    def _repl_poss_sess(m: re.Match[str]) -> str:
        det, mods = m.group(1), m.group(2)
        if re.search(r"\b(?:earlier|previous|prior|original|historical|latest|retired)\b", mods, re.IGNORECASE):
            return f"{det} {mods}session"
        return f"{det} {mods}earlier session"

    cleaned = POSS_SESSION_HINT_PAT.sub(_repl_poss_sess, query)
    cleaned = PREP_SESSION_HINT_PAT.sub(r"\1 an earlier session", cleaned)
    cleaned = SESSION_HINT_PAT.sub("an earlier session", cleaned)
    cleaned = POSS_ISO_DATE_PAT.sub(r"\1 earlier", cleaned)
    cleaned = ISO_DATE_PAT.sub("that date", cleaned)
    cleaned = POSS_MONTH_DATE_PAT.sub(r"\1 earlier", cleaned)
    cleaned = MONTH_DATE_PAT.sub("that date", cleaned)
    cleaned = POSS_DAY_NUM_PAT.sub(r"\1 earlier", cleaned)
    cleaned = DAY_NUM_PAT.sub("that day", cleaned)
    cleaned = POSS_DAY_WORDS_PAT.sub(r"\1 earlier", cleaned)
    cleaned = DAY_WORDS_PAT.sub("that day", cleaned)
    cleaned = re.sub(r"\bearlier\s+earlier\b", "earlier", cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def _extract_feature_tensor(out: Any) -> Any:
    """Safely extract 2D feature tensor across transformers v4 and v5 output types."""
    if hasattr(out, "norm") and callable(out.norm):
        return out
    for attr in ("image_embeds", "text_embeds", "pooler_output"):
        val = getattr(out, attr, None)
        if val is not None:
            return val
    if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
        return out.last_hidden_state.mean(dim=1)
    raise TypeError(f"Unsupported vision/text encoder output type: {type(out)}")


class DenseMultimodalRetriever:
    """Dense text (BGE-M3 / OpenAI text-embedding-3-small) + Vision (SigLIP2 / CLIP) hybrid session retriever."""

    def __init__(
        self,
        text_model_name: str = "BAAI/bge-m3",
        vision_model_name: Optional[str] = "google/siglip2-base-patch16-384",
        device: Optional[str] = None,
        vision_weight: float = 0.45,
        mask_session_hints: bool = False,
        embed_cache_path: Optional[Path] = None,
        openai_api_key: Optional[str] = None,
        openai_base_url: str = "https://api.openai.com/v1",
        allow_text_only_fallback: bool = False,
        shared_from: Optional["DenseMultimodalRetriever"] = None,
        router: Optional[LLMRouter] = None,
    ):
        self.text_model_name = text_model_name
        self.vision_model_name = vision_model_name or ""
        self.device = device
        self.vision_weight = vision_weight
        self.mask_session_hints = mask_session_hints
        self.embed_cache_path = embed_cache_path
        self.openai_api_key = openai_api_key
        self.openai_base_url = openai_base_url
        self.allow_text_only_fallback = allow_text_only_fallback
        self._shared_from = shared_from
        self.router = router
        self._text_encoder: Any = None
        self._openai_client: Any = None
        self._vision_model: Any = None
        self._vision_processor: Any = None
        if shared_from is not None:
            self._embed_cache = shared_from._embed_cache
        else:
            self._embed_cache: Dict[str, List[float]] = {}
            if embed_cache_path and embed_cache_path.exists():
                try:
                    self._embed_cache = json.loads(embed_cache_path.read_text(encoding="utf-8"))
                except Exception:
                    self._embed_cache = {}
        self.session_ids: List[int] = []
        self.text_embs: Optional[np.ndarray] = None
        self.vision_embs_by_sid: Dict[int, np.ndarray] = {}

    def _save_embed_cache(self) -> None:
        if self.embed_cache_path:
            self.embed_cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.embed_cache_path.write_text(json.dumps(self._embed_cache), encoding="utf-8")

    def _load_encoders(self) -> None:
        if self._shared_from is not None:
            self._shared_from._load_encoders()
            self._text_encoder = self._shared_from._text_encoder
            self._openai_client = self._shared_from._openai_client
            self._vision_model = self._shared_from._vision_model
            self._vision_processor = self._shared_from._vision_processor
            self.device = self._shared_from.device
            return
        if self.text_model_name.startswith("openai:"):
            if self._openai_client is None:
                from openai import OpenAI

                key = self.openai_api_key or os.getenv("OPENAI_OFFICIAL_API_KEY") or os.getenv("OPENAI_API_KEY")
                if not key:
                    raise EnvironmentError("OpenAI API key required for openai:* dense embeddings.")
                self._openai_client = OpenAI(api_key=key, base_url=self.openai_base_url, timeout=60.0)
        elif self._text_encoder is None:
            import torch
            from sentence_transformers import SentenceTransformer

            dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.device = dev
            self._text_encoder = SentenceTransformer(self.text_model_name, device=dev)

        if self.vision_model_name and self._vision_model is None:
            try:
                import torch
                from transformers import AutoModel, AutoProcessor

                dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
                self.device = dev
                self._vision_processor = AutoProcessor.from_pretrained(self.vision_model_name)
                self._vision_model = AutoModel.from_pretrained(self.vision_model_name).to(dev)
                self._vision_model.eval()
            except Exception as e:
                if not self.allow_text_only_fallback:
                    raise RuntimeError(
                        f"[DenseMultimodalRetriever] Requested vision encoder '{self.vision_model_name}' failed to load ({e}). "
                        "Refusing to silently degrade to text-only retrieval (pass allow_text_only_fallback=True to override)."
                    ) from e
                print(f"[DenseMultimodalRetriever] Vision encoder ({self.vision_model_name}) unavailable ({e}); using text dense only.")
                self._vision_model = None
                self.vision_model_name = ""

    def _encode_texts(self, texts: List[str]) -> np.ndarray:
        self._load_encoders()
        if self.text_model_name.startswith("openai:"):
            model_id = self.text_model_name.split(":", 1)[1]
            keys = [hashlib.sha256(f"{model_id}::{t}".encode("utf-8")).hexdigest()[:24] for t in texts]
            missing_idx = [i for i, k in enumerate(keys) if k not in self._embed_cache]
            if missing_idx:
                batch_texts = [texts[i][:24000] for i in missing_idx]
                est_tokens = max(1, sum(len(bt) for bt in batch_texts) // 4)
                if self.router is not None and hasattr(self.router, "external_budget_reservation"):
                    est_cost = self.router.estimate_cost("openai_official", model_id, est_tokens, 0, 0)
                    with self.router.external_budget_reservation(est_cost):
                        t0 = time.perf_counter()
                        resp = self._openai_client.embeddings.create(model=model_id, input=batch_texts)
                        lat_ms = (time.perf_counter() - t0) * 1000.0
                        if hasattr(self.router, "record_external_usage"):
                            usage = getattr(resp, "usage", None)
                            tok = int(getattr(usage, "prompt_tokens", 0) or getattr(usage, "total_tokens", 0) or est_tokens)
                            self.router.record_external_usage(
                                provider="openai_official",
                                model=model_id,
                                input_tokens=tok,
                                output_tokens=0,
                                tag="dense_embed_openai",
                                latency_ms=lat_ms,
                            )
                else:
                    resp = self._openai_client.embeddings.create(model=model_id, input=batch_texts)
                for idx_pos, item in zip(missing_idx, resp.data):
                    vec = np.asarray(item.embedding, dtype=np.float32)
                    vec = vec / max(1e-8, float(np.linalg.norm(vec)))
                    self._embed_cache[keys[idx_pos]] = vec.tolist()
                self._save_embed_cache()
            arr = np.asarray([self._embed_cache[k] for k in keys], dtype=np.float32)
            return arr

        embs = self._text_encoder.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(embs, dtype=np.float32)

    def _encode_image(self, img_path: Path) -> Optional[np.ndarray]:
        self._load_encoders()
        if self._vision_model is None or not img_path.exists():
            return None
        import torch

        img = Image.open(img_path).convert("RGB")
        inputs = self._vision_processor(images=img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            if hasattr(self._vision_model, "get_image_features"):
                feat = _extract_feature_tensor(self._vision_model.get_image_features(**inputs))
            else:
                feat = _extract_feature_tensor(self._vision_model(**inputs))
            feat = feat / feat.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return feat.squeeze(0).detach().cpu().numpy().astype(np.float32)

    def _encode_vision_text(self, text: str) -> Optional[np.ndarray]:
        self._load_encoders()
        if self._vision_model is None:
            return None
        import torch

        inputs = self._vision_processor(text=[text], padding="max_length", truncation=True, return_tensors="pt").to(self.device)
        with torch.no_grad():
            if hasattr(self._vision_model, "get_text_features"):
                feat = _extract_feature_tensor(self._vision_model.get_text_features(**inputs))
                feat = feat / feat.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                return feat.squeeze(0).detach().cpu().numpy().astype(np.float32)
        return None

    def build(
        self,
        sessions: Sequence[RenderedSession],
        caption_map: Dict[str, str],
        project_root: Path,
        turn_overrides: Optional[Dict[Tuple[int, str], str]] = None,
        image_swaps: Optional[Dict[str, str]] = None,
    ) -> None:
        self.session_ids = [s.session_id for s in sessions]
        docs = [
            _format_sessions_consistent(
                [s], caption_map=caption_map, image_swaps=image_swaps, turn_overrides=turn_overrides, all_sessions=sessions
            )
            for s in sessions
        ]
        self.text_embs = self._encode_texts(docs)
        self.vision_embs_by_sid = {}
        if self._vision_model is not None:
            for s in sessions:
                feats = []
                for t in s.turns:
                    if t.share_image and t.image_rel:
                        eff = _apply_swap(t.image_rel, image_swaps)
                        v = self._encode_image(project_root / eff)
                        if v is not None:
                            feats.append(v)
                if feats:
                    avg = np.mean(feats, axis=0)
                    avg = avg / max(1e-8, float(np.linalg.norm(avg)))
                    self.vision_embs_by_sid[s.session_id] = avg.astype(np.float32)

    def retrieve_scored(
        self,
        query: str,
        query_image_path: Optional[Path] = None,
    ) -> List[Tuple[float, int]]:
        """Return all sessions ranked by hybrid (text + vision) similarity descending."""
        if not self.session_ids or self.text_embs is None:
            return []
        eff_query = mask_explicit_session_hints(query) if self.mask_session_hints else query
        explicit_sids = (
            set()
            if self.mask_session_hints
            else {int(m) for m in re.findall(r"session\s+(\d+)", eff_query.lower())}
        )

        q_emb = self._encode_texts([eff_query])[0]
        t_scores = self.text_embs @ q_emb

        v_query_emb: Optional[np.ndarray] = None
        if self.vision_embs_by_sid:
            if query_image_path is not None and query_image_path.exists():
                v_query_emb = self._encode_image(query_image_path)
            else:
                v_query_emb = self._encode_vision_text(eff_query)

        scored: List[Tuple[float, int]] = []
        for idx, sid in enumerate(self.session_ids):
            sc = float(t_scores[idx])
            if v_query_emb is not None and sid in self.vision_embs_by_sid:
                v_sim = float(np.dot(v_query_emb, self.vision_embs_by_sid[sid]))
                sc = (1.0 - self.vision_weight) * sc + self.vision_weight * v_sim
            if sid in explicit_sids:
                sc += 5.0
            scored.append((sc, sid))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return scored

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        query_image_path: Optional[Path] = None,
    ) -> List[int]:
        scored = self.retrieve_scored(query, query_image_path=query_image_path)
        return sorted(sid for _, sid in scored[:top_k])


class DenseRawPixelAgent(RawPixelDeliveryAgent):
    """RawPixelDeliveryAgent powered by DenseMultimodalRetriever (BGE-M3/OpenAI + SigLIP2)."""

    def __init__(
        self,
        router: LLMRouter,
        provider: str,
        model: str,
        project_root: Path,
        dense_retriever: DenseMultimodalRetriever,
        top_k: int = 4,
    ):
        super().__init__(router, provider, model, project_root, top_k=top_k)
        tag = "nohint_" if dense_retriever.mask_session_hints else ""
        self.name = f"dense_rawpixel_{tag}{model}"
        self.dense_retriever = dense_retriever

    async def finalize_ingestion(self) -> None:
        self.dense_retriever.build(
            self.sessions,
            self.caption_map,
            project_root=self.project_root,
            turn_overrides=self.turn_overrides,
            image_swaps=self.image_swaps,
        )

    async def answer_question(self, qa: QAItem, arm: str = "full", eval_open: bool = False) -> AgentAnswer:
        swaps = self.image_swaps if arm == "counterfactual_swap" else None
        t_ov = self.turn_overrides if arm == "counterfactual_swap" else None
        q_img = (self.project_root / _apply_swap(qa.query_image_rel, swaps)) if qa.query_image_rel else None
        # Concurrency-safe direct call (no instance method monkey-patching under asyncio.gather!)
        ret_sids = self.dense_retriever.retrieve(qa.question, top_k=self.top_k, query_image_path=q_img)
        ret_set = set(ret_sids)
        sub_sessions = [s for s in self.sessions if s.session_id in ret_set]
        msgs, delivered = _build_interleaved_messages(
            sub_sessions,
            self.project_root,
            qa,
            include_history_images=(arm in ("full", "counterfactual_swap")),
            caption_map=self.caption_map if arm == "caption_only" else None,
            image_swaps=swaps,
            turn_overrides=t_ov,
            max_history_images=8,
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


class DenseVisStateMemAgent(VisStateMemAgent):
    """VisStateMem v3 powered by DenseMultimodalRetriever (BGE-M3/OpenAI + SigLIP2).

    When `dense_retriever.mask_session_hints=True`, BOTH the dense retriever AND VisStateMem's
    internal session router (`explicit_sids` & EVI anchor selector) are 100% blind to `"Session k"`
    mentions, while the reader LLM still receives the unambiguous original question!
    """

    def __init__(
        self,
        router: LLMRouter,
        provider: str,
        model: str,
        project_root: Path,
        dense_retriever: DenseMultimodalRetriever,
        top_k: int = 4,
    ):
        super().__init__(router, provider, model, project_root, top_k=top_k)
        tag = "nohint_" if dense_retriever.mask_session_hints else ""
        self.name = f"dense_visstatemem_{tag}{model}"
        self.dense_retriever = dense_retriever

    async def finalize_ingestion(self) -> None:
        self.dense_retriever.build(
            self.sessions,
            self.caption_map,
            project_root=self.project_root,
            turn_overrides=self.turn_overrides,
            image_swaps=self.image_swaps,
        )

    async def answer_question(self, qa: QAItem, arm: str = "full", eval_open: bool = False) -> AgentAnswer:
        swaps = self.image_swaps if arm == "counterfactual_swap" else None
        t_ov = self.turn_overrides if arm == "counterfactual_swap" else None
        q_img = (self.project_root / _apply_swap(qa.query_image_rel, swaps)) if qa.query_image_rel else None

        # Unified dense routing (BOTH standard and No-Session-Hint ALWAYS call `dense_retriever.retrieve_scored`,
        # guaranteeing zero bypass on EVI-CF so SigLIP2/multimodal indexing genuinely ranks reference sessions!)
        route_q = mask_explicit_session_hints(qa.question) if self.dense_retriever.mask_session_hints else qa.question
        explicit_sids = (
            set()
            if self.dense_retriever.mask_session_hints
            else {int(m) for m in re.findall(r"session\s+(\d+)", route_q.lower())}
        )
        scored_sessions = self.dense_retriever.retrieve_scored(route_q, query_image_path=q_img)
        score_by_sid: Dict[int, float] = {sid: sc for sc, sid in scored_sessions}
        dense_sids = [sid for _, sid in scored_sessions[: self.top_k]]

        unit_by_sid_rel: Dict[Tuple[int, str], Dict[str, Any]] = {
            (u["session_id"], u["frame_rel"]): u for u in self.visual_units
        }
        is_update_q = bool(self.UPDATE_QUERY_PAT.search(route_q))
        is_rule_q = bool(self.RULE_QUERY_PAT.search(route_q))

        if self.enable_contrastive_evi_delivery and qa.query_image_rel:
            # Rank contrastive APPROVED/REJECTED anchors strictly by dense/multimodal retriever score (never bypassing SigLIP2!)
            fb_units = [u for u in self.visual_units if u["feedback_tag"] != "neutral"]
            ideals = sorted(
                [u for u in fb_units if u["feedback_tag"] == "APPROVED_BENCHMARK"],
                key=lambda u: score_by_sid.get(int(u["session_id"]), -1e9),
                reverse=True,
            )
            fails = sorted(
                [u for u in fb_units if u["feedback_tag"] == "REJECTED_STATE"],
                key=lambda u: score_by_sid.get(int(u["session_id"]), -1e9),
                reverse=True,
            )
            chosen_sids: List[int] = []
            # Pick top-ranked dense sessions first (up to 2) + ensure contrasting APPROVED & REJECTED partner!
            for sid in dense_sids[:2]:
                if sid not in chosen_sids:
                    chosen_sids.append(sid)
            if ideals and not any(u["session_id"] in chosen_sids for u in ideals):
                chosen_sids.append(int(ideals[0]["session_id"]))
            if fails and not any(u["session_id"] in chosen_sids for u in fails):
                chosen_sids.append(int(fails[0]["session_id"]))
            ret_set = set(chosen_sids[: max(self.top_k, len(explicit_sids))]) if chosen_sids else set(dense_sids)
        else:
            priority_sids: List[int] = sorted(explicit_sids)
            # In No-Session-Hint mode (no explicit_sids), always preserve top-2 dense/multimodal sessions FIRST
            # so keyword-triggered rule/update expansions never evict the highest-ranked retrieval hits!
            if not explicit_sids:
                for ds in dense_sids[:2]:
                    if ds not in priority_sids:
                        priority_sids.append(ds)
            if self.enable_bitemporal_conflict_tracking:
                if is_update_q:
                    seeds = set(explicit_sids) if explicit_sids else set(dense_sids[:2])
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
                if is_rule_q:
                    # Rank rule sessions by dense score so we only pull the most relevant rule session(s)
                    ranked_rules = sorted(
                        self.saved_rules,
                        key=lambda r: score_by_sid.get(int(r["session_id"]), -1e9),
                        reverse=True,
                    )
                    max_rules = len(ranked_rules) if explicit_sids else 1
                    for r in ranked_rules[:max_rules]:
                        rs = int(r["session_id"])
                        if ((not explicit_sids) or (rs in explicit_sids)) and rs not in priority_sids:
                            priority_sids.append(rs)
            for ds in dense_sids:
                if len(priority_sids) >= max(self.top_k, len(explicit_sids)):
                    break
                if ds not in priority_sids:
                    priority_sids.append(ds)
            ret_set = set(priority_sids[: max(self.top_k, len(explicit_sids))])

        ordered_ret_sids = sorted(ret_set)
        sess_by_id = {s.session_id: s for s in self.sessions}

        header_lines: List[str] = []
        if self.enable_bitemporal_conflict_tracking and not qa.query_image_rel:
            if is_rule_q and self.saved_rules:
                header_lines.append("=== Saved Personal Rules ===")
                for r in self.saved_rules[:4]:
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
            content.append({"type": "text", "text": "\n[Current Unseen Query Photo from User]:"})
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
            delivered.append(q_eff)

        res = await self.router.complete(
            [{"role": "system", "content": CANONICAL_READER_SYSTEM_PROMPT}, {"role": "user", "content": content}],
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


class LLMConsolidatedMem0Agent(BaseMemorySystem):
    """100% Fair LLM-Consolidated Mem0-Style Baseline (with genuine write-time LLM extraction).

    Unlike the shortcut static-summary baseline, this agent:
      1. Ingests `_resolve_session_turns(session, self.turn_overrides)` (100% fair on `feedback_flip`!).
      2. Calls the backbone LLM at write time to extract concise structured episodic memory bullets
         (honestly measuring real `write_tokens` and `write_latency_ms`!).
      3. Caches write-time consolidation in `LLMRouter`'s SHA-256 SQLite cache so unchanged sessions
         across counterfactual arms incur $0 extra cost while overridden sessions re-consolidate cleanly.
      4. Supports both `deliver_pixels=False` (`fair_mem0_text`) and `deliver_pixels=True` (`fair_mem0_pixels`).
    """

    def __init__(
        self,
        router: LLMRouter,
        provider: str,
        model: str,
        project_root: Path,
        top_k: int = 5,
        deliver_pixels: bool = False,
        consolidator_provider: Optional[str] = None,
        consolidator_model: Optional[str] = None,
    ):
        super().__init__(router, provider, model, project_root)
        self.name = f"fair_mem0_{'pixels' if deliver_pixels else 'text'}_{model}"
        self.top_k = top_k
        self.deliver_pixels = deliver_pixels
        self.consolidator_provider = consolidator_provider or provider
        self.consolidator_model = consolidator_model or model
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
        resolved_txt = _format_sessions_consistent(
            [session],
            caption_map=self.caption_map,
            image_swaps=self.image_swaps,
            turn_overrides=self.turn_overrides,
            all_sessions=self.sessions,
        )
        imgs = [t.image_rel for t in session.turns if t.share_image and t.image_rel]
        caps = [self.caption_map.get(_apply_swap(r, self.image_swaps), "photo") for r in imgs]

        res = await self.router.complete(
            [
                {
                    "role": "system",
                    "content": (
                        "You are an episodic memory consolidation engine (Mem0-style). "
                        "Extract concise factual memory bullets from this session dialogue, preserving "
                        "all user rules, state updates, and explicit photo approval/rejection feedback "
                        "(e.g., approved benchmark vs rejected/do-not-use). Output 2-4 crisp bullet points."
                    ),
                },
                {"role": "user", "content": resolved_txt},
            ],
            provider=self.consolidator_provider,
            model=self.consolidator_model,
            temperature=0.0,
            max_tokens=200,
            tag=f"mem0_write_s{session.session_id}",
        )
        self.write_tokens += int(res["input_tokens"]) + int(res["output_tokens"])
        self.write_latency_ms += float(res["latency_ms"])
        self.memory_entries.append(
            {
                "session_id": session.session_id,
                "date": session.date,
                "phase": session.phase,
                "facts": res["text"].strip(),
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
        ledger_lines = ["=== LLM-Consolidated Episodic Memory Ledger ==="]
        for ent in self.memory_entries:
            marker = " [RETRIEVED DETAIL]" if ent["session_id"] in ret_set else ""
            cap_str = f" | Photos: {'; '.join(ent['image_captions'])}" if ent["image_captions"] else ""
            ledger_lines.append(f"S{ent['session_id']} ({ent['date']}){marker}:\n{ent['facts']}{cap_str}")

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


class RealMem0LibraryAgent(BaseMemorySystem):
    """Official unmodified `mem0ai` library baseline (`from mem0 import Memory`)."""

    def __init__(
        self,
        router: LLMRouter,
        provider: str,
        model: str,
        project_root: Path,
        mem0_config: Dict[str, Any],
        top_k: int = 8,
    ):
        super().__init__(router, provider, model, project_root)
        self.name = f"mem0ai_official_{model}"
        self.mem0_config = mem0_config
        self.top_k = top_k
        self._mem: Any = None
        self._user_id: str = "causalvismem_user"

    def reset(
        self,
        caption_map: Dict[str, str],
        image_swaps: Optional[Dict[str, str]] = None,
        turn_overrides: Optional[Sequence[TurnOverride]] = None,
    ) -> None:
        super().reset(caption_map, image_swaps, turn_overrides)
        from mem0 import Memory  # type: ignore[import-not-found]

        self._mem = Memory.from_config(self.mem0_config)
        self._user_id = f"cvm_{uuid.uuid4().hex[:12]}"

    def _uses_paid_llm(self) -> bool:
        llm_cfg = self.mem0_config.get("llm") or {}
        prov = str(llm_cfg.get("provider", "openai")).lower()
        if prov in ("huggingface", "ollama", "local", "vllm"):
            return False
        llm_url = str((llm_cfg.get("config") or {}).get("openai_base_url", ""))
        if any(h in llm_url.lower() for h in ("localhost", "127.0.0.1", "0.0.0.0")):
            return False
        return True

    def _uses_paid_embedder(self) -> Tuple[bool, str]:
        emb_cfg = self.mem0_config.get("embedder") or {}
        prov = str(emb_cfg.get("provider", "openai")).lower()
        model = str((emb_cfg.get("config") or {}).get("model", "text-embedding-3-small"))
        if prov in ("huggingface", "ollama", "local", "sentence_transformers"):
            return False, model
        emb_url = str((emb_cfg.get("config") or {}).get("openai_base_url", ""))
        if any(h in emb_url.lower() for h in ("localhost", "127.0.0.1", "0.0.0.0")):
            return False, model
        return True, model

    async def ingest_session(self, session: RenderedSession) -> None:
        await super().ingest_session(session)
        t0 = time.perf_counter()
        txt = _format_sessions_consistent(
            [session],
            caption_map=self.caption_map,
            image_swaps=self.image_swaps,
            turn_overrides=self.turn_overrides,
            all_sessions=self.sessions,
        )
        approx_in = max(1, int(len(txt.split()) * 1.35))
        paid_llm = self._uses_paid_llm()
        paid_emb, emb_model = self._uses_paid_embedder()
        has_budget_guard = self.router is not None and hasattr(self.router, "external_budget_reservation")
        if has_budget_guard and (paid_llm or paid_emb):
            est_llm = self.router.estimate_cost(self.provider, self.model, approx_in, 256, 0) if paid_llm else 0.0
            est_emb = self.router.estimate_cost("openai_official", emb_model, approx_in, 0, 0) if paid_emb else 0.0
            with self.router.external_budget_reservation(est_llm + est_emb):
                self._mem.add(
                    [{"role": "user", "content": txt}],
                    user_id=self._user_id,
                    metadata={"session_id": session.session_id, "date": session.date},
                )
                lat_ms = (time.perf_counter() - t0) * 1000.0
                if hasattr(self.router, "record_external_usage"):
                    if paid_llm:
                        self.router.record_external_usage(
                            provider=self.provider,
                            model=self.model,
                            input_tokens=approx_in,
                            output_tokens=128,
                            tag=f"mem0ai_official_write_s{session.session_id}",
                            latency_ms=lat_ms,
                        )
                    if paid_emb:
                        self.router.record_external_usage(
                            provider="openai_official",
                            model=emb_model,
                            input_tokens=approx_in,
                            output_tokens=0,
                            tag=f"mem0ai_official_embed_add_s{session.session_id}",
                            latency_ms=lat_ms,
                        )
        else:
            self._mem.add(
                [{"role": "user", "content": txt}],
                user_id=self._user_id,
                metadata={"session_id": session.session_id, "date": session.date},
            )
            lat_ms = (time.perf_counter() - t0) * 1000.0
        # Approximate write-time input tokens for mem0ai (which does not expose raw provider usage)
        self.write_tokens += approx_in
        self.write_latency_ms += lat_ms

    async def answer_question(self, qa: QAItem, arm: str = "full", eval_open: bool = False) -> AgentAnswer:
        paid_emb, emb_model = self._uses_paid_embedder()
        has_budget_guard = self.router is not None and hasattr(self.router, "external_budget_reservation")
        if has_budget_guard and paid_emb:
            q_tok = max(1, int(len(qa.question.split()) * 1.35))
            est_emb = self.router.estimate_cost("openai_official", emb_model, q_tok, 0, 0)
            with self.router.external_budget_reservation(est_emb):
                t0 = time.perf_counter()
                res_mem = self._mem.search(qa.question, user_id=self._user_id, limit=self.top_k)
                lat_ms = (time.perf_counter() - t0) * 1000.0
                if hasattr(self.router, "record_external_usage"):
                    self.router.record_external_usage(
                        provider="openai_official",
                        model=emb_model,
                        input_tokens=q_tok,
                        output_tokens=0,
                        tag=f"mem0ai_official_embed_search_{qa.question_id}",
                        latency_ms=lat_ms,
                    )
        else:
            res_mem = self._mem.search(qa.question, user_id=self._user_id, limit=self.top_k)
        items = res_mem.get("results", res_mem) if isinstance(res_mem, dict) else res_mem
        mem_lines = ["=== Retrieved Mem0 Official Memories ==="]
        ret_sids: List[int] = []
        for it in (items or []):
            mtxt = it.get("memory", str(it)) if isinstance(it, dict) else str(it)
            meta = it.get("metadata", {}) if isinstance(it, dict) else {}
            if "session_id" in meta:
                ret_sids.append(int(meta["session_id"]))
            mem_lines.append(f"- {mtxt}")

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
        content: List[Dict[str, Any]] = [{"type": "text", "text": "\n".join(mem_lines) + "\n" + q_text}]
        delivered: List[str] = []
        swaps = self.image_swaps if arm == "counterfactual_swap" else None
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
            retrieved_sessions=sorted(set(ret_sids)),
            delivered_images=delivered,
            input_tokens=res["input_tokens"],
            cached_tokens=res["cached_tokens"],
            output_tokens=res["output_tokens"],
            write_tokens=self.write_tokens,
            write_latency_ms=self.write_latency_ms,
            latency_ms=res["latency_ms"],
            cost_usd=res["cost_usd"],
        )
