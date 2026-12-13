"""Async multi-provider OpenAI-compatible LLM/VLM router with:
- Role-based cross-family routing (Google AI Studio / Bailian / Zhipu / DeepSeek / SiliconFlow / OpenRouter / gptsapi / vLLM)
- Multi-API-key round-robin pool + automatic 429 rate-limit failover + per-key RPM pacing (ideal for 3x Google AI Studio accounts!)
- Per-provider asyncio concurrency semaphores + exponential backoff retry
- Deterministic SQLite response cache (never pay twice on re-runs!)
- Hard USD budget circuit-breaker + JSONL cost ledger
- Smart image downscaling (max edge 768px) to cut vision tokens ~60%
- Prefix-caching friendly message structure
"""
from __future__ import annotations

import asyncio
import base64
from collections import deque
from contextlib import contextmanager
import hashlib
import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import yaml
from openai import AsyncOpenAI


class BudgetExceededError(RuntimeError):
    """Raised immediately when cumulative session spend exceeds max_budget_usd."""


def encode_image_resized(image_path: Path, max_edge: int = 768, jpeg_quality: int = 85) -> str:
    """Resize image preserving aspect ratio (if larger than max_edge) and base64-encode as JPEG."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    h, w = img.shape[:2]
    if max(h, w) > max_edge:
        scale = max_edge / float(max(h, w))
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    if not ok:
        raise RuntimeError(f"Failed to encode JPEG: {image_path}")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def extract_json_strict(text: str) -> Any:
    """Robust JSON extractor: prioritizes object `{` over array `[` to avoid legacy extract_json bug."""
    s = (text or "").strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()

    decoder = json.JSONDecoder()
    try:
        obj, _ = decoder.raw_decode(s)
        return obj
    except json.JSONDecodeError:
        pass

    for marker in ("{", "["):
        pos = s.find(marker)
        if pos != -1:
            try:
                obj, _ = decoder.raw_decode(s[pos:])
                return obj
            except json.JSONDecodeError:
                continue
    raise ValueError(f"Invalid JSON in model response:\n{s[:400]}")


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("429", "rate limit", "rate_limit", "resource_exhausted", "quota", "too many requests"))


@dataclass
class KeySlot:
    slot_name: str
    client: AsyncOpenAI
    rpm_limit: Optional[int] = None
    timestamps: Deque[float] = field(default_factory=deque)
    cooldown_until: float = 0.0
    consecutive_429: int = 0

    def is_available(self, now: float) -> bool:
        return now >= self.cooldown_until

    def mark_rate_limited(self, now: float) -> float:
        self.consecutive_429 += 1
        wait = min(90.0, 10.0 * (2 ** (self.consecutive_429 - 1)))
        self.cooldown_until = now + wait
        return wait

    def mark_success(self) -> None:
        self.consecutive_429 = 0


class ProviderKeyPool:
    """Round-robin key pool with per-key RPM pacing and automatic 429 failover."""

    def __init__(self, provider: str, slots: List[KeySlot]):
        self.provider = provider
        self.slots = slots
        self._rr_idx = 0
        self._lock = asyncio.Lock()

    async def acquire(self) -> KeySlot:
        while True:
            wait_sec = 0.0
            async with self._lock:
                now = time.monotonic()
                n = len(self.slots)
                # Try round-robin for a ready slot whose RPM window has room
                chosen: Optional[KeySlot] = None
                min_wait = float("inf")
                for offset in range(n):
                    idx = (self._rr_idx + offset) % n
                    slot = self.slots[idx]
                    if not slot.is_available(now):
                        min_wait = min(min_wait, slot.cooldown_until - now)
                        continue
                    if slot.rpm_limit and slot.rpm_limit > 0:
                        # Prune timestamps older than 60s
                        while slot.timestamps and (now - slot.timestamps[0]) >= 60.0:
                            slot.timestamps.popleft()
                        if len(slot.timestamps) >= slot.rpm_limit:
                            rpm_wait = 60.0 - (now - slot.timestamps[0]) + 0.05
                            min_wait = min(min_wait, rpm_wait)
                            continue
                        slot.timestamps.append(now)
                    chosen = slot
                    self._rr_idx = (idx + 1) % n
                    break
                if chosen is not None:
                    return chosen
                wait_sec = max(0.05, min(min_wait, 15.0))
            await asyncio.sleep(wait_sec)


class ResponseCache:
    """Thread/process-safe SQLite response cache keyed by deterministic SHA-256 request fingerprint."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self._lock = threading.Lock()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cache (
                req_hash TEXT PRIMARY KEY,
                provider TEXT,
                model TEXT,
                response_text TEXT,
                input_tokens INTEGER,
                output_tokens INTEGER,
                cached_tokens INTEGER,
                created_at REAL
            )
            """
        )
        self.conn.commit()

    def get(self, req_hash: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self.conn.execute(
                "SELECT response_text, input_tokens, output_tokens, cached_tokens FROM cache WHERE req_hash=?",
                (req_hash,),
            ).fetchone()
        if not row or not (row[0] or "").strip():
            return None
        return {
            "text": row[0],
            "input_tokens": row[1],
            "output_tokens": row[2],
            "cached_tokens": row[3],
            "from_cache": True,
        }

    def put(
        self,
        req_hash: str,
        provider: str,
        model: str,
        text: str,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int,
    ) -> None:
        if not (text or "").strip():
            return
        with self._lock:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO cache
                (req_hash, provider, model, response_text, input_tokens, output_tokens, cached_tokens, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (req_hash, provider, model, text, input_tokens, output_tokens, cached_tokens, time.time()),
            )
            self.conn.commit()

    def close(self) -> None:
        self.conn.close()


def _load_dotenv_if_present(env_path: Path) -> None:
    """Lightweight .env loader (sets only unset env vars; zero external dependency)."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v


class LLMRouter:
    """Async multi-provider router with multi-key rotation, cost circuit breaker & caching."""

    def __init__(
        self,
        providers_cfg_path: Path,
        cache_db_path: Path,
        ledger_path: Path,
        max_budget_usd: float = 10.0,
        dry_run: bool = False,
        load_dotenv: bool = True,
    ):
        # Auto-load project `.env` (gitignored) so users never have to re-export keys per terminal
        if load_dotenv:
            _load_dotenv_if_present(Path(__file__).resolve().parent.parent / ".env")
        with open(providers_cfg_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        self.providers_cfg: Dict[str, Any] = self.cfg.get("providers", {})
        self.roles_cfg: Dict[str, Any] = self.cfg.get("roles", {})
        self.cache = ResponseCache(cache_db_path)
        self.ledger_path = ledger_path
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_budget_usd = max_budget_usd
        self.dry_run = dry_run
        self.total_cost_usd = 0.0
        self._reserved_usd = 0.0
        self.total_calls = 0
        self.cache_hits = 0

        self._pools: Dict[str, ProviderKeyPool] = {}
        self._semaphores: Dict[str, asyncio.Semaphore] = {}
        # Single unified lock guarding total_cost_usd, _reserved_usd, total_calls, and ledger appends across BOTH async & sync paths!
        self._budget_lock = threading.Lock()
        self._sync_lock = self._budget_lock

    def discover_provider_keys(self, provider: str) -> List[Tuple[str, str]]:
        """Return list of (label, api_key) from api_key_envs, comma-separated api_key_env, or local dummy."""
        pcfg = self.providers_cfg[provider]
        found: List[Tuple[str, str]] = []
        env_names: List[str] = []
        if "api_key_envs" in pcfg and pcfg["api_key_envs"]:
            env_names.extend(list(pcfg["api_key_envs"]))
        if "api_key_env" in pcfg and pcfg["api_key_env"]:
            if pcfg["api_key_env"] not in env_names:
                env_names.append(pcfg["api_key_env"])

        for ename in env_names:
            raw = os.getenv(ename, "").strip()
            if not raw:
                continue
            # Also allow comma-separated keys inside a single env var!
            parts = [p.strip() for p in raw.split(",") if p.strip()]
            for i, key in enumerate(parts):
                label = ename if len(parts) == 1 else f"{ename}[{i+1}]"
                found.append((label, key))

        if not found and provider == "local_vllm":
            found.append(("local_vllm", "dummy-local-key"))
        return found

    def _get_pool_and_sem(self, provider: str) -> Tuple[ProviderKeyPool, asyncio.Semaphore]:
        if provider not in self._pools:
            pcfg = self.providers_cfg[provider]
            keys = self.discover_provider_keys(provider)
            if not keys:
                if self.dry_run:
                    keys = [("dry-run", "dry-run")]
                else:
                    expected = pcfg.get("api_key_envs") or [pcfg.get("api_key_env", "OPENAI_API_KEY")]
                    raise EnvironmentError(
                        f"No API keys found for provider '{provider}'. "
                        f"Set at least one of env vars: {expected}"
                    )
            rpm = pcfg.get("rpm_per_key")
            rpm_int = int(rpm) if rpm is not None else None
            slots = [
                KeySlot(
                    slot_name=label,
                    client=AsyncOpenAI(
                        api_key=key,
                        base_url=pcfg["base_url"],
                        timeout=float(pcfg.get("timeout_sec", 60.0)),
                        max_retries=0,  # Let ProviderKeyPool fail over immediately to the next healthy key!
                    ),
                    rpm_limit=rpm_int,
                )
                for label, key in keys
            ]
            self._pools[provider] = ProviderKeyPool(provider, slots)
            # Scale concurrency smoothly with number of keys if configured per key or capped by max_concurrency
            base_conc = int(pcfg.get("max_concurrency", 6))
            per_key_conc = pcfg.get("concurrency_per_key")
            eff_conc = int(per_key_conc) * len(slots) if per_key_conc else base_conc
            self._semaphores[provider] = asyncio.Semaphore(max(1, eff_conc))
        return self._pools[provider], self._semaphores[provider]

    def estimate_cost(
        self,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
    ) -> float:
        mcfg = self.providers_cfg.get(provider, {}).get("models", {}).get(model, {})
        if not mcfg and model == "text-embedding-3-small":
            return (input_tokens * 0.02) / 1_000_000.0
        if not mcfg and model == "text-embedding-3-large":
            return (input_tokens * 0.13) / 1_000_000.0
        in_price = float(mcfg.get("input_per_m", 0.50))
        out_price = float(mcfg.get("output_per_m", 2.00))
        uncached_in = max(0, input_tokens - cached_tokens)
        return (uncached_in * in_price + cached_tokens * in_price * 0.25 + output_tokens * out_price) / 1_000_000.0

    def assert_external_budget(self, est_cost_usd: float) -> None:
        """Thread-safe non-reserving budget check for synchronous external SDK calls."""
        with self._budget_lock:
            if (self.total_cost_usd + self._reserved_usd) >= self.max_budget_usd or (
                est_cost_usd > 0.0 and (self.total_cost_usd + self._reserved_usd + est_cost_usd) > self.max_budget_usd
            ):
                raise BudgetExceededError(
                    f"Hard budget circuit-breaker triggered (external SDK): spent ${self.total_cost_usd:.4f} "
                    f"+ reserved ${self._reserved_usd:.4f} + est ${est_cost_usd:.4f} > limit ${self.max_budget_usd:.4f}"
                )

    def reserve_external_budget(self, est_cost_usd: float) -> float:
        """Atomically check and reserve budget for a concurrent external SDK call (call release_external_budget in finally)."""
        est = max(0.0, float(est_cost_usd))
        with self._budget_lock:
            if (self.total_cost_usd + self._reserved_usd) >= self.max_budget_usd or (
                est > 0.0 and (self.total_cost_usd + self._reserved_usd + est) > self.max_budget_usd
            ):
                raise BudgetExceededError(
                    f"Hard budget circuit-breaker triggered (external SDK): spent ${self.total_cost_usd:.4f} "
                    f"+ reserved ${self._reserved_usd:.4f} + est ${est:.4f} > limit ${self.max_budget_usd:.4f}"
                )
            self._reserved_usd += est
            return est

    def release_external_budget(self, reserved_usd: float) -> None:
        """Release a prior atomic external budget reservation."""
        with self._budget_lock:
            self._reserved_usd = max(0.0, self._reserved_usd - max(0.0, float(reserved_usd)))

    @contextmanager
    def external_budget_reservation(self, est_cost_usd: float):
        """Context manager enforcing atomic concurrency-safe budget reservation around synchronous external SDK calls."""
        reserved = self.reserve_external_budget(est_cost_usd)
        try:
            yield reserved
        finally:
            self.release_external_budget(reserved)

    def record_external_usage(
        self,
        *,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int = 0,
        cost_usd: Optional[float] = None,
        tag: str = "external_sdk",
        latency_ms: float = 0.0,
    ) -> float:
        """Thread-safe ledger accounting for external SDK calls so spend never bypasses total_cost_usd/ledger."""
        cost = self.estimate_cost(provider, model, input_tokens, output_tokens, 0) if cost_usd is None else float(cost_usd)
        with self._budget_lock:
            self.total_cost_usd += cost
            self.total_calls += 1
            with open(self.ledger_path, "a", encoding="utf-8") as lf:
                lf.write(
                    json.dumps(
                        {
                            "ts": time.time(),
                            "tag": tag,
                            "provider": provider,
                            "key_slot": "external_sdk",
                            "model": model,
                            "finish_reason": "external",
                            "sent_temperature": None,
                            "max_tokens": None,
                            "in": int(input_tokens),
                            "cached": 0,
                            "out": int(output_tokens),
                            "cost_usd": round(cost, 6),
                            "cum_usd": round(self.total_cost_usd, 6),
                            "latency_ms": round(latency_ms, 1),
                        }
                    )
                    + "\n"
                )
        return cost

    def resolve_role_chain(self, role: str) -> List[Tuple[str, str]]:
        """Return ordered [(provider, model), ...] starting with primary role target followed by configured fallbacks."""
        rcfg = self.roles_cfg[role]
        chain: List[Tuple[str, str]] = [(rcfg["provider"], rcfg["model"])]
        for fb in rcfg.get("fallbacks", []) or []:
            chain.append((fb["provider"], fb["model"]))
        return chain

    def resolve_role(self, role: str) -> Tuple[str, str]:
        return self.resolve_role_chain(role)[0]

    @staticmethod
    def _fingerprint(
        provider: str,
        model: str,
        messages: List[Dict[str, Any]],
        temperature: float,
        max_tokens: int = 1500,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> str:
        payload = json.dumps(
            {
                "provider": provider,
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "extra_body": extra_body or None,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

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
        retries: int = 4,
    ) -> Dict[str, Any]:
        if role:
            targets = self.resolve_role_chain(role)
        else:
            assert provider and model, "Specify either role or (provider, model)"
            targets = [(provider, model)]

        # Try primary target first, automatically cascading to configured free-first fallbacks on failure/exhaustion
        last_target_err: Optional[Exception] = None
        for t_idx, (cur_provider, cur_model) in enumerate(targets):
            try:
                return await self._complete_single(
                    messages,
                    provider=cur_provider,
                    model=cur_model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    tag=tag,
                    use_cache=use_cache,
                    retries=retries,
                )
            except BudgetExceededError:
                raise
            except Exception as e:
                last_target_err = e
                if t_idx + 1 < len(targets):
                    continue
        raise RuntimeError(f"All targets failed for role={role or targets[0]}: {last_target_err}")

    async def _complete_single(
        self,
        messages: List[Dict[str, Any]],
        *,
        provider: str,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 1500,
        tag: str = "generic",
        use_cache: bool = True,
        retries: int = 4,
    ) -> Dict[str, Any]:
        mcfg_fp = self.providers_cfg.get(provider, {}).get("models", {}).get(model, {})
        req_hash = self._fingerprint(
            provider, model, messages, temperature, max_tokens=max_tokens, extra_body=mcfg_fp.get("extra_body")
        )
        if use_cache:
            cached = self.cache.get(req_hash)
            if cached is not None:
                self.cache_hits += 1
                cached["cost_usd"] = 0.0
                cached["latency_ms"] = 0.0
                return cached

        # Atomic concurrency-safe budget reservation using the unified _budget_lock (shared with sync external SDKs!)
        est_in_tok = max(128, sum(len(str(m.get("content", ""))) for m in messages) // 4)
        est_upper = self.estimate_cost(provider, model, est_in_tok, max_tokens, 0)
        with self._budget_lock:
            if (self.total_cost_usd + self._reserved_usd) >= self.max_budget_usd or (
                est_upper > 0.0 and (self.total_cost_usd + self._reserved_usd + est_upper) > self.max_budget_usd
            ):
                raise BudgetExceededError(
                    f"Hard budget circuit-breaker triggered: spent ${self.total_cost_usd:.4f} "
                    f"+ reserved ${self._reserved_usd:.4f} + est ${est_upper:.4f} > limit ${self.max_budget_usd:.4f}"
                )
            self._reserved_usd += est_upper

        try:
            if self.dry_run:
                return {
                    "text": '{"dry_run": true}',
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cached_tokens": 0,
                    "cost_usd": 0.0,
                    "latency_ms": 0.0,
                    "from_cache": False,
                }

            pool, sem = self._get_pool_and_sem(provider)
            last_err: Optional[Exception] = None
            max_attempts = max(retries, len(pool.slots) + 6)
            for attempt in range(max_attempts):
                slot = await pool.acquire()
                try:
                    async with sem:
                        t0 = time.perf_counter()
                        mcfg = self.providers_cfg.get(provider, {}).get("models", {}).get(model, {})
                        req_kwargs: Dict[str, Any] = {
                            "model": model,
                            "messages": messages,
                        }
                        # OpenAI GPT-5/o-series models require max_completion_tokens (and may reject temperature!=1)
                        if mcfg.get("use_max_completion_tokens") or (
                            provider == "openai_official" and model.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))
                        ):
                            req_kwargs["max_completion_tokens"] = max_tokens
                        else:
                            req_kwargs["max_tokens"] = max_tokens
                            req_kwargs["temperature"] = temperature
                        if mcfg.get("extra_body"):
                            req_kwargs["extra_body"] = mcfg["extra_body"]
                        resp = await slot.client.chat.completions.create(**req_kwargs)
                        latency_ms = (time.perf_counter() - t0) * 1000.0
                    slot.mark_success()
                    text = resp.choices[0].message.content or ""
                    finish_reason = getattr(resp.choices[0], "finish_reason", None)
                    usage = resp.usage
                    in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                    out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                    details = getattr(usage, "prompt_tokens_details", None)
                    cached_tok = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
                    cost = self.estimate_cost(provider, model, in_tok, out_tok, cached_tok)

                    with self._budget_lock:
                        self.total_cost_usd += cost
                        self.total_calls += 1
                        with open(self.ledger_path, "a", encoding="utf-8") as lf:
                            lf.write(
                                json.dumps(
                                    {
                                        "ts": time.time(),
                                        "tag": tag,
                                        "provider": provider,
                                        "key_slot": slot.slot_name,
                                        "model": model,
                                        "finish_reason": finish_reason,
                                        "sent_temperature": req_kwargs.get("temperature"),
                                        "max_tokens": max_tokens,
                                        "in": in_tok,
                                        "cached": cached_tok,
                                        "out": out_tok,
                                        "cost_usd": round(cost, 6),
                                        "cum_usd": round(self.total_cost_usd, 6),
                                        "latency_ms": round(latency_ms, 1),
                                    }
                                )
                                + "\n"
                            )
                    if use_cache and text.strip():
                        self.cache.put(req_hash, provider, model, text, in_tok, out_tok, cached_tok)
                    return {
                        "text": text,
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                        "cached_tokens": cached_tok,
                        "cost_usd": cost,
                        "latency_ms": latency_ms,
                        "from_cache": False,
                    }
                except Exception as e:
                    last_err = e
                    if _is_rate_limit_error(e):
                        slot.mark_rate_limited(time.monotonic())
                        err_s = str(e)
                        # Fail fast if ALL keys exhausted daily RPD quota; otherwise sleep through 1-min TPM window!
                        if attempt + 1 >= len(pool.slots) and ("PerDay" in err_s or "per day" in err_s.lower()):
                            if attempt + 1 >= len(pool.slots) + 1:
                                break
                        if attempt + 1 < len(pool.slots):
                            await asyncio.sleep(0.3)
                        else:
                            await asyncio.sleep(min(35.0, 12.0 * (attempt - len(pool.slots) + 2)))
                        continue
                    await asyncio.sleep(min(20.0, 2.0 ** attempt))
            raise RuntimeError(f"LLM call failed after {max_attempts} attempts ({provider}/{model}): {last_err}")
        finally:
            with self._budget_lock:
                self._reserved_usd = max(0.0, self._reserved_usd - est_upper)

    def build_vision_message(
        self,
        text_prompt: str,
        image_paths: List[Path],
        max_edge: int = 768,
    ) -> Dict[str, Any]:
        """Build a multi-image OpenAI-compatible user message."""
        content: List[Dict[str, Any]] = [{"type": "text", "text": text_prompt}]
        for idx, p in enumerate(image_paths):
            b64 = encode_image_resized(p, max_edge=max_edge)
            content.append({"type": "text", "text": f"[Image #{idx+1}: {p.name}]"})
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        return {"role": "user", "content": content}
