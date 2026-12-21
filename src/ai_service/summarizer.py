"""AI providers — DashScope and OpenRouter with shared parsing logic."""

import asyncio
import json
import logging
import re
import time
from typing import Any

import httpx

from src.core.config import settings
from src.ai_service.models import NewsAnalysis
from src.ai_service.prompt_loader import get_analysis_prompt, load_prompt

logger = logging.getLogger(__name__)

# Serialise outbound requests per provider so concurrent jobs (collection,
# digest, translation) cannot burst past the free-tier rate limits.
# The lock is held only across the pacing sleep — enough to guarantee
# minimum spacing between request start times.
_OPENROUTER_PACE_LOCK = asyncio.Lock()
_MISTRAL_PACE_LOCK = asyncio.Lock()
_GROQ_PACE_LOCK = asyncio.Lock()
_GEMINI_PACE_LOCK = asyncio.Lock()

# Some free/edge-fronted APIs (Groq, Gemini) reject non-browser user agents
# with Cloudflare error 1010; send a normal browser UA on every request.
_BROWSER_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)

# OpenRouter key pool (round-robin across free accounts, 50 req/day each).
_OPENROUTER_KEY_LOCK = asyncio.Lock()
_OPENROUTER_KEY_CURSOR = 0
_OPENROUTER_KEY_COOLDOWN: dict[str, float] = {}


def _openrouter_keys() -> list[str]:
    """All configured OpenRouter keys (primary first, duplicates removed)."""
    raw = ",".join(
        part
        for part in (settings.openrouter_api_key, settings.openrouter_api_keys)
        if part
    )
    keys: list[str] = []
    for part in raw.split(","):
        key = part.strip()
        if key and key not in keys:
            keys.append(key)
    return keys


def _seconds_until_utc_midnight() -> float:
    """Seconds until the next UTC midnight (OpenRouter daily quota reset)."""
    return 86400 - (time.time() % 86400) + 60

# Valid sentiment values
_VALID_SENTIMENTS = {"bullish", "bearish", "neutral"}

# Phrases that only occur in the JSON example inside prompts/analyze.txt. Weak
# models sometimes echo the schema instead of doing the task — when that
# happens we reject the response so the next model in the rotation is tried.
_PROMPT_ECHO_MARKERS = (
    "yangilik sarlavhasining tabiiy o'zbekcha tarjimali",
    "qisqa xulosa, maksimal 2 ta qisqa gap",
    "batafsil tavsif, maksimal 5 ta gap",
    # Model leaked its chain-of-thought / meta commentary into a field
    "the user wants",
    "the user asks",
    "let me ",
    "i need to",
    "here's",
    "rules:",
    "the text is about",
)

# DeepSeek web / free-provider footers appended to some responses
_WATERMARKS = (
    "This response is AI-generated, for reference only.",
    "This is AI-generated content, for reference only.",
    "Bu javob AI tomonidan yaratilgan, faqat ma'lumot uchun.",
)


class BaseAIProvider:
    """Shared logic for AI providers (prompt building, JSON parsing, HTTP)."""

    def __init__(self) -> None:
        self.model = settings.ai_model
        self.timeout = settings.request_timeout

    # ------------------------------------------------------------------
    # Provider-specific overrides
    # ------------------------------------------------------------------
    @property
    def api_base(self) -> str:
        raise NotImplementedError  # pragma: no cover

    @property
    def api_key(self) -> str:
        raise NotImplementedError  # pragma: no cover

    def _extra_headers(self) -> dict[str, str]:
        return {}

    def _extra_payload(self) -> dict[str, Any]:
        return {}

    async def _before_request(self) -> None:
        """Optional hook called before every API request."""
        pass  # pragma: no cover

    # ------------------------------------------------------------------
    # High-level API
    # ------------------------------------------------------------------
    async def analyze_news(self, title: str, content: str) -> NewsAnalysis:
        """Analyze a single news article and return structured analysis."""
        prompt = get_analysis_prompt().format(
            title=title[:2000],
            content=content[:4000],
        )
        system = load_prompt("system_analyze")
        text = await self.generate(prompt, system=system, json_mode=True, max_tokens=2048)
        try:
            return self._parse_analysis(text)
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning("JSON parse failed for analysis, retrying once: %s", e)
            retry_prompt = prompt + "\n\nESLATMA: Oldingi javob noto'g'ri JSON edi. FAQAT to'g'ri JSON qaytaring, markdown va izoh yo'q."
            text = await self.generate(retry_prompt, system=system, json_mode=True, max_tokens=2048)
            return self._parse_analysis(text)

    async def generate_digest(self, news_items: list[dict]) -> list[dict]:
        """Generate a daily digest summary from a list of news items."""
        items_text = "\n\n".join(
            f"[{i+1}] {item.get('title', '')} - {item.get('content', '')[:200]}"
            for i, item in enumerate(news_items[:15])
        )
        prompt = load_prompt("digest").format(news_items=items_text)
        system = load_prompt("system_digest")
        text = await self.generate(prompt, system=system, json_mode=True, max_tokens=3072)
        try:
            return self._parse_digest(text)
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning("JSON parse failed for digest, retrying once: %s", e)
            retry_prompt = prompt + "\n\nESLATMA: Oldingi javob noto'g'ri JSON edi. FAQAT to'g'ri JSON qaytaring, markdown va izoh yo'q."
            text = await self.generate(retry_prompt, system=system, json_mode=True, max_tokens=3072)
            return self._parse_digest(text)

    # ------------------------------------------------------------------
    # Shared HTTP layer
    # ------------------------------------------------------------------
    async def generate(self, prompt: str, system: str | None = None, max_tokens: int | None = None, json_mode: bool = False, temperature: float = 0.7) -> str:
        """Send a prompt to the provider and return the AI's text response.

        Args:
            prompt: The user prompt.
            system: Optional system prompt.
            max_tokens: Override the default token limit (defaults to 1024).
            json_mode: When True, request strict JSON output via
                ``response_format`` (OpenAI-compatible providers).
            temperature: Sampling temperature (lower = more faithful — use
                ~0.2 for translation tasks).
        """
        messages: list[dict[str, Any]] = []
        # qwen-mt (machine translation) models only accept 'user'/'assistant'
        # roles — merge the system prompt into the user message for them.
        is_mt_model = "qwen-mt" in self.model
        if system:
            if is_mt_model:
                prompt = f"{system}\n\n{prompt}"
            else:
                messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens or 1024,
            **self._extra_payload(),
        }
        # kimi-k3 (Moonshot) rejects the temperature parameter outright (HTTP 400)
        if not self.model.startswith("kimi"):
            payload["temperature"] = temperature
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            **self._extra_headers(),
        }

        url = f"{self.api_base}/chat/completions"
        await self._before_request()
        return await self._post_chat_completions(url, headers, payload)

    @staticmethod
    def _extract_content(data: dict[str, Any]) -> str:
        """Pull the text out of a chat-completion response.

        Some free/reasoning models return ``content: null`` and put the text in
        ``reasoning`` / ``reasoning_content`` instead — handle both, and fail
        loudly (empty response) instead of returning None and crashing later.
        """
        choices = data.get("choices") or []
        message = (choices[0].get("message") if choices else None) or {}
        text = message.get("content")
        if not text:
            text = message.get("reasoning_content") or message.get("reasoning")
        if not text or not str(text).strip():
            raise ValueError("Empty AI response (no content/reasoning in message)")
        return str(text)

    @staticmethod
    def _strip_watermarks(text: str) -> str:
        """Remove provider footer watermarks (e.g. DeepSeek web) from responses."""
        lowered = text.lower()
        for marker in _WATERMARKS:
            idx = lowered.find(marker.lower())
            if idx != -1:
                text = text[:idx]
        return text.strip()

    async def _post_chat_completions(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> str:
        """Execute one chat/completions request with 429 retry."""
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                start = time.monotonic()
                resp = await client.post(url, headers=headers, json=payload)
                elapsed_ms = (time.monotonic() - start) * 1000
                resp.raise_for_status()
                data = resp.json()
                text = self._extract_content(data)
                logger.debug("AI response in %.0fms, model=%s", elapsed_ms, self.model)
                return self._strip_watermarks(text)
        except httpx.TimeoutException as e:
            logger.error("AI timeout (%s): type=%s, url=%s", self.timeout, type(e).__name__, url)
            raise
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 429:
                logger.warning("AI rate limit hit, waiting 5s before retry...")
                await asyncio.sleep(5)
                try:
                    async with httpx.AsyncClient(timeout=self.timeout) as client:
                        resp = await client.post(url, headers=headers, json=payload)
                        resp.raise_for_status()
                        data = resp.json()
                        return self._strip_watermarks(self._extract_content(data))
                except Exception as retry_e:
                    logger.error("AI retry after 429 also failed: %s", retry_e)
                    raise
            logger.error("AI HTTP error: %d %s - body: %s", e.response.status_code, e.response.reason_phrase, e.response.text[:300])
            raise
        except Exception as e:
            logger.error("AI unexpected error: type=%s, msg=%s", type(e).__name__, e)
            raise

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_analysis(text: str) -> NewsAnalysis:
        """Parse JSON response into NewsAnalysis with strict validation."""
        data = BaseAIProvider._extract_json(text)
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object, got {type(data).__name__}")

        sentiment = str(data.get("sentiment", "neutral")).lower().strip()
        if sentiment not in _VALID_SENTIMENTS:
            sentiment = "neutral"

        importance = data.get("importance_score", 50)
        try:
            importance = int(importance)
        except (TypeError, ValueError):
            importance = 50
        importance = max(0, min(100, importance))

        tags = data.get("tags", []) or []
        if not isinstance(tags, list):
            tags = []
        tags = [str(t).strip() for t in tags if t]

        title_uz = str(data.get("title_uz", "") or "").strip()
        summary_uz = str(data.get("summary_uz", "") or "").strip()
        analysis_uz = str(data.get("analysis_uz", "") or "").strip()

        # Reject schema echoes and empty/invalid output so rotation can retry.
        joined = f"{title_uz} {summary_uz} {analysis_uz}".lower()
        if any(marker in joined for marker in _PROMPT_ECHO_MARKERS):
            raise ValueError("AI echoed prompt/reasoning text instead of the news")
        if not title_uz or not analysis_uz:
            raise ValueError("AI response missing title_uz/analysis_uz")
        if len(title_uz) > 300 or "\n" in title_uz:
            raise ValueError("AI response title_uz is not a single short headline")

        return NewsAnalysis(
            title_uz=title_uz,
            summary_uz=summary_uz,
            analysis_uz=analysis_uz,
            importance_score=importance,
            sentiment=sentiment,
            tags=tags,
        )

    @staticmethod
    def _parse_digest(text: str) -> list[dict]:
        """Parse JSON response into a list of digest items."""
        data = BaseAIProvider._extract_json(text)
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            items = data.get("items", [])
        else:
            raise ValueError(f"Expected JSON object or array, got {type(data).__name__}")

        if not isinstance(items, list):
            raise ValueError("'items' must be a list")
        return BaseAIProvider._normalize_digest_items(items)

    @staticmethod
    def _normalize_digest_items(items: list) -> list[dict]:
        """Validate and normalize digest items."""
        result = []
        for item in items:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text", "") or "").strip()
            if not text:
                continue
            sentiment = str(item.get("sentiment", "neutral") or "neutral").lower().strip()
            if sentiment not in {"bullish", "bearish", "neutral"}:
                sentiment = "neutral"
            try:
                importance = int(item.get("importance", 50) or 50)
            except (TypeError, ValueError):
                importance = 50
            result.append({
                "text": text,
                "sentiment": sentiment,
                "source_link": str(item.get("source_link", "") or "").strip(),
                "importance": max(0, min(100, importance)),
            })
        return result

    @staticmethod
    def _extract_json(text: str) -> Any:
        """Extract and parse JSON from AI response text.

        Handles markdown code blocks, extra text, and common formatting issues.
        """
        text = text.strip()

        # Remove markdown code block markers
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(lines[1:])
        if text.endswith("```"):
            text = text[:-3].strip()

        # Try direct parse first
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Find balanced JSON object or array
        for start_char, end_char in (("{", "}"), ("[", "]")):
            start_idx = text.find(start_char)
            if start_idx == -1:
                continue
            depth = 0
            for i, ch in enumerate(text[start_idx:], start=start_idx):
                if ch == start_char:
                    depth += 1
                elif ch == end_char:
                    depth -= 1
                    if depth == 0:
                        candidate = text[start_idx : i + 1]
                        try:
                            return json.loads(candidate)
                        except json.JSONDecodeError:
                            cleaned = BaseAIProvider._clean_json(candidate)
                            try:
                                return json.loads(cleaned)
                            except json.JSONDecodeError as e:
                                raise ValueError(f"Failed to parse extracted JSON: {e}")
            # Unbalanced
            continue

        raise ValueError("No JSON object or array found in response")

    @staticmethod
    def _clean_json(text: str) -> str:
        """Clean common JSON formatting issues."""
        # Replace curly/smart quotes
        for bad, good in [
            ("\u201c", '"'),
            ("\u201d", '"'),
            ("\u2018", '"'),
            ("\u2019", '"'),
            ("\u2013", "-"),
            ("\u2014", "-"),
            ("\u00a0", " "),
        ]:
            text = text.replace(bad, good)

        # Remove trailing commas before closing braces/brackets
        text = re.sub(r",(\s*[}\]])", r"\1", text)

        # Remove C-style line comments
        text = re.sub(r"//[^\n]*", "", text)

        return text


class DashScopeProvider(BaseAIProvider):
    """DashScope Qwen API provider (OpenAI-compatible)."""

    # Learned at runtime: when a call gets 401 on one region, the provider
    # retries the other region and remembers the working one for the rest
    # of the process (Singapore keys must use the -intl endpoint, China
    # keys the mainland one — a mismatch always returns "Incorrect API key").
    REGION_CN = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    REGION_INTL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
    region_override: str | None = None

    def __init__(self) -> None:
        super().__init__()
        self._api_base = settings.dashscope_api_base
        self._api_key = settings.dashscope_api_key
        if DashScopeProvider.region_override:
            self._api_base = DashScopeProvider.region_override

    @property
    def api_base(self) -> str:
        return self._api_base

    @property
    def api_key(self) -> str:
        return self._api_key

    def _other_region(self) -> str | None:
        if "intl." in self._api_base:
            return self.REGION_CN
        if "//dashscope.aliyuncs.com" in self._api_base:
            return self.REGION_INTL
        return None

    async def generate(self, prompt: str, system: str | None = None, max_tokens: int | None = None, json_mode: bool = False, temperature: float = 0.7) -> str:
        """Generate with automatic cross-region retry on auth errors."""
        try:
            return await super().generate(prompt, system=system, max_tokens=max_tokens, json_mode=json_mode, temperature=temperature)
        except Exception as e:
            if "401" not in str(e):
                raise
            alt = self._other_region()
            if not alt or alt == self._api_base:
                raise
            logger.warning(
                "DashScope 401 via %s — retrying via %s (region/key mismatch)",
                self._api_base, alt,
            )
            self._api_base = alt
            type(self).region_override = alt
            return await super().generate(prompt, system=system, max_tokens=max_tokens, json_mode=json_mode, temperature=temperature)

    def _extra_payload(self) -> dict[str, Any]:
        # Qwen3 reasoning models consume output tokens on chain-of-thought by
        # default in non-streaming calls; disable thinking to keep responses
        # fast, cheap, and free of reasoning_content.
        if "qwen3" in self.model:
            return {"enable_thinking": False}
        return {}


class OpenRouterProvider(BaseAIProvider):
    """OpenRouter AI provider with free models.

    Supports a pool of free accounts (``OPENROUTER_API_KEYS``): requests are
    round-robined across keys and a key that hits its daily quota is cooled
    until the next UTC midnight, so the 50 req/day per-account cap no longer
    stalls the bot.
    """

    def __init__(self) -> None:
        super().__init__()
        self._api_base = settings.openrouter_api_base
        self._api_key = settings.openrouter_api_key

    @property
    def api_base(self) -> str:
        return self._api_base

    @property
    def api_key(self) -> str:
        return self._api_key

    def _extra_headers(self) -> dict[str, str]:
        return {"Referer": "https://github.com/crypto-news-bot"}

    async def _before_request(self) -> None:
        # Respect OpenRouter free-tier rate limits (~20 RPM) across all jobs
        async with _OPENROUTER_PACE_LOCK:
            await asyncio.sleep(3)

    @staticmethod
    async def _acquire_key(keys: list[str]) -> str:
        """Pick the next key whose cooldown has expired (round-robin)."""
        global _OPENROUTER_KEY_CURSOR
        async with _OPENROUTER_KEY_LOCK:
            now = time.time()
            count = len(keys)
            for offset in range(count):
                idx = (_OPENROUTER_KEY_CURSOR + offset) % count
                key = keys[idx]
                if _OPENROUTER_KEY_COOLDOWN.get(key, 0) <= now:
                    # Advance past the picked key and try to spread load.
                    _OPENROUTER_KEY_CURSOR = (idx + 1) % count
                    return key
        raise RuntimeError("All OpenRouter keys are cooling down (daily quota reached)")

    @staticmethod
    def _is_key_failure(exc: Exception) -> tuple[bool, float]:
        """Return (should_cool_key, cooldown_seconds) for an exception.

        A 401/402/403 or a 429 whose body reports an account-level quota is a
        key problem — rotate to the next key. Upstream/model 429s are not the
        key's fault and are left to the model fallback chain.
        """
        status = getattr(getattr(exc, "response", None), "status_code", None)
        body = ""
        response = getattr(exc, "response", None)
        if response is not None:
            try:
                body = (response.text or "").lower()
            except Exception:
                body = ""
        text = (body or str(exc).lower())
        if status in (401, 402):
            return True, _seconds_until_utc_midnight()
        if status == 403 and any(
            marker in text
            for marker in ("quota", "exhaust", "limit", "invalid", "key", "credit")
        ):
            return True, _seconds_until_utc_midnight()
        if status == 429:
            if "provider returned error" in text or "upstream" in text:
                return False, 0.0
            if any(
                marker in text
                for marker in (
                    "free-models-per-day",
                    "free model",
                    "daily",
                    "quota",
                    "credit",
                    "add 10 credits",
                )
            ):
                return True, _seconds_until_utc_midnight()
            # Generic per-key rate limit — short cooldown, try another key.
            return True, 90.0
        return False, 0.0

    async def generate(  # type: ignore[override]
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        temperature: float = 0.7,
    ) -> str:
        keys = _openrouter_keys()
        if len(keys) <= 1:
            if keys:
                self._api_key = keys[0]
            return await super().generate(
                prompt,
                system=system,
                max_tokens=max_tokens,
                json_mode=json_mode,
                temperature=temperature,
            )

        last_exc: Exception | None = None
        for _ in range(len(keys)):
            key = await self._acquire_key(keys)
            self._api_key = key
            try:
                return await super().generate(
                    prompt,
                    system=system,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                    temperature=temperature,
                )
            except Exception as e:
                last_exc = e
                cool, seconds = self._is_key_failure(e)
                if not cool:
                    raise
                _OPENROUTER_KEY_COOLDOWN[key] = time.time() + seconds
                logger.warning(
                    "OpenRouter key ...%s hit its limit — switching to next key (cooldown %.0fs)",
                    key[-4:],
                    seconds,
                )
        raise last_exc or RuntimeError("All OpenRouter keys exhausted")


class OmniRouteProvider(BaseAIProvider):
    """OmniRoute AI provider — self-hosted OpenAI-compatible LLM router."""

    def __init__(self) -> None:
        super().__init__()
        self._api_base = settings.omniroute_api_base
        self._api_key = settings.omniroute_api_key or "sk-omniroute"
        # OmniRoute can be slow (SSE buffering) — allow more headroom than default
        self.timeout = max(settings.request_timeout, 90)

    @property
    def api_base(self) -> str:
        return self._api_base

    @property
    def api_key(self) -> str:
        return self._api_key

    def _extra_payload(self) -> dict[str, Any]:
        # OmniRoute streams SSE by default — force a plain JSON response
        return {"stream": False}

    @staticmethod
    def _parse_sse(text: str) -> str:
        """Parse an SSE stream response into a single text string.

        OmniRoute sometimes ignores ``stream: false`` and replies with
        ``data: {...}`` lines. Concatenate every ``delta.content`` chunk.
        """
        parts: list[str] = []
        for line in text.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[len("data:"):].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                chunk = json.loads(payload)
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                content = delta.get("content")
                if content:
                    parts.append(content)
            except json.JSONDecodeError:
                continue
        return "".join(parts).strip()

    async def _post_chat_completions(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> str:
        """OmniRoute request with SSE-tolerant response handling."""
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                text = resp.text
                if text.lstrip().startswith("data:"):
                    text = self._parse_sse(text)
                else:
                    data = resp.json()
                    text = data["choices"][0]["message"]["content"]
                return self._strip_watermarks(text)
        except httpx.TimeoutException as e:
            logger.error("OmniRoute timeout: %s", e)
            raise
        except httpx.HTTPStatusError as e:
            logger.error("OmniRoute HTTP error: %d - body: %s", e.response.status_code, e.response.text[:300])
            raise
        except Exception as e:
            logger.error("OmniRoute unexpected error: %s", e)
            raise


class MistralProvider(BaseAIProvider):
    """Mistral La Plateforme provider (OpenAI-compatible API).

    Used as the last-resort fallback when both the primary rotation and the
    backup provider fail — e.g. when the OpenRouter free daily quota is
    exhausted mid-day.
    """

    def __init__(self) -> None:
        super().__init__()
        self._api_base = settings.mistral_api_base
        self._api_key = settings.mistral_api_key

    @property
    def api_base(self) -> str:
        return self._api_base

    @property
    def api_key(self) -> str:
        return self._api_key

    async def _before_request(self) -> None:
        # Mistral free tier allows ~1 req/s — serialise all requests (shared
        # across instances via the module lock) and keep a polite gap.
        async with _MISTRAL_PACE_LOCK:
            await asyncio.sleep(2.0)


class GroqProvider(BaseAIProvider):
    """Groq cloud API provider (OpenAI-compatible, fast free tier)."""

    def __init__(self) -> None:
        super().__init__()
        self._api_base = settings.groq_api_base
        self._api_key = settings.groq_api_key
        models = [m.strip() for m in (settings.groq_models or "").split(",") if m.strip()]
        if models:
            self.model = models[0]

    @property
    def api_base(self) -> str:
        return self._api_base

    @property
    def api_key(self) -> str:
        return self._api_key

    def _extra_headers(self) -> dict[str, str]:
        return {"User-Agent": _BROWSER_UA, "Accept": "application/json"}

    async def _before_request(self) -> None:
        # Groq free tier allows ~30 RPM per model — keep a small polite gap.
        async with _GROQ_PACE_LOCK:
            await asyncio.sleep(0.4)


class GeminiProvider(BaseAIProvider):
    """Google Gemini provider using the native generateContent API."""

    def __init__(self) -> None:
        super().__init__()
        self._api_base = settings.gemini_api_base.rstrip("/")
        self._api_key = settings.gemini_api_key
        models = [m.strip() for m in (settings.gemini_models or "").split(",") if m.strip()]
        if models:
            self.model = models[0]
        self.timeout = max(settings.request_timeout, 90)

    @property
    def api_base(self) -> str:
        return self._api_base

    @property
    def api_key(self) -> str:
        return self._api_key

    @staticmethod
    def _extract_text(data: dict[str, Any]) -> str:
        candidates = data.get("candidates") or []
        if not candidates:
            blocked = (data.get("promptFeedback") or {}).get("blockReason") or "empty"
            raise ValueError(f"Gemini returned no candidates ({blocked})")
        cand = candidates[0] or {}
        parts = ((cand.get("content") or {}).get("parts") or [])
        text = "".join(str(p.get("text") or "") for p in parts if not p.get("thought"))
        if not text.strip():
            text = "".join(str(p.get("text") or "") for p in parts)
        if not text.strip():
            raise ValueError(f"Gemini empty response (finish={cand.get('finishReason')})")
        return text

    async def generate(  # type: ignore[override]
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        temperature: float = 0.7,
    ) -> str:
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens or 1024,
                # Flash models otherwise spend most of the output budget on
                # hidden chain-of-thought tokens, making replies slow/empty.
                "thinkingConfig": {"thinkingBudget": 0},
            },
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        if json_mode:
            payload["generationConfig"]["responseMimeType"] = "application/json"

        url = f"{self._api_base}/models/{self.model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "User-Agent": _BROWSER_UA,
            "Accept": "application/json",
        }
        # Free-tier Gemini allows ~15 requests/minute; a 4s gap keeps the
        # collection + translation jobs comfortably below that ceiling.
        async with _GEMINI_PACE_LOCK:
            await asyncio.sleep(4.0)
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = None
            for attempt in range(3):
                resp = await client.post(
                    url, params={"key": self._api_key}, headers=headers, json=payload
                )
                if resp.status_code in (429, 503) and attempt < 2:
                    delay = 3 if attempt == 0 else 8
                    retry_after = resp.headers.get("Retry-After")
                    if retry_after and retry_after.isdigit():
                        delay = min(max(int(retry_after), 1), 20)
                    logger.warning(
                        "Gemini %s — retry %d/2 after %ss", resp.status_code, attempt + 1, delay
                    )
                    await asyncio.sleep(delay)
                    continue
                if (
                    resp.status_code == 400
                    and "thinking" in resp.text.lower()
                    and "thinkingConfig" in payload["generationConfig"]
                ):
                    payload["generationConfig"].pop("thinkingConfig", None)
                    continue
                break
            assert resp is not None
            if resp.status_code >= 400:
                logger.error(
                    "AI HTTP error: %d %s - body: %s",
                    resp.status_code, resp.reason_phrase, resp.text[:300],
                )
                resp.raise_for_status()
            data = resp.json()
            return self._strip_watermarks(self._extract_text(data))


class MillionSeekProvider(BaseAIProvider):
    """MillionSeek gateway provider (OpenAI-compatible, huge free daily quota).

    Serves ``deepseek-v4.1-flash-free`` and a judge model. Used as the primary
    provider so the OpenRouter 50/day free cap never blocks the bot.
    """

    def __init__(self) -> None:
        super().__init__()
        self._api_base = settings.millionseek_api_base
        self._api_key = settings.millionseek_api_key

    @property
    def api_base(self) -> str:
        return self._api_base

    @property
    def api_key(self) -> str:
        return self._api_key

    async def _before_request(self) -> None:
        # Gentle spacing: one digest can rewrite many items back-to-back.
        await asyncio.sleep(0.4)
