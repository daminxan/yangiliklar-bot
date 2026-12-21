"""Translation utilities for AI responses."""

import logging
import re

from src.ai_service import model_health
from src.ai_service.prompt_loader import load_prompt
from src.ai_service.summarizer import (
    DashScopeProvider,
    GeminiProvider,
    GroqProvider,
    MillionSeekProvider,
    MistralProvider,
    OmniRouteProvider,
    OpenRouterProvider,
)
from src.core.config import settings

logger = logging.getLogger(__name__)

# Keeps the trailing punctuation with the sentence when splitting.
_SENTENCE_RE = re.compile(r"(?<=[.!?…])\s+")


class TranslationService:
    """Handles translation of AI responses to Uzbek — uses the configured AI provider.

    The provider and model chain mirrors the analysis chain: primary → backup →
    any other provider that has valid credentials (e.g. DashScope when OpenRouter
    is rate-limited). Each provider tries its model(s) in turn, so a single
    dead/rate-limited model or key can never silently break translations again.
    """

    def __init__(self):
        # Order of preference: configured primary → configured backup → any
        # other provider with valid credentials. Providers without a key are
        # skipped, and duplicates are collapsed.
        names = [settings.effective_provider]
        # Fast free-tier providers first (whichever is not the primary).
        for candidate in ("gemini", "groq"):
            if candidate not in names:
                names.append(candidate)
        if settings.ai_backup_provider and settings.ai_backup_provider not in names:
            names.append(settings.ai_backup_provider)
        for candidate in ("openrouter", "dashscope", "millionseek"):
            if candidate not in names:
                names.append(candidate)
        # OmniRoute is self-hosted with optional auth — only auto-add it when
        # explicitly keyed, so a dead/unconfigured router never adds latency.
        if settings.omniroute_api_key and "omniroute" not in names:
            names.append("omniroute")
        # Mistral is the last-resort translator when the free quotas run out.
        if settings.mistral_api_key and "mistral" not in names:
            names.append("mistral")

        self.providers: list = []
        for name in names:
            provider = self._build_provider(name)
            if provider and all(type(p) is not type(provider) for p in self.providers):
                self.providers.append(provider)

    @staticmethod
    def _build_provider(provider_name: str):
        """Instantiate a provider by name, or None when it lacks credentials."""
        if provider_name == "openrouter":
            if not settings.openrouter_api_key:
                return None
            return OpenRouterProvider()
        if provider_name == "omniroute":
            return OmniRouteProvider()
        if provider_name == "dashscope":
            if not settings.dashscope_api_key:
                return None
            return DashScopeProvider()
        if provider_name == "mistral":
            if not settings.mistral_api_key:
                return None
            return MistralProvider()
        if provider_name == "millionseek":
            if not settings.millionseek_api_key:
                return None
            return MillionSeekProvider()
        if provider_name == "groq":
            if not settings.groq_api_key:
                return None
            return GroqProvider()
        if provider_name == "gemini":
            if not settings.gemini_api_key:
                return None
            return GeminiProvider()
        return None

    @staticmethod
    def _models_for(provider) -> list[str]:
        """Return the model(s) to try for a given provider.

        DashScope walks the full configured rotation (configured backup model
        first, when set) so translation shares the same resilience as analysis.
        """
        if isinstance(provider, DashScopeProvider):
            chain: list[str] = []
            backup = (settings.ai_model_backup or "").strip()
            # Only prepend the backup model when it is a DashScope-style slug:
            # OpenRouter slugs ("vendor/model:free") would 404 on MaaS.
            if backup and "/" not in backup:
                chain.append(backup)
            for m in settings.effective_model_list:
                if "/" in m:
                    continue
                if m and m not in chain:
                    chain.append(m)
            return chain or ["qwen-plus"]
        if isinstance(provider, OmniRouteProvider):
            return [settings.ai_model_backup or settings.ai_model]
        if isinstance(provider, MistralProvider):
            models = [m.strip() for m in (settings.mistral_models or "").split(",") if m.strip()]
            return models or ["mistral-small-latest"]
        if isinstance(provider, MillionSeekProvider):
            models = [m.strip() for m in (settings.millionseek_models or "").split(",") if m.strip()]
            return models or ["deepseek-v4.1-flash-free"]
        if isinstance(provider, GroqProvider):
            models = [m.strip() for m in (settings.groq_models or "").split(",") if m.strip()]
            return models or ["openai/gpt-oss-120b"]
        if isinstance(provider, GeminiProvider):
            models = [m.strip() for m in (settings.gemini_models or "").split(",") if m.strip()]
            return models or ["gemini-3.1-flash-lite"]
        if isinstance(provider, OpenRouterProvider):
            # OpenRouter only accepts "vendor/model" slugs, so build its chain
            # from the dedicated free-model list (plus the backup model).
            chain = []
            candidates = [settings.ai_model_backup]
            candidates += [m.strip() for m in (settings.openrouter_free_models or "").split(",")]
            candidates += settings.effective_model_list
            for m in candidates:
                if m and "/" in m and m not in chain:
                    chain.append(m)
            return chain or [settings.ai_model]
        return settings.effective_model_list or [settings.ai_model]

    # Chars per request chunk (~600 tokens). Small enough that the translated
    # output always fits inside a modest max_tokens budget, big enough to keep
    # the number of API calls low.
    _CHUNK_CHARS = 2500

    async def translate_to_uzbek(self, text: str, prompt_name: str = "translate") -> str:
        """Translate text from any language to Uzbek using AI.

        Long texts are split into sentence-boundary chunks and each chunk is
        translated separately, so articles of any length come back complete
        instead of being cut off by the model's token limit. Falls back across
        the configured providers and models per chunk.
        """
        if not text.strip():
            return text

        system = "Siz professional tarjimon. Barcha tarjimalar o'zbek tilida (Lotin alifbosi) bo'lishi shart."
        chunks = self._split_chunks(text)

        if len(chunks) == 1:
            result = await self._translate_chunk(chunks[0], system, prompt_name)
            return result if result is not None else text

        parts: list[str] = []
        for n, chunk in enumerate(chunks, 1):
            logger.info("Translating chunk %d/%d (%d chars)", n, len(chunks), len(chunk))
            result = await self._translate_chunk(chunk, system, prompt_name)
            if result is None:
                # Keep the original chunk so the final text stays complete
                # rather than silently losing content.
                logger.error("Chunk %d/%d failed on all providers — keeping original", n, len(chunks))
                parts.append(chunk)
            else:
                parts.append(result)
        return "\n\n".join(parts)

    async def _translate_chunk(self, text: str, system: str, prompt_name: str = "translate") -> str | None:
        """Translate one chunk via the provider chain. None when all fail."""
        # Use replace() instead of .format() so translated text containing
        # braces (e.g. JSON, code) never crashes the prompt builder.
        prompt = load_prompt(prompt_name).replace("{text}", text)

        # Scale the output budget with the source length (~4 chars/token plus
        # headroom). Without this the provider default of 1024 tokens truncates
        # long chunks mid-sentence.
        max_tokens = min(4000, max(1024, len(text)))

        for i, provider in enumerate(self.providers):
            for model in self._models_for(provider):
                try:
                    provider.model = model
                    translated = await provider.generate(
                        prompt, system=system, max_tokens=max_tokens,
                        temperature=0.2,
                    )
                    result = translated.strip()
                    if result:
                        model_health.record_success(model)
                        return result
                except Exception as e:
                    model_health.record_error(model, str(e))
                    logger.warning(
                        "Translation provider %d/%d (%s, model %s) failed: %s",
                        i + 1, len(self.providers), type(provider).__name__, model, e,
                    )

        logger.error("All translation providers failed for text: %s", text[:80])
        return None

    @classmethod
    def _split_chunks(cls, text: str) -> list[str]:
        """Split text into <=_CHUNK_CHARS pieces at paragraph/sentence borders."""
        if len(text) <= cls._CHUNK_CHARS:
            return [text]

        chunks: list[str] = []
        current = ""
        # Prefer paragraph boundaries, then sentences, then hard splits.
        for piece in text.split("\n"):
            while len(piece) > cls._CHUNK_CHARS:
                piece = piece.strip()
                sentences = _SENTENCE_RE.split(piece)
                buf = ""
                for s in sentences:
                    if buf and len(buf) + len(s) + 1 > cls._CHUNK_CHARS:
                        chunks.append(buf.strip())
                        buf = ""
                    while len(s) > cls._CHUNK_CHARS:
                        # Single monster sentence — hard split mid-sentence.
                        head, s = s[:cls._CHUNK_CHARS], s[cls._CHUNK_CHARS:]
                        if buf:
                            chunks.append(buf.strip())
                            buf = ""
                        chunks.append(head)
                    buf += (" " if buf else "") + s
                piece = buf

            candidate = f"{current}\n{piece}".strip() if current else piece.strip()
            if len(candidate) > cls._CHUNK_CHARS and current:
                chunks.append(current)
                current = piece.strip()
            else:
                current = candidate
        if current.strip():
            chunks.append(current.strip())
        return [c for c in chunks if c]

    async def warmup_check(self) -> bool:
        """Health check — verifies at least one provider can translate."""
        test = "test"
        result = await self.translate_to_uzbek(test)
        return result.lower() != "test"
