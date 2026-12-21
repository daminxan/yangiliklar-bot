"""Application configuration — loaded from .env via pydantic-settings."""

from functools import cached_property
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings

# Built-in DashScope model rotation. Used as the effective rotation when the
# configured AI_MODELS is still a legacy dead OpenRouter free-tier list but a
# DashScope API key is available (self-healing for stale Railway variables).
DEFAULT_ROTATION_MODELS = (
    "qwen3.5-122b-a10b,qwen3.7-plus,qwen3-vl-235b-a22b-thinking,qwen3-vl-32b-thinking,"
    "qwen-plus-2025-07-28,qwen3-max,qwen3.5-plus-2026-02-15,qwen-max,"
    "qwen3-vl-30b-a3b-thinking,qwen3-235b-a22b-thinking-2507,qwen3.7-max-2026-06-08,"
    "qwen3.7-max-preview,qwen3.6-max-preview,qwen3-32b,deepseek-v4-pro-0813,"
    "qwen3.5-397b-a17b,qwen3-vl-plus-2025-09-23,qwen-vl-plus,qwen3.8-27b,"
    "qwen3.7-flash-2026-07-15,qwen3-vl-32b-instruct,qwen3.5-35b-a3b,"
    "qwen3-30b-a3b-thinking-2507,qwen3-coder-plus-2025-09-23,qwen-plus-latest,"
    "qwen3-max-2026-01-23,qwen3-vl-8b-thinking,qwen3-coder-plus,qwen-plus-2025-09-11,"
    "qwen3-vl-flash-2026-01-22,deepseek-v4-flash-0731,qwen3-max-preview,"
    "qwen3-vl-flash-2025-10-15,qwen3.5-flash-2026-02-23,qwen-vl-max,"
    "qwen3.7-max-2026-05-20,qwen3-vl-30b-a3b-instruct,qwen3.7-plus-2026-05-26,"
    "qwen3.8-2.4t-a95b,qwen3-coder-30b-a3b-instruct,qwen3-vl-235b-a22b-instruct,"
    "qwen3-8b,qwen3.6-27b,qwen3-235b-a22b,kimi-k3,qwen3.6-flash-2026-04-16,"
    "qwen3-coder-flash,qwen3-vl-plus,qwen3-next-80b-a3b-thinking,qwen3.5-27b,"
    "qwen3.7-max-2026-05-17,qwen3-30b-a3b,qwen3-vl-flash,qwen3-14b,"
    "qwen3-vl-8b-instruct,qwen3-max-2025-09-23,qwen3-vl-plus-2025-12-19,"
    "qwen-plus-2025-04-28,qwen3-30b-a3b-instruct-2507,qwen3.5-plus,qwen-flash,"
    "qwen3.7-flash,qwen-flash-2025-07-28,qwen3.6-35b-a3b,qwen-plus-2025-07-14,"
    "qwen3-235b-a22b-instruct-2507,qwq-plus,qwen3.6-plus-2026-04-02,"
    "qwen3-coder-plus-2025-07-22,qwen3.5-plus-2026-04-20,qwen3.8-max,qwen3.6-plus,"
    "qwen3.6-flash,qwen3.5-flash,deepseek-v4-pro,deepseek-v4-flash,qwen3-coder-next,"
    "kimi-k2.7-code,glm-5.2,glm-5.1,qwen3-next-80b-a3b-instruct,"
    "qwen3-coder-480b-a35b-instruct,qwen-plus,qwen-turbo,"
    "qwen3-coder-flash-2025-07-28,deepseek-v3.2,"
    "qwen-mt-plus,qwen-mt-turbo,qwen-mt-flash,qwen-mt-lite,"
    "qwen-vl-ocr,qwen-vl-ocr-2025-11-20,qvq-max,wan2.2-kf2v-flash,"
    "qwen-plus-character,qwen-flash-character"
)


class Settings(BaseSettings):
    """All application settings from environment variables."""

    # Telegram
    telegram_bot_token: str = Field(..., description="Telegram Bot token")
    telegram_channel_id: str = Field(..., description="Target channel ID")
    telegram_channel_username: str = Field("", description="Target channel username (without @)")
    admin_ids: str = Field("6194170580,240229643", description="Comma-separated admin IDs")
    admin_password: str = Field("", description="Password for admin panel access")

    # Database
    db_type: str = Field("sqlite", description="postgres or sqlite")
    database_url: str = Field(
        "sqlite+aiosqlite:///./cnbot.db",
        description="Async SQLAlchemy URL",
    )

    @field_validator("database_url", mode="before")
    @classmethod
    def _normalize_database_url(cls, v):
        """Accept plain postgres:// URLs from Neon, Render, Railway, Heroku.

        The async engine needs the explicit ``postgresql+asyncpg://`` scheme,
        asyncpg speaks ``ssl=`` (not libpq's ``sslmode=``) and does not know
        ``channel_binding`` — so any raw provider string must be adapted
        instead of requiring hand-editing before paste.
        """
        if not isinstance(v, str):
            return v
        v = v.strip().strip('"').strip("'")
        if v.startswith("postgres://"):
            v = "postgresql+asyncpg://" + v[len("postgres://"):]
        elif v.startswith("postgresql://"):
            v = "postgresql+asyncpg://" + v[len("postgresql://"):]
        if v.startswith("postgresql+asyncpg://"):
            from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

            parts = urlsplit(v)
            query = [
                ("ssl" if k == "sslmode" else k, val)
                for k, val in parse_qsl(parts.query, keep_blank_values=True)
                if k != "channel_binding"
            ]
            v = urlunsplit(parts._replace(query=urlencode(query)))
        return v

    # Redis
    redis_url: str = Field("redis://localhost:6379/0", description="Redis URL")

    # AI
    ai_provider: str = Field("dashscope", description="Primary AI provider name")
    ai_model: str = Field("qwen-plus", description="AI model name (default, used when no rotation)")
    ai_models: str = Field(DEFAULT_ROTATION_MODELS, description="Comma-separated models for rotation (e.g. qwen3.5-122b-a10b,qwen-plus,qwen-turbo)")
    ai_rotate_every: int = Field(5, description="Rotate AI model every N processed items (0 = no rotation)")
    ai_model_daily_limit: int = Field(50, description="Strict daily request limit per AI model (0 = unlimited)")
    ai_daily_limit_enabled: bool = Field(True, description="Enforce strict per-model daily request limits via Redis")
    dashscope_api_key: str = Field("", description="DashScope API key")
    dashscope_api_base: str = Field(
        "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        description="DashScope API base URL (international endpoint)",
    )

    # OpenRouter
    openrouter_api_key: str = Field("", description="OpenRouter API key")
    openrouter_api_keys: str = Field(
        "",
        description="Extra comma-separated OpenRouter keys for round-robin rotation",
    )
    openrouter_api_base: str = Field(
        "https://openrouter.ai/api/v1",
        description="OpenRouter API base URL",
    )
    openrouter_free_models: str = Field(
        "openrouter/auto,nvidia/nemotron-3-nano-30b-a3b:free",
        description="Comma-separated list of free models",
    )

    # Groq (OpenAI-compatible, fast free tier)
    groq_api_key: str = Field("", description="Groq API key (empty = disabled)")
    groq_api_base: str = Field(
        "https://api.groq.com/openai/v1",
        description="Groq API base URL",
    )
    groq_models: str = Field(
        "openai/gpt-oss-120b,qwen/qwen3.8-27b",
        description="Comma-separated Groq chat models",
    )

    # Google Gemini (native generateContent API, free tier)
    gemini_api_key: str = Field("", description="Google Gemini API key (empty = disabled)")
    gemini_api_base: str = Field(
        "https://generativelanguage.googleapis.com/v1beta",
        description="Gemini API base URL",
    )
    gemini_models: str = Field(
        "gemini-3.1-flash-lite,gemini-3.8-flash",
        description="Comma-separated Gemini models",
    )

    # Mistral La Plateforme (OpenAI-compatible, free "Experiment" tier)
    mistral_api_key: str = Field("", description="Mistral API key (empty = disabled)")
    mistral_api_base: str = Field(
        "https://api.mistral.ai/v1",
        description="Mistral API base URL",
    )
    mistral_models: str = Field(
        "mistral-small-latest,ministral-8b-latest",
        description="Comma-separated Mistral models for the fallback chain",
    )

    # MillionSeek (OpenAI-compatible gateway, huge free daily quota)
    millionseek_api_key: str = Field("", description="MillionSeek API key (empty = disabled)")
    millionseek_api_base: str = Field(
        "https://100milionseek.top/v1",
        description="MillionSeek API base URL",
    )
    millionseek_models: str = Field(
        "deepseek-v4.1-flash-free",
        description="Comma-separated MillionSeek chat models (``jev-*`` is a judge model, not chat)",
    )

    # OmniRoute (self-hosted OpenAI-compatible LLM router on Railway)
    omniroute_api_base: str = Field(
        "https://omniroute-production-8602.up.railway.app/v1",
        description="OmniRoute API base URL (OpenAI-compatible)",
    )
    omniroute_api_key: str = Field("", description="OmniRoute API key (empty = no auth needed)")

    ai_backup_provider: str = Field("", description="Backup AI provider name")
    ai_backup_api_key: str = Field("", description="Backup AI API key")
    ai_model_backup: str = Field("qwen-plus", description="Model used by the backup provider (e.g. omniroute model)")
    fix_digest_url: str = Field("", description="Explicit telegra.ph URL for the FIX_DIGEST one-off retranslate")

    # Translation
    enable_translation: bool = Field(True, description="Enable translation to target language")
    target_language: str = Field("uz", description="Target language code (uz, ru, en)")

    # RSS
    rss_sources: str = Field(
        "https://www.coindesk.com/arc/outboundfeeds/rss/,https://cointelegraph.com/rss",
        description="Comma-separated RSS feed URLs",
    )

    # External APIs
    coingecko_api_key: str = Field("", description="CoinGecko API key")
    cryptopanic_api_key: str = Field("", description="CryptoPanic API key")

    # Scheduler
    news_check_interval: int = Field(300, description="Seconds between news checks")
    live_price_interval: int = Field(60, description="Seconds between live price updates (default 60)")
    publish_mode: str = Field(
        "digest",
        description="Publishing mode: 'digest' = accumulate and send 4x/day Telegraph digests, 'instant' = publish each news immediately",
    )
    digest_hour: int = Field(0, description="Hour for daily digest (legacy single-time setting)")
    digest_minute: int = Field(0, description="Minute for daily digest (legacy single-time setting)")
    digest_timezone: str = Field("Asia/Tashkent", description="Timezone for digest")
    digest_schedule_times: str = Field(
        "08:00,12:00,18:00,22:00",
        description="Comma-separated digest send times in HH:MM (24h), e.g. 08:00,12:00,18:00,22:00",
    )

    # Economic calendar (weekly channel post)
    economic_calendar_enabled: bool = Field(True, description="Enable the weekly economic calendar post")
    calendar_post_day: str = Field("sunday", description="Weekday name for the weekly calendar post (e.g. sunday)")
    calendar_post_time: str = Field("20:00", description="Time HH:MM for the weekly calendar post")
    calendar_min_impact: str = Field("Medium", description="Minimum event impact to include: Low, Medium or High")
    calendar_api_url: str = Field(
        "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
        description="Economic calendar JSON source URL (ForexFactory weekly feed)",
    )

    # Weekly top token unlocks (channel post, after the economic calendar)
    token_unlocks_enabled: bool = Field(True, description="Enable the weekly top token unlocks post")
    unlocks_post_day: str = Field("sunday", description="Weekday name for the weekly unlocks post (e.g. sunday)")
    unlocks_post_time: str = Field("20:15", description="Time HH:MM for the weekly unlocks post")
    unlocks_top_n: int = Field(10, description="Number of biggest unlocks to list")
    unlocks_max_pages: int = Field(6, description="Max listing pages to fetch (100 items per page)")
    unlocks_api_url: str = Field(
        "https://api.coinmarketcap.com/data-api/v3/token-unlock/listing",
        description="CoinMarketCap data-api token unlock listing URL",
    )

    # Telegraph (digest pages)
    telegraph_api_base: str = Field("https://api.telegra.ph", description="Telegraph API base URL")
    telegraph_short_name: str = Field("CryptoNews", description="Telegraph account short name")
    telegraph_author_name: str = Field("cripto7yangilik", description="Telegraph page author name")
    telegraph_author_url: str = Field("https://t.me/cripto7yangilik", description="Telegraph page author URL (optional)")
    digest_max_items: int = Field(12, description="Max news items included in one Telegraph digest page")
    digest_ai_rewrite: bool = Field(
        True,
        description=(
            "True = each digest item is rewritten by AI (detailed, costs 1 AI request per item). "
            "False = reuse the Uzbek analysis already produced during collection (1 AI request per digest)"
        ),
    )

    # Telegram Client (Telethon) — for reading channel posts in digest
    telegram_api_id: int = Field(0, description="Telegram API ID from my.telegram.org")
    telegram_api_hash: str = Field("", description="Telegram API hash from my.telegram.org")
    telegram_session_name: str = Field("digest_session", description="Telethon session file name")
    telegram_session_string: str = Field("", description="Telethon StringSession for Railway deployment (no file needed)")
    digest_source_channels: str = Field("", description="Comma-separated Telegram channel usernames/IDs to read for digest")

    # Digest cover images
    digest_image_enabled: bool = Field(True, description="Enable auto-generating cover images for digest announcements")
    digest_image_models: str = Field(
        "qwen-image,wan2.2-t2i-plus,wan2.2-t2i-flash",
        description="Comma-separated DashScope image models for fallback chain",
    )
    digest_image_size: str = Field("1024*1024", description="Image size (e.g. 1024*1024)")

    @cached_property
    def digest_image_model_list(self) -> List[str]:
        """Parse comma-separated image models into a list."""
        return [m.strip() for m in self.digest_image_models.split(",") if m.strip()]

    # General
    log_level: str = Field("INFO", description="Logging level")
    request_timeout: int = Field(30, description="HTTP request timeout in seconds")
    importance_threshold: int = Field(50, description="Minimum importance score to publish")
    max_news_per_run: int = Field(20, description="Max news items per collection run")

    @cached_property
    def digest_schedule_list(self) -> List[str]:
        """Parse digest schedule times into a sorted list of 'HH:MM' strings."""
        times = [t.strip() for t in self.digest_schedule_times.split(",") if t.strip()]
        valid = [t for t in times if len(t.split(":")) == 2 and t.split(":")[0].isdigit() and t.split(":")[1].isdigit()]
        if not valid:
            return ["08:00", "12:00", "18:00", "22:00"]
        return sorted(valid)

    @cached_property
    def admin_id_list(self) -> List[int]:
        """Parse comma-separated admin IDs into a list of integers."""
        return [int(sid.strip()) for sid in self.admin_ids.split(",") if sid.strip()]

    @cached_property
    def rss_source_list(self) -> List[str]:
        """Parse comma-separated RSS URLs into a list."""
        return [url.strip() for url in self.rss_sources.split(",") if url.strip()]

    @cached_property
    def ai_models_list(self) -> List[str]:
        """Parse comma-separated AI models for rotation."""
        models = [m.strip() for m in self.ai_models.split(",") if m.strip()]
        return models if models else [self.ai_model]

    @cached_property
    def _rotation_shape(self) -> tuple[bool, bool]:
        """(legacy_free, foreign_slugs) shape flags of the configured rotation.

        legacy_free — every slug looks like ``vendor/model:free`` (dead OpenRouter
        free-tier list). foreign_slugs — no slug contains ``/`` at all, meaning
        they cannot be OpenRouter models (DashScope-style slugs).
        """
        models = self.ai_models_list
        if not models:
            return False, False
        legacy = all("/" in m and ":free" in m for m in models)
        foreign = all("/" not in m for m in models)
        return legacy, foreign

    @cached_property
    def effective_provider(self) -> str:
        """Provider actually usable with the current credentials.

        When OpenRouter is configured but its rotation is a dead legacy free-tier
        list, or consists of non-OpenRouter slugs, or the key is missing — fall
        back to DashScope whenever a DashScope key exists, so a stale env var
        can't keep the bot on a broken provider.
        """
        if self.ai_provider == "openrouter":
            legacy, foreign = self._rotation_shape
            incompatible = legacy or foreign or not self.openrouter_api_key
            if incompatible and self.dashscope_api_key:
                return "dashscope"
        if self.ai_provider == "millionseek" and not self.millionseek_api_key:
            # Key missing — fall back so a stale env var can't break the bot
            if self.groq_api_key:
                return "groq"
            if self.gemini_api_key:
                return "gemini"
            if self.openrouter_api_key:
                return "openrouter"
            if self.dashscope_api_key:
                return "dashscope"
        if self.ai_provider == "groq" and not self.groq_api_key:
            if self.gemini_api_key:
                return "gemini"
            if self.openrouter_api_key:
                return "openrouter"
            if self.dashscope_api_key:
                return "dashscope"
        if self.ai_provider == "gemini" and not self.gemini_api_key:
            if self.groq_api_key:
                return "groq"
            if self.openrouter_api_key:
                return "openrouter"
            if self.dashscope_api_key:
                return "dashscope"
        return self.ai_provider

    @cached_property
    def effective_model_list(self) -> List[str]:
        """Model rotation that matches :attr:`effective_provider`.

        Keeps the configured slugs when they are already DashScope-shaped;
        swaps in the built-in DashScope rotation only for dead legacy lists.
        """
        if self.effective_provider == "millionseek":
            models = [m.strip() for m in (self.millionseek_models or "").split(",") if m.strip()]
            return models or ["deepseek-v4.1-flash-free"]
        if self.effective_provider == "groq":
            models = [m.strip() for m in (self.groq_models or "").split(",") if m.strip()]
            return models or ["openai/gpt-oss-120b"]
        if self.effective_provider == "gemini":
            models = [m.strip() for m in (self.gemini_models or "").split(",") if m.strip()]
            return models or ["gemini-3.1-flash-lite"]
        if self.effective_provider == "dashscope" and self.ai_provider != "dashscope":
            legacy, _ = self._rotation_shape
            models = self.ai_models_list
            if models and not legacy:
                return models
            return [m.strip() for m in DEFAULT_ROTATION_MODELS.split(",") if m.strip()]
        return self.ai_models_list

    @property
    def is_postgres(self) -> bool:
        return self.db_type == "postgres"

    @property
    def is_sqlite(self) -> bool:
        return self.db_type == "sqlite"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


# Singleton instance
settings = Settings()
