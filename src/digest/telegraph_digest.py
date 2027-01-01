"""Telegraph digest service.

Orchestrates a full digest cycle:

1. Run a fresh news collection cycle (24/7 collection continues regardless).
2. Load all unpublished news created since the last sent digest.
3. Fetch original source content and rewrite every item into a detailed
   Uzbek article via AI (title, summary, commentary, analysis, key facts,
   sentiment, category).
4. Generate a market summary + overall AI summary for the page footer.
5. Publish everything on ONE Telegraph page.
6. Send only the short announcement to the Telegram channel (title, count,
   AI summary, Telegraph link).
7. Mark included news as published and persist the digest record.
"""

import logging
from datetime import date, datetime
from zoneinfo import ZoneInfo

from sqlalchemy.exc import IntegrityError

from src.core.config import settings
from src.core.database import get_session
from src.core.repositories import DigestRepository, NewsRepository
from src.digest import schedule
from src.digest.content_fetcher import ContentFetcher
from src.digest.rewriter import DigestRewriter
from src.digest.telegraph import TelegraphClient, esc
from src.telegram_bot.publisher import Publisher

logger = logging.getLogger(__name__)

_SENTIMENT_EMOJI = {"bullish": "🟢", "bearish": "🔴", "neutral": "⚪️"}


class TelegraphDigestService:
    """Builds and publishes the Telegraph-based digest."""

    def __init__(self, publisher: Publisher) -> None:
        self.publisher = publisher
        self.rewriter = DigestRewriter()
        self.telegraph = TelegraphClient()

    async def generate(self, dry_run: bool = False) -> dict:
        """Run one digest cycle.

        Args:
            dry_run: When True, build everything but do NOT send the channel
                announcement and do NOT mark news as published. Telegraph page
                is still created so the output can be inspected.

        Returns:
            A result dict with keys: news_count, telegraph_url, sent, error.
        """
        try:
            from src.scheduler import jobs as scheduler_jobs

            # All AI-heavy work (collection analysis + rewriting) runs under the
            # shared lock so the 24/7 collection job and this digest never hit
            # the AI provider queue concurrently.
            async with scheduler_jobs.ai_lock:
                # 1. Fresh collection cycle (keeps 24/7 collection going and
                #    ensures the digest window includes the very latest items).
                await scheduler_jobs.collect_news(_lock_held=True)

                # 2. News since last digest
                since, now = await schedule.get_news_since_window()
                news_items = await self._load_news(since)
                if not news_items:
                    logger.info("No new news since %s — digest skipped", since.isoformat())
                    return {"news_count": 0, "telegraph_url": "", "sent": False, "error": None}

                # 3. Fetch original content + rewrite
                rewritten = await self._rewrite_news(news_items)
                if not rewritten:
                    logger.warning("All rewrites produced empty results — digest skipped")
                    return {"news_count": len(news_items), "telegraph_url": "", "sent": False, "error": "empty_rewrite"}

                # 4. Market + overall summary
                footer = await self.rewriter.generate_market_summary(rewritten)

            # 5. Generate cover image (optional — skipped in dry-run mode)
            image_url = None
            if settings.digest_image_enabled:
                try:
                    from src.digest.image_gen import ImageGenerationService

                    img_svc = ImageGenerationService(
                        models=settings.digest_image_model_list,
                        size=settings.digest_image_size,
                    )
                    prompt = self._build_image_prompt(rewritten)
                    logger.info("Generating digest cover image …")
                    image_url = await img_svc.generate(prompt)
                    if image_url:
                        logger.info("Cover image generated: %s", image_url[:80])
                    else:
                        logger.warning("Cover image generation returned None — continuing without image")
                except Exception as e:
                    logger.error("Cover image generation failed: %s", e)

            # 5.1. Build Telegraph page (embed cover image at top if generated)
            page_title = self._page_title(now)
            html_content = self._build_page_html(rewritten, footer)
            if image_url:
                html_content = f'<img src="{image_url}" alt="Digest cover image" />\n' + html_content
            telegraph_url = await self.telegraph.create_page(page_title, html_content)

            if dry_run:
                logger.info("[DRY RUN] Digest ready: %d news, page=%s", len(rewritten), telegraph_url)
                return {"news_count": len(rewritten), "telegraph_url": telegraph_url, "sent": False, "error": None}

            # 6. Channel announcement
            ai_summary = (footer.get("overall_summary") or "").strip()
            market_summary = (footer.get("market_summary") or "").strip()
            outlook = (footer.get("outlook_uz") or "").strip()
            announcement_title = self._announcement_title(now)
            msg_id = await self.publisher.publish_digest_message(
                title=announcement_title,
                news_count=len(rewritten),
                ai_summary=ai_summary,
                telegraph_url=telegraph_url,
                news_titles=[item.get("title_uz") for item in rewritten],
                market_summary=market_summary,
                outlook=outlook,
                items=rewritten,
            )

            # 7. Persist: mark news published, save digest, update last-sent time
            await self._finalize(news_items, rewritten, msg_id, telegraph_url, footer)
            await schedule.set_last_digest_time(now)
            
            # 8. Trigger podcast generation
            try:
                from src.scheduler.jobs import generate_podcast
                await generate_podcast(self.publisher)
            except Exception as e:
                logger.error("Podcast generation trigger failed: %s", e)

            logger.info(
                "Digest complete: %d news published, page=%s, msg_id=%s",
                len(rewritten), telegraph_url, msg_id,
            )
            return {"news_count": len(rewritten), "telegraph_url": telegraph_url, "sent": msg_id is not None, "error": None}

        except Exception as e:
            logger.error("Telegraph digest failed: %s", e, exc_info=True)
            return {"news_count": 0, "telegraph_url": "", "sent": False, "error": str(e)}

    # ── Steps ─────────────────────────────────────────────────

    async def _load_news(self, since: datetime) -> list:
        """Load unpublished news created since `since`, capped by settings."""
        async with get_session() as session:
            repo = NewsRepository(session)
            items = await repo.get_unpublished_since(since, limit=settings.digest_max_items)
        logger.info("Loaded %d news items since %s", len(items), since.isoformat())
        return list(items)

    async def _rewrite_news(self, news_items: list) -> list[dict]:
        """Build digest items — via AI rewrite or from the existing analysis.

        When ``settings.digest_ai_rewrite`` is False the per-item AI call is
        skipped entirely: the Uzbek title/summary/analysis already produced by
        the collection pipeline is reused. That keeps a digest at 1 AI request
        (the market summary) instead of 1 request per news item.
        """
        ai_rewrite = bool(settings.digest_ai_rewrite)
        fetcher = ContentFetcher()
        try:
            # Full article text is only needed when the AI rewrites the item.
            source_contents = await fetcher.fetch_all_sources(news_items) if ai_rewrite else {}

            # Prefer images captured from RSS (media:content / enclosure);
            # fall back to extracting og:image from the article page.
            images: dict[int, str] = {}
            missing_img = []
            for item in news_items:
                rss_img = (getattr(item, "image_url", None) or "").strip()
                if rss_img.startswith("http"):
                    images[item.id] = rss_img
                else:
                    missing_img.append(item)
            if missing_img and ai_rewrite:
                try:
                    images.update(await fetcher.fetch_all_images(missing_img))
                except Exception as e:
                    logger.warning("Image extraction failed (continuing without): %s", e)

            rewrite_items = []
            for item in news_items:
                content = source_contents.get(item.id, "") or (item.summary or item.analysis or "")
                if not content and item.title:
                    content = item.title
                published_at = item.created_at.strftime("%d.%m.%Y %H:%M") if getattr(item, "created_at", None) else ""
                rewrite_items.append({
                    "title": item.title,
                    "content": content,
                    "source_url": item.source_url or "",
                    "source_name": item.source_name or "",
                    "published_at": published_at,
                    "importance": item.importance_score,
                    "image_url": images.get(item.id, ""),
                    "fallback": {
                        "title_uz": item.title,
                        "summary_uz": item.summary or item.title,
                        "analysis_uz": item.analysis or "",
                        "sentiment": item.sentiment or "neutral",
                        "tags": item.tags or "",
                    },
                })

            if not ai_rewrite:
                logger.info(
                    "AI rewrite disabled — reusing stored analysis for %d items",
                    len(rewrite_items),
                )
                return self.rewriter.reuse_analysis(rewrite_items)

            return await self.rewriter.rewrite_many(rewrite_items)
        finally:
            await fetcher.close()

    async def _finalize(
        self,
        news_items: list,
        rewritten: list[dict],
        msg_id: int | None,
        telegraph_url: str,
        footer: dict,
    ) -> None:
        """Mark news as published, save the digest record."""
        published_ids = [getattr(n, "id", None) for n in news_items[: len(rewritten)] if getattr(n, "id", None)]

        async with get_session() as session:
            news_repo = NewsRepository(session)
            for news_id in published_ids:
                await news_repo.update(news_id, is_published=True, channel_message_id=msg_id)

            digest_repo = DigestRepository(session)
            today = date.today()
            existing = await digest_repo.get_by_date(today)
            ai_summary = (footer.get("overall_summary") or "").strip()
            most_bullish = next((i["title_uz"] for i in rewritten if i.get("sentiment") == "bullish"), "")
            most_bearish = next((i["title_uz"] for i in rewritten if i.get("sentiment") == "bearish"), "")

            digest_fields = dict(
                news_count=len(rewritten),
                ai_summary=ai_summary,
                most_bullish=most_bullish,
                most_bearish=most_bearish,
                is_published=True,
                channel_message_id=str(msg_id) if msg_id else None,
                telegraph_url=telegraph_url,
            )

            if existing:
                await digest_repo.update(existing.id, **digest_fields)
            else:
                try:
                    await digest_repo.create(digest_date=today, full_text="", **digest_fields)
                except IntegrityError:
                    # A concurrent digest cycle created the record after our
                    # get_by_date check — update it instead of failing.
                    logger.warning("Digest record for %s already exists (race) — updating", today)
                    existing = await digest_repo.get_by_date(today)
                    if existing:
                        await digest_repo.update(existing.id, **digest_fields)
            logger.info("Marked %d news as published; digest record saved", len(published_ids))

    # ── Formatting ────────────────────────────────────────────

    @staticmethod
    def _localize(now: datetime) -> datetime:
        """Convert a UTC datetime to the configured digest timezone."""
        try:
            return now.astimezone(ZoneInfo(settings.digest_timezone))
        except Exception:
            return now.astimezone()

    @staticmethod
    def _page_title(now: datetime) -> str:
        local = TelegraphDigestService._localize(now)
        return f"Kripto Bozor Digesti — {local.strftime('%d.%m.%Y %H:%M')}"

    @staticmethod
    def _announcement_title(now: datetime) -> str:
        local = TelegraphDigestService._localize(now)
        return (
            "📰 <b>Kripto Bozor Digesti</b>\n"
            f"📅 <b>{local.strftime('%d.%m.%Y | %H:%M')}</b>"
        )

    @staticmethod
    def _build_image_prompt(items: list[dict]) -> str:
        """Build an English image-generation prompt from the top news items.

        Maps crypto/finance entities mentioned in the rewritten items to visual
        concepts that DashScope image models understand well.
        """
        # Top items by importance
        top = sorted(items, key=lambda x: x.get("importance", 0), reverse=True)[:5]

        # Uzbek → English visual concept mapping
        VISUAL_MAP = {
            "bitcoin": "Bitcoin BTC golden coin logo symbol",
            "btc": "Bitcoin BTC golden coin logo symbol",
            "ethereum": "Ethereum ETH silver blue diamond logo symbol",
            "eth": "Ethereum ETH silver blue diamond logo symbol",
            "solana": "Solana SOL purple swirl logo symbol",
            "sol": "Solana SOL purple swirl logo symbol",
            "tether": "Tether USDT yellow circle logo symbol",
            "usdt": "Tether USDT yellow circle logo symbol",
            "usd": "US Dollar green banknote",
            "dollar": "US Dollar green banknote",
            "neft": "crude oil black barrels",
            "oil": "crude oil black barrels",
            "oltin": "gold bars shining",
            "gold": "gold bars shining",
            "rupiya": "Indian Rupee currency symbol",
            "rupee": "Indian Rupee currency symbol",
            "hissadorlik": "stock market candlestick chart",
            "stock": "stock market candlestick chart",
            "bozor": "financial market trading screens",
            "market": "financial market trading screens",
            "crypto": "cryptocurrency blockchain network nodes",
            "token": "digital token floating in space",
            "defi": "DeFi decentralized finance smart contract code",
            "nft": "NFT digital art frame",
            "mining": "cryptocurrency mining rig with GPUs",
            "regulation": "government building with scales of justice",
            "price": "upward trending financial price chart arrow",
            "kurs": "currency exchange rate board",
            "foiz": "percentage interest rate symbol",
            "investitsiya": "investment portfolio growth chart",
            "invest": "investment portfolio growth chart",
        }

        keywords = []
        seen = set()

        for item in top:
            title_lower = item.get("title_uz", "").lower()
            category = item.get("category", "").lower().strip()

            for search_term, visual_desc in VISUAL_MAP.items():
                if search_term in title_lower or search_term in category:
                    if visual_desc not in seen:
                        seen.add(visual_desc)
                        keywords.append(visual_desc)
                    break

            # Generic category fallback
            cat = item.get("category", "").strip()
            if cat and cat not in ("Kripto", "Crypto") and cat.lower() not in seen:
                seen.add(cat.lower())
                keywords.append(cat)

        if not keywords:
            keywords = ["cryptocurrency blockchain network nodes"]

        topic_str = ", ".join(keywords[:4])

        return (
            f"Professional crypto finance news cover image, {topic_str}, "
            "dark gradient background, glowing neon accents, modern digital illustration, "
            "sleek financial dashboard aesthetic, high contrast, cinematic lighting, 4k"
        )

    @staticmethod
    def _md_bold_html(text: str) -> str:
        """Escape HTML but convert **bold** markers to <b> tags."""
        import re

        escaped = esc(text or "")
        return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)

    def _build_page_html(self, items: list[dict], footer: dict) -> str:
        """Build the full Telegraph page HTML (all news + market/footer summary)."""
        parts: list[str] = []
        parts.append("<p>Quyidagi sahifada oxirgi digestdan beri to'plangan barcha yangiliklar — AI tomonidan o'zbek tilida qayta yozilgan holda keltirilgan.</p>")

        for idx, item in enumerate(items, start=1):
            emoji = _SENTIMENT_EMOJI.get(item.get("sentiment", "neutral"), "⚪️")
            image_url = (item.get("image_url") or "").strip()
            parts.append(f"<h3>{idx}. {esc(item.get('title_uz'))}</h3>")
            if image_url.startswith("http"):
                parts.append(f'<img src="{esc(image_url)}" alt="{esc(item.get("title_uz"))}"/>')
            parts.append(f"<p><b>📋 Xulosa:</b> {esc(item.get('summary_uz'))}</p>")
            if item.get("commentary_uz"):
                parts.append(f"<p><b>📝 Batafsil sharh:</b> {esc(item.get('commentary_uz'))}</p>")
            if item.get("analysis_uz"):
                parts.append(f"<p><b>🤖 AI tahlili:</b> {esc(item.get('analysis_uz'))}</p>")

            facts = item.get("key_facts") or []
            if facts:
                parts.append("<p><b>📌 Muhim faktlar:</b></p>")
                parts.append("<ul>")
                for f in facts:
                    parts.append(f"<li>{esc(f)}</li>")
                parts.append("</ul>")

            meta = []
            meta.append(f"<b>📊 Bozorga ta'siri:</b> {emoji} {esc(item.get('sentiment', 'neutral').capitalize())}")
            if item.get("category"):
                meta.append(f"<b>🏷 Kategoriya:</b> {esc(item.get('category'))}")
            if item.get("published_at"):
                meta.append(f"<b>🕐 E'lon qilingan:</b> {esc(item.get('published_at'))}")
            parts.append(f"<p>{' • '.join(meta)}</p>")

            source = item.get("source_url") or ""
            if source:
                name = esc(item.get("source_name") or "Manba")
                parts.append(f'<p><b>🔗 Manba:</b> <a href="{esc(source)}">{name}</a></p>')

            parts.append("<p>──────</p>")

        # Footer: market summary + overall AI summary + outlook
        market_summary = (footer.get("market_summary") or "").strip()
        overall_summary = (footer.get("overall_summary") or "").strip()
        outlook = (footer.get("outlook_uz") or "").strip()

        parts.append("<h2>📊 Bozor xulosasi</h2>")
        if market_summary:
            parts.append(f"<p>{self._md_bold_html(market_summary)}</p>")
        else:
            parts.append("<p>Bozor xulosasi mavjud emas.</p>")

        parts.append("<h2>🤖 Umumiy AI xulosa</h2>")
        if overall_summary:
            parts.append(f"<p>{self._md_bold_html(overall_summary)}</p>")
        else:
            parts.append("<p>Umumiy xulosa mavjud emas.</p>")

        parts.append("<h2>🔎 Kelgusi kunlarda nazar</h2>")
        if outlook:
            parts.append(f"<p>{self._md_bold_html(outlook)}</p>")
        else:
            parts.append("<p>Kelgusi kunlarga tahlil mavjud emas.</p>")

        parts.append("<p><i>Ushbu digest AI tomonidan avtomatik tayyorlandi va investitsiya tavsiyasi emas.</i></p>")
        return "\n".join(parts)
