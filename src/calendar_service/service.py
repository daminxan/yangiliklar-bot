"""Weekly economic calendar — fetches ForexFactory data and builds an Uzbek channel post.

The post format mirrors a classic trader calendar:

    🗓 KALENDAR — 24–28 AVGUST 2026

    <b>Dushanba, 24 avgust</b>
    🇺🇸 AQSH — ADP Employment — 17:30
    ...

Events are grouped by local day (Asia/Tashkent), filtered by impact, and event
titles are translated to Uzbek via the shared TranslationService when an AI key
is configured (English fallback otherwise).
"""

import asyncio
import html as html_lib
import logging
import re
from collections import defaultdict
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from src.calendar_service.glossary import is_valid_translation, translate_title
from src.core.config import settings

logger = logging.getLogger(__name__)

LOCAL_TZ = ZoneInfo(settings.digest_timezone)

_UZ_WEEKDAYS = {
    0: "Dushanba", 1: "Seshanba", 2: "Chorshanba",
    3: "Payshanba", 4: "Juma", 5: "Shanba", 6: "Yakshanba",
}
_UZ_MONTHS = [
    "yanvar", "fevral", "mart", "aprel", "may", "iyun",
    "iyul", "avgust", "sentabr", "oktabr", "noyabr", "dekabr",
]

# ForexFactory currency code → (flag emoji, Uzbek country name)
_COUNTRIES = {
    "USD": ("🇺🇸", "AQSH"),
    "EUR": ("🇪🇺", "Yevro hududi"),
    "GBP": ("🇬🇧", "Britaniya"),
    "JPY": ("🇯🇵", "Yaponiya"),
    "AUD": ("🇦🇺", "Avstraliya"),
    "CAD": ("🇨🇦", "Kanada"),
    "CHF": ("🇨🇭", "Shveysariya"),
    "NZD": ("🇳🇿", "Yangi Zelandiya"),
    "CNY": ("🇨🇳", "Xitoy"),
    "RUB": ("🇷🇺", "Rossiya"),
    "UZS": ("🇺🇿", "O'zbekiston"),
    "ALL": ("🌐", "Global"),
}

_IMPACT_RANK = {"low": 0, "medium": 1, "high": 2}
_IMPACT_EMOJI = {"high": "🔴", "medium": "🟠", "low": "⚪", "holiday": "🏖"}

_CBU_API_BASE = "https://cbu.uz"
_CBU_USD_URL = f"{_CBU_API_BASE}/uz/arkhiv-kursov-valyut/json/USD/"


def _impact_rank(impact: str) -> int:
    return _IMPACT_RANK.get((impact or "").strip().lower(), 0)


def _fmt_decimal(value: str | None) -> str:
    """Format a provider number like ``12118.67`` as ``12 118,67``."""
    raw = str(value or "").strip().replace(" ", "").replace(",", "")
    if not raw:
        return ""
    try:
        number = float(raw)
    except ValueError:
        return str(value or "").strip()
    return f"{number:,.2f}".replace(",", " ").replace(".", ",")


class EconomicCalendarService:
    """Fetches the weekly economic calendar and formats it for Telegram."""

    def __init__(self) -> None:
        self._translator = None
        self._translation_cache: dict[str, str] = {}

    # ── Data fetching ─────────────────────────────────────────

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=10, min=10, max=60),
        reraise=True,
    )
    async def fetch_events(self) -> list[dict]:
        """Fetch this week's events from the configured JSON source."""
        url = settings.calendar_api_url
        headers = {"User-Agent": "Mozilla/5.0 (compatible; CryptoNewsBot/1.0)"}
        async with httpx.AsyncClient(timeout=20, headers=headers) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            events = resp.json()

        if not isinstance(events, list):
            raise ValueError(f"Unexpected calendar payload type: {type(events)}")
        logger.info("Calendar: fetched %d raw events from %s", len(events), url)
        return events

    def _filter_events(self, events: list[dict]) -> list[dict]:
        """Keep only events meeting the minimum impact, with a parseable date.

        Bank holidays are always kept regardless of impact: they close markets
        and matter for traders even though ForexFactory ranks them as
        ``Holiday`` (below Low).
        """
        min_rank = _impact_rank(settings.calendar_min_impact)
        kept: list[dict] = []
        for ev in events:
            try:
                when = datetime.fromisoformat(ev["date"])
            except Exception:
                continue
            impact = (ev.get("impact") or "").strip().lower()
            if impact != "holiday" and _impact_rank(impact) < min_rank:
                continue
            kept.append({**ev, "_when": when.astimezone(LOCAL_TZ)})
        kept.sort(key=lambda e: e["_when"])
        logger.info("Calendar: %d events after impact>=%s filter", len(kept), settings.calendar_min_impact)
        return kept

    def _filter_upcoming_week(self, events: list[dict], *, now: datetime | None = None) -> list[dict]:
        """Keep events in the most relevant Mon–Sun window relative to ``now``.

        The Sunday-evening post shows NEXT week, but a post sent on a weekday
        (or a manually triggered one) must show the CURRENT week while it still
        has upcoming events.  Weekends always flip to next week, and the feed's
        rolling window makes the choice harmless either way.
        """
        ref = now or datetime.now(LOCAL_TZ)
        current_start = ref.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(
            days=ref.weekday()
        )
        current_end = current_start + timedelta(days=7)

        has_upcoming_this_week = any(
            current_start <= e["_when"] < current_end and e["_when"] >= ref for e in events
        )
        if ref.weekday() >= 5 or not has_upcoming_this_week:
            week_start = current_end
        else:
            week_start = current_start
        week_end = week_start + timedelta(days=7)
        kept = [e for e in events if week_start <= e["_when"] < week_end]
        logger.info(
            "Calendar: %d events in week %s..%s",
            len(kept), week_start.date(), (week_end - timedelta(days=1)).date(),
        )
        return kept

    # ── Translation ───────────────────────────────────────────

    async def _translate_titles(self, titles: list[str]) -> dict[str, str]:
        """Translate unique event titles to Uzbek (cached).

        The fixed glossary handles the standard ForexFactory vocabulary
        deterministically.  Only genuinely new titles reach the AI, and those
        are translated one at a time so a free-tier 15 RPM limit cannot turn
        into a burst of 503 responses.
        """
        todo = [t for t in titles if t not in self._translation_cache]
        if not todo:
            return {t: self._translation_cache[t] for t in titles}

        # Fill in everything the glossary knows before touching the network.
        unresolved: list[str] = []
        for title in todo:
            translated, resolved = translate_title(title)
            if resolved:
                self._translation_cache[title] = translated
            else:
                unresolved.append(title)

        if unresolved:
            translator = await self._get_translator()
            if translator is not None:
                for title in unresolved:
                    fallback, _ = translate_title(title)
                    try:
                        result = await translator.translate_to_uzbek(
                            title, prompt_name="translate_calendar"
                        )
                        if result and is_valid_translation(title, result):
                            self._translation_cache[title] = result.strip()
                        else:
                            logger.warning(
                                "Calendar title translation rejected (%s): %r",
                                title[:50], (result or "")[:80],
                            )
                            self._translation_cache[title] = fallback or title
                    except Exception as e:
                        logger.warning("Calendar title translation failed (%s): %s", title[:40], e)
                        self._translation_cache[title] = fallback or title
                    await asyncio.sleep(0.4)
            else:
                for title in unresolved:
                    fallback, _ = translate_title(title)
                    self._translation_cache[title] = fallback or title

        return {t: self._translation_cache[t] for t in titles}

    async def _get_translator(self):
        """Lazily build a TranslationService; None when no provider has credentials."""
        if self._translator is not None:
            return self._translator
        try:
            from src.ai_service.translation import TranslationService
            service = TranslationService()
            if not service.providers:
                logger.info("Calendar: no translation providers configured — keeping original titles")
                self._translator = False
                return None
            self._translator = service
            return service
        except Exception as e:
            logger.warning("Calendar translator init failed: %s", e)
            self._translator = False
            return None

    # ── Uzbekistan macro indicators ──────────────────────────

    async def fetch_uzbekistan_indicators(self) -> dict:
        """Fetch Uzbekistan macro indicators from the Central Bank (cbu.uz).

        Returns a dict with whichever keys could be fetched: ``usd_rate``,
        ``usd_diff``, ``usd_date``, ``policy_rate``, ``policy_rate_date``,
        ``inflation``, ``inflation_target``. A failed request is logged and
        only omits that indicator, so the calendar keeps working.
        """
        data: dict[str, str] = {}
        headers = {"User-Agent": "Mozilla/5.0 (compatible; CryptoNewsBot/1.0)"}
        async with httpx.AsyncClient(timeout=15, headers=headers, follow_redirects=True) as client:
            try:
                resp = await client.get(_CBU_USD_URL)
                resp.raise_for_status()
                rows = resp.json()
                if rows:
                    row = rows[0]
                    data["usd_rate"] = str(row.get("Rate") or "")
                    data["usd_diff"] = str(row.get("Diff") or "")
                    data["usd_date"] = str(row.get("Date") or "")
            except Exception as e:
                logger.warning("Uzbekistan USD rate fetch failed: %s", e)

            try:
                resp = await client.get(f"{_CBU_API_BASE}/uz/")
                resp.raise_for_status()
                text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", resp.text))
                m = re.search(
                    r"Asosiy stavka\s*([\d.,]+%)[\s\S]{0,60}?(\d{2}\.\d{2}\.\d{4})",
                    text,
                )
                if m:
                    data["policy_rate"] = m.group(1)
                    data["policy_rate_date"] = m.group(2)
                m = re.search(r"Yillik inflyatsiya\s*([\d.,]+%)", text)
                if m:
                    data["inflation"] = m.group(1)
                m = re.search(r"Inflyatsion target\s*([\d.,]+%)", text)
                if m:
                    data["inflation_target"] = m.group(1)
            except Exception as e:
                logger.warning("Uzbekistan CBU indicators fetch failed: %s", e)

        logger.info("Calendar: Uzbekistan indicators: %s", data)
        return data

    def _uzbekistan_block(self, data: dict) -> str:
        """Format Uzbekistan macro indicators as an HTML block ('' if empty)."""
        if not data:
            return ""
        lines = ["🇺🇿 <b>O'zbekiston iqtisodiyoti</b>"]

        rate = _fmt_decimal(data.get("usd_rate"))
        if rate:
            line = f"💵 1 USD = <b>{rate} so'm</b>"
            if data.get("usd_date"):
                line += f" (CBU, {html_lib.escape(data['usd_date'], quote=False)})"
            diff = _fmt_decimal(data.get("usd_diff"))
            if diff:
                sign = "−" if diff.startswith("-") else "+"
                line += f" · {sign}{diff.lstrip('-+')}"
            lines.append(line)

        if data.get("policy_rate"):
            line = f"🏦 Asosiy stavka: <b>{html_lib.escape(data['policy_rate'], quote=False)}</b>"
            if data.get("policy_rate_date"):
                line += f" ({html_lib.escape(data['policy_rate_date'], quote=False)} dan)"
            lines.append(line)

        if data.get("inflation"):
            line = f"📈 Yillik inflyatsiya: <b>{html_lib.escape(data['inflation'], quote=False)}</b>"
            if data.get("inflation_target"):
                line += f" · maqsad {html_lib.escape(data['inflation_target'], quote=False)}"
            lines.append(line)

        return "\n".join(lines) if len(lines) > 1 else ""

    # ── Formatting ────────────────────────────────────────────

    @staticmethod
    def _fmt_hm(when: datetime) -> str:
        return when.strftime("%H:%M")

    def _format_event_line(self, ev: dict, translated_title: str) -> str:
        flag, country = _COUNTRIES.get(
            (ev.get("country") or "").upper(), ("🌐", (ev.get("country") or "?").upper())
        )
        safe_title = html_lib.escape(str(translated_title or ""), quote=False)
        marker = _IMPACT_EMOJI.get((ev.get("impact") or "").strip().lower(), "")
        title_part = f"{marker} {safe_title}".strip()
        extras = []
        if ev.get("forecast"):
            extras.append(f"kutilmoqda: {html_lib.escape(str(ev['forecast']), quote=False)}")
        if ev.get("previous"):
            extras.append(f"oldingi: {html_lib.escape(str(ev['previous']), quote=False)}")
        line = f"{flag} <b>{country}</b> — {title_part} — <b>{self._fmt_hm(ev['_when'])}</b>"
        if extras:
            line += f" ({', '.join(extras)})"
        return line

    @staticmethod
    def _holiday_country(ev: dict) -> str:
        """Best country label for a bank-holiday event.

        ForexFactory reports ``country`` as the currency (EUR for German and
        French holidays alike), so the title prefix wins when present.
        """
        title = (ev.get("title") or "").lower()
        for marker, name in (
            ("german", "Germaniya"),
            ("french", "Fransiya"),
            ("italian", "Italiya"),
            ("spanish", "Ispaniya"),
            ("uk", "Britaniya"),
            ("swiss", "Shveysariya"),
        ):
            if marker in title:
                return name
        _, country = _COUNTRIES.get(
            (ev.get("country") or "").upper(), ("🌐", (ev.get("country") or "?").upper())
        )
        return country

    def _day_header(self, when: datetime, count: int = 0) -> str:
        weekday = _UZ_WEEKDAYS[when.weekday()]
        suffix = f" · {count} ta voqea" if count else ""
        return f"<b>{weekday}, {when.day} {_UZ_MONTHS[when.month - 1]}</b>{suffix}"

    def _header(self, events: list[dict]) -> str:
        first_event = min(e["_when"] for e in events)
        first_day = first_event - timedelta(days=first_event.weekday())
        last_day = first_day + timedelta(days=6)
        if first_day.year == last_day.year:
            range_str = (
                f"{first_day.day}–{last_day.day} {_UZ_MONTHS[first_day.month - 1].upper()} {first_day.year}"
                if first_day.month == last_day.month
                else f"{first_day.day} {_UZ_MONTHS[first_day.month - 1]} – "
                     f"{last_day.day} {_UZ_MONTHS[last_day.month - 1].upper()} {last_day.year}"
            )
        else:
            range_str = f"{first_day.date()} – {last_day.date()}"
        return f"🗓 <b>KALENDAR — {range_str}</b>"

    def _split_message(self, blocks: list[str], limit: int = 3900) -> list[str]:
        """Split day-blocks into chunks under the Telegram length limit."""
        messages: list[str] = []
        current: list[str] = []
        size = 0
        for block in blocks:
            blen = len(block)
            if current and size + blen > limit:
                messages.append("\n\n".join(current))
                current, size = [], 0
            current.append(block)
            size += blen + 2
        if current:
            messages.append("\n\n".join(current))
        for i, msg in enumerate(messages[1:], 1):
            messages[i] = f"(davom{i})\n\n{msg}"
        return messages

    # ── Public API ────────────────────────────────────────────

    async def build_weekly_message(self, now: datetime | None = None) -> list[str]:
        """Build one or more HTML-formatted channel posts for the weekly calendar."""
        raw = await self.fetch_events()
        filtered = self._filter_events(raw)
        if not filtered:
            logger.warning("Calendar: no events match the impact filter — nothing to send")
            return []
        week_events = self._filter_upcoming_week(filtered, now=now)
        if not week_events:
            logger.warning("Calendar: feed does not contain the selected week yet — nothing to send")
            return []

        holidays = [
            e for e in week_events if (e.get("impact") or "").strip().lower() == "holiday"
        ]
        events = [
            e for e in week_events if (e.get("impact") or "").strip().lower() != "holiday"
        ]

        translations = await self._translate_titles(
            [e.get("title", "") for e in events + holidays]
        )
        uz_indicators = await self.fetch_uzbekistan_indicators()

        by_day: dict[str, list[dict]] = defaultdict(list)
        for ev in events:
            by_day[ev["_when"].date().isoformat()].append(ev)

        high_impact = [e for e in events if _impact_rank(e.get("impact", "")) >= 2]

        blocks = [self._header(events or holidays)]
        summary = f"📊 <b>{len(events)} ta muhim voqea</b>"
        if high_impact:
            summary += f" · 🔴 <b>{len(high_impact)} tasi yuqori muhimlik</b>"
        blocks.append(summary)

        for day_key in sorted(by_day):
            day_events = by_day[day_key]
            blocks.append(self._day_header(day_events[0]["_when"], count=len(day_events)))
            for ev in day_events:
                title = ev.get("title", "")
                translated = translations.get(title, title)
                blocks.append(self._format_event_line(ev, translated))

        if high_impact:
            highlights = " · ".join(
                f"🔴 {html_lib.escape(str(translations.get(e.get('title', ''), e.get('title', ''))), quote=False)}"
                for e in high_impact[:8]
            )
            blocks.append(f"🔥 <b>Kripto bozori uchun eng muhimi:</b>\n{highlights}")

        if holidays:
            grouped: dict[str, list[str]] = defaultdict(list)
            for ev in holidays:
                day = ev["_when"].strftime("%d.%m")
                country = self._holiday_country(ev)
                if country not in grouped[day]:
                    grouped[day].append(country)
            holiday_text = "; ".join(
                f"{day} — {', '.join(countries)}" for day, countries in sorted(grouped.items())
            )
            blocks.append(
                f"🏖 <b>Dam olish kunlari (bank bayramlari):</b> {html_lib.escape(holiday_text, quote=False)}"
            )

        uz_block = self._uzbekistan_block(uz_indicators)
        if uz_block:
            blocks.append(uz_block)

        return self._split_message(blocks)
