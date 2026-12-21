"""Deterministic Uzbek translations for economic-calendar event titles.

ForexFactory titles are highly repetitive and full of abbreviations
(``m/m``, ``q/q``, ``Core``, ``Final`` ...).  Translating them with a generic
news prompt produces nonsense such as "GDP oyliklar orasida" or "Akhriyiy".
This module translates the common titles with a fixed glossary first, so the
weekly calendar stays correct even when the AI provider is unavailable.
"""

from __future__ import annotations

import re

# Exact titles (lower-cased) → finished Uzbek line.
_EXACT: dict[str, str] = {
    "private sector credit m/m": "Xususiy sektor krediti (oylik)",
    "1-y loan prime rate": "1 yillik asosiy kredit stavkasi",
    "5-y loan prime rate": "5 yillik asosiy kredit stavkasi",
    "credit card spending y/y": "Kredit karta xarajatlari (yillik)",
    "german buba monthly report": "Germaniya Bundesbank oylik hisoboti",
    "cbi realized sales": "CBI amaldagi savdosi",
    "consumer confidence": "Iste'molchi ishonchi indeksi",
    "monetary policy meeting minutes": "Pul siyosati yig'ilishi bayonnomasi",
    "boj core cpi y/y": "BOJ asosiy CPI (yillik)",
    "current account": "Joriy hisob",
    "final gdp q/q": "Yakuniy YaIM (choraklik)",
    "public sector net borrowing": "Davlat sektorining sof qarzi",
    "revised business investment q/q": "Qayta ko'rib chiqilgan biznes investitsiyalari (choraklik)",
    "foreign direct investment ytd/y": "To'g'ridan-to'g'ri xorijiy investitsiyalar (yil boshidan)",
    "adp weekly employment change": "ADP haftalik bandlik o'zgarishi",
    "nhpi m/m": "NHPI (oylik)",
    "cb leading index m/m": "CB yetakchi indeksi (oylik)",
    "cb consumer confidence": "CB iste'molchi ishonchi indeksi",
    "richmond manufacturing index": "Richmond ishlab chiqarish indeksi",
    "api weekly statistical bulletin": "API haftalik statistik byulleteni",
    "ubs economic expectations": "UBS iqtisodiy kutilmalari",
    "gdp m/m": "YaIM (oylik)",
    "core pce price index m/m": "Asosiy PCE narxlar indeksi (oylik)",
    "final gdp price index q/q": "Yakuniy YaIM narxlar indeksi (choraklik)",
    "core durable goods orders m/m": "Asosiy uzoq muddatli tovarlar buyurtmalari (oylik)",
    "durable goods orders m/m": "Uzoq muddatli tovarlar buyurtmalari (oylik)",
    "personal income m/m": "Shaxsiy daromad (oylik)",
    "personal spending m/m": "Shaxsiy xarajatlar (oylik)",
    "new home sales": "Yangi uy-joy savdosi",
    "crude oil inventories": "Xom neft zaxiralari",
    "natural gas storage": "Tabiiy gaz zaxiralari",
    "boc summary of deliberations": "BOC muhokamalar xulosasi",
    "sppi y/y": "SPPI (yillik)",
    "boj gov ueda speaks": "BOJ raisi Ueda nutq so'zlaydi",
    "german bank holiday": "Germaniyada bank bayrami",
    "unemployment claims": "Ishsizlik bo'yicha arizalar",
    "bank holiday": "Bank bayrami",
    "tokyo core cpi y/y": "Tokio asosiy CPI (yillik)",
    "unemployment rate": "Ishsizlik darajasi",
    "housing starts y/y": "Uy-joy qurilishi boshlanishi (yillik)",
    "french bank holiday": "Fransiyada bank bayrami",
    "italian bank holiday": "Italiyada bank bayrami",
    # Common monthly/quarterly releases
    "non-farm employment change": "Qishloq xo'jaligidan tashqari bandlik o'zgarishi",
    "average hourly earnings m/m": "O'rtacha soatlik ish haqi (oylik)",
    "retail sales m/m": "Chakana savdo (oylik)",
    "trade balance": "Savdo balansi",
    "industrial production m/m": "Sanoat ishlab chiqarishi (oylik)",
    "manufacturing pmi": "Ishlab chiqarish PMI",
    "services pmi": "Xizmatlar PMI",
    "ism manufacturing pmi": "ISM ishlab chiqarish PMI",
    "ism services pmi": "ISM xizmatlar PMI",
    "building permits": "Qurilish ruxsatnomalari",
    "existing home sales": "Mavjud uy-joy savdosi",
    "pending home sales m/m": "Kutilayotgan uy-joy savdosi (oylik)",
    "factory orders m/m": "Zavod buyurtmalari (oylik)",
    "wholesale inventories m/m": "Ulgurji savdo zaxiralari (oylik)",
    "business inventories m/m": "Biznes zaxiralari (oylik)",
    "federal funds rate": "Federal fondlar stavkasi",
    "fomc statement": "FOMC bayonoti",
    "fomc economic projections": "FOMC iqtisodiy prognozlari",
    "fomc press conference": "FOMC matbuot anjumani",
    "fomc minutes": "FOMC bayonnomasi",
    "ecb press conference": "ECB matbuot anjumani",
    "ecb interest rate decision": "ECB foiz stavkasi bo'yicha qaror",
    "ecb monetary policy statement": "ECB pul siyosati bayonoti",
    "boe interest rate decision": "BOE foiz stavkasi bo'yicha qaror",
    "boe gov bailey speaks": "BOE raisi Bailey nutq so'zlaydi",
    "rba rate statement": "RBA foiz stavkasi bayonoti",
    "rba press conference": "RBA matbuot anjumani",
    "rbnz interest rate decision": "RBNZ foiz stavkasi bo'yicha qaror",
    "boc rate statement": "BOC foiz stavkasi bayonoti",
    "snb policy rate": "SNB siyosat stavkasi",
    "snb press conference": "SNB matbuot anjumani",
    "german ifo business climate": "Germaniya ifo biznes muhiti",
    "german flash cpi m/m": "Germaniya dastlabki CPI (oylik)",
    "french flash cpi m/m": "Fransiya dastlabki CPI (oylik)",
    "spanish flash cpi m/m": "Ispaniya dastlabki CPI (oylik)",
    "italian preliminary cpi m/m": "Italiya dastlabki CPI (oylik)",
    "uk cpi y/y": "Britaniya CPI (yillik)",
    "uk retail sales m/m": "Britaniya chakana savdosi (oylik)",
    "us cpi m/m": "AQSH CPI (oylik)",
    "us core cpi m/m": "AQSH asosiy CPI (oylik)",
    "us non-farm employment change": "AQSH qishloq xo'jaligidan tashqari bandlik o'zgarishi",
    "us unemployment rate": "AQSH ishsizlik darajasi",
    "us average hourly earnings m/m": "AQSH o'rtacha soatlik ish haqi (oylik)",
    "us retail sales m/m": "AQSH chakana savdosi (oylik)",
    "us ism manufacturing pmi": "AQSH ISM ishlab chiqarish PMI",
    "us ism services pmi": "AQSH ISM xizmatlar PMI",
    "us adp employment change": "AQSH ADP bandlik o'zgarishi",
    "us crude oil inventories": "AQSH xom neft zaxiralari",
    "us natural gas storage": "AQSH tabiiy gaz zaxiralari",
    "us preliminary gdp q/q": "AQSH dastlabki YaIM (choraklik)",
    "us final gdp q/q": "AQSH yakuniy YaIM (choraklik)",
    "us core pce price index m/m": "AQSH asosiy PCE narxlar indeksi (oylik)",
    "us personal income m/m": "AQSH shaxsiy daromadi (oylik)",
    "us personal spending m/m": "AQSH shaxsiy xarajatlari (oylik)",
    "us durable goods orders m/m": "AQSH uzoq muddatli tovarlar buyurtmalari (oylik)",
    "us core durable goods orders m/m": "AQSH asosiy uzoq muddatli tovarlar buyurtmalari (oylik)",
    "us new home sales": "AQSH yangi uy-joy savdosi",
    "us existing home sales": "AQSH mavjud uy-joy savdosi",
    "us building permits": "AQSH qurilish ruxsatnomalari",
    "us housing starts": "AQSH uy-joy qurilishi boshlanishi",
    "us trade balance": "AQSH savdo balansi",
    "us current account": "AQSH joriy hisobi",
    "us unemployment claims": "AQSH ishsizlik bo'yicha arizalari",
    "us federal funds rate": "AQSH Federal fondlar stavkasi",
}

# Ordered phrase replacements for titles not in the exact map.
_PHRASES: list[tuple[str, str]] = [
    (r"\bNon-Farm Employment Change\b", "qishloq xo'jaligidan tashqari bandlik o'zgarishi"),
    (r"\bytd/y\b", "(yil boshidan)"),
    (r"\bm/m\b", "(oylik)"),
    (r"\bq/q\b", "(choraklik)"),
    (r"\by/y\b", "(yillik)"),
    (r"\bMoM\b", "(oylik)"),
    (r"\bQoQ\b", "(choraklik)"),
    (r"\bYoY\b", "(yillik)"),
    (r"\bCore\b", "Asosiy"),
    (r"\bFinal\b", "Yakuniy"),
    (r"\bPrelim(?:inary)?\b", "Dastlabki"),
    (r"\bFlash\b", "Dastlabki"),
    (r"\bRevised\b", "Qayta ko'rib chiqilgan"),
    (r"\bAdvance\b", "Dastlabki"),
    (r"\bGDP\b", "YaIM"),
    (r"\bPrice Index\b", "narxlar indeksi"),
    (r"\bConsumer Confidence\b", "iste'molchi ishonchi indeksi"),
    (r"\bConsumer Sentiment\b", "iste'molchi kayfiyati"),
    (r"\bBusiness Climate\b", "biznes muhiti"),
    (r"\bLeading Index\b", "yetakchi indeks"),
    (r"\bManufacturing Index\b", "ishlab chiqarish indeksi"),
    (r"\bPrivate Sector Credit\b", "xususiy sektor krediti"),
    (r"\bLoan Prime Rate\b", "asosiy kredit stavkasi"),
    (r"\bCredit Card Spending\b", "kredit karta xarajatlari"),
    (r"\bMonthly Report\b", "oylik hisobot"),
    (r"\bRealized Sales\b", "amaldagi savdo"),
    (r"\bMonetary Policy Meeting Minutes\b", "pul siyosati yig'ilishi bayonnomasi"),
    (r"\bMonetary Policy Statement\b", "pul siyosati bayonoti"),
    (r"\bCurrent Account\b", "joriy hisob"),
    (r"\bPublic Sector Net Borrowing\b", "davlat sektorining sof qarzi"),
    (r"\bBusiness Investment\b", "biznes investitsiyalari"),
    (r"\bForeign Direct Investment\b", "to'g'ridan-to'g'ri xorijiy investitsiyalar"),
    (r"\bEmployment Change\b", "bandlik o'zgarishi"),
    (r"\bAverage Hourly Earnings\b", "o'rtacha soatlik ish haqi"),
    (r"\bNon-Farm Employment Change\b", "qishloq xo'jaligidan tashqari bandlik o'zgarishi"),
    (r"\bUnemployment Rate\b", "ishsizlik darajasi"),
    (r"\bUnemployment Claims\b", "ishsizlik bo'yicha arizalar"),
    (r"\bDurable Goods Orders\b", "uzoq muddatli tovarlar buyurtmalari"),
    (r"\bPersonal Income\b", "shaxsiy daromad"),
    (r"\bPersonal Spending\b", "shaxsiy xarajatlar"),
    (r"\bNew Home Sales\b", "yangi uy-joy savdosi"),
    (r"\bExisting Home Sales\b", "mavjud uy-joy savdosi"),
    (r"\bPending Home Sales\b", "kutilayotgan uy-joy savdosi"),
    (r"\bCrude Oil Inventories\b", "xom neft zaxiralari"),
    (r"\bNatural Gas Storage\b", "tabiiy gaz zaxiralari"),
    (r"\bSummary of Deliberations\b", "muhokamalar xulosasi"),
    (r"\bEconomic Expectations\b", "iqtisodiy kutilmalar"),
    (r"\bWeekly Statistical Bulletin\b", "haftalik statistik byulleten"),
    (r"\bInterest Rate Decision\b", "foiz stavkasi bo'yicha qaror"),
    (r"\bRate Statement\b", "foiz stavkasi bayonoti"),
    (r"\bPress Conference\b", "matbuot anjumani"),
    (r"\bMeeting Minutes\b", "yig'ilish bayonnomasi"),
    (r"\bSpeaks\b", "nutq so'zlaydi"),
    (r"\bGov\b", "raisi"),
    (r"\bChair\b", "raisi"),
    (r"\bPresident\b", "prezidenti"),
    (r"\bBank Holiday\b", "bank bayrami"),
    (r"\bHousing Starts\b", "uy-joy qurilishi boshlanishi"),
    (r"\bBuilding Permits\b", "qurilish ruxsatnomalari"),
    (r"\bTrade Balance\b", "savdo balansi"),
    (r"\bIndustrial Production\b", "sanoat ishlab chiqarishi"),
    (r"\bRetail Sales\b", "chakana savdo"),
    (r"\bFactory Orders\b", "zavod buyurtmalari"),
    (r"\bWholesale Inventories\b", "ulgurji savdo zaxiralari"),
    (r"\bBusiness Inventories\b", "biznes zaxiralari"),
    (r"\bJob Openings\b", "bo'sh ish o'rinlari"),
    (r"\bHousehold Spending\b", "uy xo'jaliklari xarajatlari"),
    (r"\bGerman\b", "Germaniya"),
    (r"\bFrench\b", "Fransiya"),
    (r"\bItalian\b", "Italiya"),
    (r"\bSpanish\b", "Ispaniya"),
    (r"\bCanada\b", "Kanada"),
    (r"\bJapan\b", "Yaponiya"),
    (r"\bChina\b", "Xitoy"),
    (r"\bAustralia\b", "Avstraliya"),
    (r"\bNew Zealand\b", "Yangi Zelandiya"),
    (r"\bSwitzerland\b", "Shveytsariya"),
    (r"\bSweden\b", "Shvetsiya"),
    (r"\bNorway\b", "Norvegiya"),
    (r"\bTokyo\b", "Tokio"),
    (r"\bUK\b", "Britaniya"),
    (r"\bUS\b", "AQSH"),
    (r"\bEurozone\b", "Yevro hududi"),
    (r"\bEuropean Union\b", "Yevropa Ittifoqi"),
]

# Words that indicate the phrase pass left meaningful English behind.
_ENGLISH_MARKERS = re.compile(
    r"\b(price|index|consumer|confidence|sentiment|sales|orders|rate|statement|"
    r"press|conference|speaks|report|minutes|decision|claims|housing|starts|"
    r"income|spending|credit|investment|account|borrowing|expectations|bulletin|"
    r"holiday|employment|unemployment|current|trade|balance|production|inventories|"
    r"storage|monthly|weekly|final|core|revised|flash|preliminary|german|french|"
    r"italian|spanish|tokyo|meeting|policy|economic|leading|manufacturing)\b",
    re.IGNORECASE,
)

_META_MARKERS = re.compile(
    r"(tarjima|o'zbek|uzbek|english|izoh|translation|note:|qoidalar|voqea nomi|"
    r"namunalar|siz.*tarjimon|qat'iy|\*\*|```|\n)",
    re.IGNORECASE,
)

# Known machine-translation garbage patterns seen in earlier calendar posts.
_BAD_UZBEK = re.compile(
    r"(oyliklar orasida|chorak oralasidagi|yil oralig'ida|har doimiy|"
    r"akhriyiy|vadoli|gapirdi\b)",
    re.IGNORECASE,
)


def _tidy(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([),.;:])", r"\1", text)
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\s+\)", ")", text)
    if text:
        text = text[0].upper() + text[1:]
    return text


def translate_title(title: str) -> tuple[str, bool]:
    """Return ``(uzbek_title, resolved)``.

    ``resolved`` is True when the glossary produced a complete translation and
    no AI call is needed.  When False, the caller should try the AI fallback,
    using the returned text as a last-resort fallback.
    """
    raw = (title or "").strip()
    if not raw:
        return "", True

    exact = _EXACT.get(raw.lower())
    if exact:
        return exact, True

    text = raw
    for pattern, replacement in _PHRASES:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    text = _tidy(text)

    # Non-exact titles go to the dedicated AI prompt; the phrase-level text
    # above is only the fallback when every AI provider is unavailable.
    return text, False


def is_valid_translation(original: str, translated: str) -> bool:
    """Reject empty, multi-line, meta-text and obviously untranslated AI output."""
    candidate = (translated or "").strip()
    if not candidate or len(candidate) > 120:
        return False
    if _META_MARKERS.search(candidate):
        return False
    if candidate.count("\n") > 0:
        return False
    # The AI must not echo the English abbreviation or the source verbatim.
    if re.search(r"\b(m/m|q/q|y/y|ytd/y)\b", candidate, re.IGNORECASE):
        return False
    if candidate.lower() == (original or "").strip().lower():
        return False
    if _ENGLISH_MARKERS.search(candidate):
        return False
    if _BAD_UZBEK.search(candidate):
        return False
    return True
