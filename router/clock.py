"""The board clock as evidence.

The pipeline had no clock. Measured on the board, 7 Dec 2026, `Che giorno è
oggi?` reached the chat tier and answered `2026-02-18` — a date no source stated
and a 1.7B cannot know. A date is not a world fact to recall: it is the
machine's own state, deterministic and free (invariant 4 is about not inventing
facts, not about refusing to read the system clock).

This module is the only place that reads it. `now()` is injectable so the
battery can freeze the calendar, and every sentence is written here rather than
asked of a model: it/en are the two languages the pipeline's fixed sentences
already cover. A relative-time turn in another language keeps the model; it just
receives `context_line()` as a system line first.

`ROUTER_CLOCK=0` removes both behaviours (the deterministic answer and the
context line) without touching the rest of the pipeline.
"""

from __future__ import annotations

import os
import re
from datetime import datetime, timedelta

ENABLED = os.environ.get("ROUTER_CLOCK", "1") == "1"
# An explicit zone is optional: the board's local zone is right for the people
# using it, and the offset is always stated in the answer so a client in another
# zone can tell which "today" it got.
TZ_NAME = os.environ.get("ROUTER_TZ", "")

_WEEKDAY_IT = ("lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica")
_WEEKDAY_EN = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_MONTH_IT = ("gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio",
             "agosto", "settembre", "ottobre", "novembre", "dicembre")
_MONTH_EN = ("January", "February", "March", "April", "May", "June", "July",
             "August", "September", "October", "November", "December")

# A question that asks for the calendar day itself, not for something that
# happened on a day ("Cosa è successo oggi?" must keep its tools and must not be
# answered with a date).
_IT_ASK = re.compile(
    r"\b(?:che|quale)\s+(?:giorno|data)\b"
    r"|\b(?:giorno|data)\s+(?:è|e'|era|sarà|sara)\b"
    r"|\bche\s+(?:giorno|data)\b",
    re.I,
)
_EN_ASK = re.compile(
    r"\bwhat(?:\s+is|'s)?\s+(?:the\s+)?(?:day|date)\b"
    r"|\bwhich\s+(?:day|date)\b"
    r"|\btoday'?s\s+(?:date|day)\b",
    re.I,
)
# e.g. "solo la data (AAAA-MM-GG)" or "only the date (YYYY-MM-DD)": the client
# asked for a value, not for a sentence.
_ISO_RE = re.compile(
    r"\bAAAA-MM-GG\b|\bYYYY-MM-DD\b"
    r"|\bsolo\s+(?:la\s+)?data\b|\bonly\s+(?:the\s+)?date\b"
    r"|\bformato\s+iso\b|\biso\s*8601\b",
    re.I,
)
_OFFSET_WORDS = (
    (re.compile(r"\bieri\b", re.I), -1),
    (re.compile(r"\byesterday\b", re.I), -1),
    (re.compile(r"\bdomani\b", re.I), 1),
    (re.compile(r"\btomorrow\b", re.I), 1),
)
# The clock also knows the time of day, and it must be the one that answers it.
# Measured on the board, 8 Dec 2026: `Che ore sono?` reached the chat tier, which
# answered `Ora sono le 14:32` twice out of two runs while the machine's own clock
# read 07:5x -- a fabricated value, and the same value in both runs because the
# prompt cache made the model confident. A time is machine state, exactly like the
# date (invariant 4 is about not inventing facts, not about refusing to read the
# clock), so it is answered here in 0 ms.
_IT_TIME_ASK = re.compile(
    r"\bche\s+or[ae]\s+(?:è|e'|sono|fa|abbiamo)\b"
    r"|\bche\s+or[ae]\b"
    r"|\bmi\s+dici\s+l'?ora\b"
    r"|\b(?:ora|orario)\s+(?:attuale|esatt[ao]|corrente)\b",
    re.I,
)
_EN_TIME_ASK = re.compile(
    r"\bwhat(?:'s|\s+is)?\s+the\s+time\b"
    r"|\bwhat\s+time\s+is\s+it\b"
    r"|\bcurrent\s+time\b|\bexact\s+time\b|\btime\s+right\s+now\b",
    re.I,
)
# `A che ora chiude il supermercato?` contains the ask phrase and is not a clock
# question: a schedule verb or a named place/zone makes it a question about the
# world, which the model or a tool answers. The word bound keeps it short, so a
# long prompt that mentions the time is not answered with one sentence.
_CLOCK_VERB_RE = re.compile(
    r"\b(?:chiude|chiudono|chiudi|apre|aprono|apri|parte|partono|parti|arriva|"
    r"arrivano|inizia|iniziano|finisce|finiscono|svegli\w*|open|opens|opened|"
    r"close|closes|closed|start|starts|leave|leaves|arrive|arrives|wake)\b",
    re.I,
)
_OTHER_ZONE_RE = re.compile(
    r"\b(?:a|ad|in|at|of)\s+[A-ZÀ-Ý][\w'’]+"
    r"|\b(?:UTC|GMT|CET|CEST|CET|EST|PST|MST|fuso\s+orario|time\s*zone)\b"
    r"|\b[+-]\d{1,2}(?::\d{2})?\b",
    re.I,
)
# "solo l'ora (HH:MM)" asks for a value, not a sentence.
_HM_RE = re.compile(
    r"\bHH:MM\b|\bsolo\s+l'?ora\b|\bonly\s+the\s+time\b|\bformato\s+24\s*h\b",
    re.I,
)

# A turn whose answer depends on the current date, even when the question is not
# "what day is it": the date goes into the prompt as a system line.
_TIME_RE = re.compile(
    r"\b(?:oggi|ieri|domani|today|yesterday|tomorrow"
    r"|questa\s+settimana|this\s+week|questo\s+mese|this\s+month"
    r"|quest'anno|this\s+year)\b",
    re.I,
)


def now() -> datetime:
    """The board's current time, with its zone (or `ROUTER_TZ`)."""
    if TZ_NAME:
        try:
            from zoneinfo import ZoneInfo
            return datetime.now(ZoneInfo(TZ_NAME))
        except Exception:
            pass
    return datetime.now().astimezone()


def _tz_suffix(at: datetime) -> str:
    offset = at.strftime("%z")
    if not offset or offset in ("+0000", "-0000"):
        return "UTC"
    return "UTC%s:%s" % (offset[:3], offset[3:])


def is_time_question(question: str) -> bool:
    """True when the turn's answer depends on today/this week/this month."""
    return bool(_TIME_RE.search(question or ""))


def is_day_question(question: str) -> bool:
    """True when the question asks for the calendar day itself."""
    return bool(_IT_ASK.search(question or "") or _EN_ASK.search(question or ""))


def is_clock_question(question: str) -> bool:
    """True when the question asks for the current time and nothing else.

    `A che ora chiude il supermercato?` asks *when*, not *what time is it*: a
    schedule verb, a named place or an explicit zone sends the turn back to the
    normal route, because the board's clock is the answer only to its own now.
    """
    q = question or ""
    if not (_IT_TIME_ASK.search(q) or _EN_TIME_ASK.search(q)):
        return False
    if _CLOCK_VERB_RE.search(q) or _OTHER_ZONE_RE.search(q):
        return False
    return len(q.split()) <= 8


def _language(question: str, language: str) -> str:
    if language:
        return "it" if language.strip().lower().startswith("it") else "en"
    it = bool(_IT_ASK.search(question) or _IT_TIME_ASK.search(question))
    en = bool(_EN_ASK.search(question) or _EN_TIME_ASK.search(question))
    if it and not en:
        return "it"
    if en and not it:
        return "en"
    return "it" if _italian_question(question) else "en"


def _italian_question(question: str) -> bool:
    # Imported lazily: clock is also imported by batteries that only need the
    # calendar, and policy is the module that owns the Italian word list.
    try:
        import policy as POLICY
        return POLICY.language_guess(question) == "it"
    except Exception:
        return False


def answer(question: str, at: datetime | None = None, language: str = "") -> str | None:
    """The deterministic answer to a day question, or None.

    `at` freezes the calendar for the battery. The ISO form is returned when the
    client asked for a value; otherwise one short sentence in it/en. A question
    that is not about the calendar day returns None, so the pipeline keeps its
    normal route.
    """
    q = question or ""
    day_ask = is_day_question(q)
    if not day_ask and not is_clock_question(q):
        return None
    at = at or now()
    if not day_ask:
        if _HM_RE.search(q):
            return at.strftime("%H:%M")
        zone = _tz_suffix(at)
        if _language(q, language) == "it":
            return "Sono le %s (%s) di %s %d %s %d." % (
                at.strftime("%H:%M"), zone, _WEEKDAY_IT[at.weekday()], at.day,
                _MONTH_IT[at.month - 1], at.year)
        return "It is %s (%s) on %s, %d %s %d." % (
            at.strftime("%H:%M"), zone, _WEEKDAY_EN[at.weekday()], at.day,
            _MONTH_EN[at.month - 1], at.year)
    delta = 0
    for pattern, offset in _OFFSET_WORDS:
        if pattern.search(q):
            delta = offset
            break
    delta = max(-1, min(1, delta))
    day = at + timedelta(days=delta)
    if _ISO_RE.search(q):
        return day.strftime("%Y-%m-%d")
    zone = _tz_suffix(day)
    if _language(q, language) == "it":
        lead = "Oggi è" if delta == 0 else ("Ieri era" if delta < 0 else "Domani sarà")
        return "%s %s %d %s %d (%s, %s)." % (
            lead, _WEEKDAY_IT[day.weekday()], day.day, _MONTH_IT[day.month - 1],
            day.year, day.strftime("%Y-%m-%d"), zone)
    lead = "Today is" if delta == 0 else ("Yesterday was" if delta < 0 else "Tomorrow will be")
    return "%s %s, %d %s %d (%s, %s)." % (
        lead, _WEEKDAY_EN[day.weekday()], day.day, _MONTH_EN[day.month - 1],
        day.year, day.strftime("%Y-%m-%d"), zone)


def context_line(at: datetime | None = None) -> str:
    """The one system line that gives a relative-time turn its calendar."""
    at = at or now()
    return "Current date: %s (%s), timezone %s." % (
        at.strftime("%Y-%m-%d"), _WEEKDAY_EN[at.weekday()], _tz_suffix(at))
