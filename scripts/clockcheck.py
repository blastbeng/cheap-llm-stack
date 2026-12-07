#!/usr/bin/env python3
"""Battery for the board clock (`router/clock.py`).

The router answers a calendar question from the machine, not from a model's
memory: measured on the board, 7 Dec 2026, `Che giorno è oggi?` reached the chat
tier and answered `2026-02-18`, a date it could not know. The clock is the
evidence, and this battery freezes it so the assertions do not depend on the day
the test runs.

Pure functions, no network, no models:

    python3 scripts/clockcheck.py
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "router"))

import clock as C  # noqa: E402

AT = datetime(2026, 12, 7, 16, 26, tzinfo=timezone(timedelta(hours=1)))

CASES = []


def case(fn):
    CASES.append(fn)
    return fn


def _answer(question: str, at: datetime = AT) -> str | None:
    return C.answer(question, at=at)


@case
def today_is_answered_from_the_clock():
    got = _answer("Che giorno è oggi?")
    assert got == "Oggi è lunedì 7 dicembre 2026 (2026-12-07, UTC+01:00).", got


@case
def yesterday_and_tomorrow_are_computed():
    assert _answer("Che giorno era ieri?") == (
        "Ieri era domenica 6 dicembre 2026 (2026-12-06, UTC+01:00).")
    assert _answer("Che giorno sarà domani?") == (
        "Domani sarà martedì 8 dicembre 2026 (2026-12-08, UTC+01:00).")


@case
def english_questions_stay_english():
    assert _answer("What day is it today?") == (
        "Today is Monday, 7 December 2026 (2026-12-07, UTC+01:00).")
    assert _answer("What's the date tomorrow?") == (
        "Tomorrow will be Tuesday, 8 December 2026 (2026-12-08, UTC+01:00).")


@case
def a_requested_format_is_respected():
    assert _answer("Che giorno è oggi? Rispondi solo con la data (AAAA-MM-GG).") == "2026-12-07"
    assert _answer("What is today's date? Only the date (YYYY-MM-DD).") == "2026-12-07"


@case
def the_calendar_wraps_and_handles_a_leap_day():
    assert _answer("What day is tomorrow?",
                   at=datetime(2026, 12, 31, 23, 0, tzinfo=timezone.utc)) == (
        "Tomorrow will be Friday, 1 January 2027 (2027-01-01, UTC).")
    assert _answer("What day is tomorrow?",
                   at=datetime(2028, 2, 28, 12, 0, tzinfo=timezone.utc)) == (
        "Tomorrow will be Tuesday, 29 February 2028 (2028-02-29, UTC).")


@case
def a_non_calendar_question_is_not_answered():
    assert _answer("Cosa è successo oggi?") is None
    assert _answer("Quanti giorni mancano a Natale 2026?") is None
    assert _answer("Quel jour sommes-nous ?") is None
    assert _answer("Spiega la fotosintesi.") is None


@case
def the_context_line_is_one_stable_line():
    assert C.context_line(AT) == (
        "Current date: 2026-12-07 (Monday), timezone UTC+01:00.")


@case
def only_relative_time_turns_get_the_line():
    assert C.is_time_question("Cosa è successo oggi?")
    assert C.is_time_question("What happened this week?")
    assert not C.is_time_question("Quanti giorni mancano a Natale 2026?")
    assert not C.is_time_question("Spiega la fotosintesi.")


def main() -> int:
    failed = 0
    for fn in CASES:
        try:
            fn()
            print("%-56s PASS" % fn.__name__)
        except AssertionError as exc:
            failed += 1
            print("%-56s FAIL  %s" % (fn.__name__, exc))
    print("\n%d/%d passed" % (len(CASES) - failed, len(CASES)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
