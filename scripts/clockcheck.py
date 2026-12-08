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
def the_time_of_day_is_answered_from_the_clock():
    # Measured on the board, 8 Dec 2026: `Che ore sono?` reached the chat tier and
    # answered `Ora sono le 14:32` in two runs out of two while the machine's clock
    # read 07:5x. A time is machine state, like the date.
    assert _answer("Che ore sono?") == (
        "Sono le 16:26 (UTC+01:00) di lunedì 7 dicembre 2026.")
    assert _answer("che ora è?") == (
        "Sono le 16:26 (UTC+01:00) di lunedì 7 dicembre 2026.")
    assert _answer("What time is it?") == (
        "It is 16:26 (UTC+01:00) on Monday, 7 December 2026.")
    assert _answer("Che ore sono adesso?") == (
        "Sono le 16:26 (UTC+01:00) di lunedì 7 dicembre 2026.")
    # A client that asks for the value gets the value.
    assert _answer("Dammi l'ora esatta (HH:MM).") == "16:26"


@case
def days_to_a_date_are_calendar_arithmetic():
    # Measured on the board, 8 Dec 2026: `Quanti giorni mancano a Natale 2026?`
    # was REFUSED -- "non posso verificarlo" -- because the strict-facts gate read
    # "Natale" as an unsourced named entity. It is arithmetic on the calendar.
    assert _answer("Quanti giorni mancano a Natale 2026?") == (
        "Mancano 18 giorni: venerdì 25 dicembre 2026 (2026-12-25).")
    # No year written: the next occurrence.
    assert _answer("Quanti giorni mancano a Capodanno?") == (
        "Mancano 25 giorni: venerdì 1 gennaio 2027 (2027-01-01).")
    assert _answer("Quanti giorni mancano al 25/12/2026") == (
        "Mancano 18 giorni: venerdì 25 dicembre 2026 (2026-12-25).")
    assert _answer("How many days until Christmas 2026?") == (
        "There are 18 days left: Friday, 25 December 2026 (2026-12-25).")


@case
def today_and_tomorrow_are_worded_in_the_singular():
    eve = datetime(2026, 12, 24, 9, 0, tzinfo=timezone(timedelta(hours=1)))
    assert _answer("Quanti giorni mancano a Natale?", at=eve) == (
        "Manca 1 giorno: venerdì 25 dicembre 2026 (2026-12-25).")
    day = datetime(2026, 12, 25, 9, 0, tzinfo=timezone(timedelta(hours=1)))
    assert _answer("Quanti giorni mancano a Natale?", at=day) == (
        "È oggi: venerdì 25 dicembre 2026 (2026-12-25).")
    # The next occurrence rolls over the year, never negative.
    after = datetime(2026, 12, 26, 9, 0, tzinfo=timezone(timedelta(hours=1)))
    assert _answer("Quanti giorni mancano a Natale?", at=after) == (
        "Mancano 364 giorni: sabato 25 dicembre 2027 (2027-12-25).")


@case
def an_unknown_or_past_target_keeps_the_normal_route():
    assert _answer("Quanti giorni mancano a Roma?") is None
    assert _answer("Quanti giorni mancano a Natale 2025?") is None
    # A movable feast is not guessed: Easter is not a fixed date.
    assert _answer("Quanti giorni mancano a Pasqua 2027?") is None
    assert not C.is_days_question("Quanti abitanti ha Roma?")


@case
def a_schedule_or_another_zone_is_not_the_board_clock():
    # "A che ora chiude?" asks *when*, not *what time is it*; another place or an
    # explicit zone is not the board's own now. Those turns keep the normal route.
    assert _answer("A che ora chiude il supermercato?") is None
    assert _answer("Che ore sono a New York?") is None
    assert _answer("che ore sono in UTC?") is None
    assert _answer("What time is it in Tokyo?") is None
    assert not C.is_clock_question("A che ora parte il treno per Roma?")


@case
def a_non_calendar_question_is_not_answered():
    assert _answer("Cosa è successo oggi?") is None
    # "Quanti giorni mancano a Natale 2026?" used to sit here and is now answered
    # (see days_to_a_date_are_calendar_arithmetic): a number of days is arithmetic
    # on the calendar, not a fact to recall.
    assert _answer("Quanti abitanti ha Roma?") is None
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
