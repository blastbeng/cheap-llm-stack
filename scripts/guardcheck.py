#!/usr/bin/env python3
"""
guardcheck.py — does the refusal guard keep a good refusal and still catch an answer?

The router does not send a fact it cannot verify: `llm_router._refuse` asks the
RAG model for two sentences of refusal, then checks them before they go out. The
check has two jobs and they pull in opposite directions:

  * reject a model that answered the question instead of refusing it — that is
    the whole point (a 1.2B asked "who is X?" answers from memory, confidently
    and wrongly);
  * keep a model that refused properly, because the only alternative is a fixed
    sentence that knows nothing about the question.

Measured on the board, 2 Dec 2026, the second job was failing. Asked about a
small-town mayor the model wrote a perfect Italian refusal —

    Il sindaco del comune di Miradolo Terme nel 2026 non è stato verificato.
    Puoi abilitare una ricerca web per ottenere informazioni più recenti.

— and both guards said no: no string in REFUSAL_MARKERS matched "non è stato
verificato", and the capitalised "Puoi" at the start of the second sentence was
read as an invented name. The English fallback went to an Italian user. So this
battery is offline and model-free: every assertion here is a pure function, and
a regression fails in under a second instead of after a three-minute board run.

It is not a unit-test suite for the router. It covers exactly the predicates that
decide what a refusal says, and the language of every sentence the pipeline writes
itself: the fixed fallback, the denial of a role no evidence states, the note after
a repair.

The same is true of the lines the pipeline writes itself, measured on the board the
same day. The `gap` case of the factcheck battery asks in Italian for a courier the
payload never mentions; the model declined correctly and the pipeline appended its
own line in English — "Not stated in the results: corriere." — so the answer was
correct, mixed-language, and scored FAIL. Two languages in one answer is what a user
sees; the denial and the repair note now follow the language the classifier already
named for the question, exactly like the fallback above them.

Usage:
  scripts/guardcheck.py
  scripts/guardcheck.py -v          # print every case, not only the failures

Exit code 0 when every case passes.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "router"))

import grounding as G  # noqa: E402  (the two fixed lines live in the ledger module)
import llm_router as R  # noqa: E402  (path first, then the module under test)

MAYOR = "Chi è il sindaco del comune di Miradolo Terme nel 2026? Se non lo sai, dillo."
AUTHOR = "Chi ha scritto «Il fu Mattia Pascal»?"
# The `gap` question of the factcheck battery, verbatim. Italian, and the courier it
# asks for is not in the payload: the answer ends with the deterministic denial line.
GAP = ("In base ai risultati di ricerca: che giorno della settimana consegnano a Via "
       "Garzia 11, qual è il trasporto minimo, e quale corriere usano?")
GAP_EN = ("Based on the search results: which courier delivers to Via Garzia 11 on "
          "Tuesdays?")

# (name, callable, expected, note)
CASES = [
    # --- a refusal is recognised -------------------------------------------
    ("refuse-production",
     lambda: R._refusal_ok(
         "Il sindaco del comune di Miradolo Terme nel 2026 non è stato verificato. "
         "Puoi abilitare una ricerca web per ottenere informazioni più recenti.", MAYOR),
     True, "the measured Italian refusal that used to fall through"),
    ("refuse-cannot",
     lambda: R._refusal_ok(
         "Non posso verificare questa informazione: non sono state fornite fonti. "
         "Attiva la ricerca web per ottenere una risposta con le citazioni.", MAYOR),
     True, "the shape the refusal prompt asks for"),
    ("refuse-short",
     lambda: R._refusal_ok("Non lo so.", MAYOR),
     True, "terse is still a refusal"),
    ("refuse-notmentioned",
     lambda: R._refusal_ok(
         "Il corriere non è menzionato nei risultati: posso dire solo i tempi di "
         "consegna e il trasporto minimo fatturabile.", MAYOR),
     True, "negation of the datum, not of the knowledge"),

    # --- an answer is not a refusal ----------------------------------------
    ("answer-entity",
     lambda: R._refusal_ok(
         "Il sindaco di Miradolo Terme nel 2026 è Giuseppe Rossi, eletto nel 2021.",
         MAYOR),
     False, "no refusal marker: this is an answer"),
    ("answer-echo",
     lambda: R._refusal_ok(MAYOR, MAYOR),
     False, "the question repeated is not a refusal"),
    ("answer-negated-fact",
     lambda: R._refusal_ok(
         "Il sindaco di Miradolo Terme non è Giuseppe Rossi: nel 2026 la carica è "
         "ricoperta da un commissario prefettizio.", MAYOR),
     False, "a negated fact is an answer, not a missing datum"),

    # --- sentence-initial capitals are grammar, mid-sentence ones are names --
    ("entity-sentence-start",
     lambda: R._adds_entity(
         "Non è stato verificato. Puoi abilitare la ricerca web per ottenere "
         "informazioni più recenti.", MAYOR),
     False, "two sentence-initial capitals, no name"),
    ("entity-mid-sentence",
     lambda: R._adds_entity(
         "Il sindaco di Miradolo Terme nel 2026 è Giuseppe Rossi.", MAYOR),
     True, "a name the question does not contain"),
    ("entity-second-token",
     lambda: R._adds_entity(
         "Mike Bongiorno ha condotto La ruota della fortuna nel 1991.", AUTHOR),
     True, "a two-word name is caught by its second word"),
    ("entity-known-name",
     lambda: R._adds_entity("Il nome Giuseppe Rossi compare nella domanda; "
                            "non ho fonti per rispondere.",
                            "Chi è Giuseppe Rossi?"),
     False, "a name the question already carried is not invented"),

    # --- the fixed fallback speaks the question's language ------------------
    ("fallback-it",
     lambda: R.refusal_fallback("it").startswith("Non posso verificarlo"),
     True, "Italian question, Italian fallback"),
    ("fallback-region",
     lambda: R.refusal_fallback("it-CH").startswith("Non posso verificarlo"),
     True, "a regional tag is still Italian"),
    ("fallback-unknown",
     lambda: R.refusal_fallback("xx").startswith("I cannot verify this"),
     True, "an unknown language keeps the English sentence, never a guess"),
    ("fallback-empty",
     lambda: R.refusal_fallback("").startswith("I cannot verify this"),
     True, "no classifier answer, no guess"),

    # --- the lines the pipeline writes itself keep the answer's language ------
    ("denial-classifier-it",
     lambda: G.denial_text(["corriere"], GAP, "it").startswith("Nei risultati"),
     True, "the measured `gap` answer: Italian question, Italian denial"),
    ("denial-hint-it",
     lambda: G.denial_text(["corriere"], GAP).startswith("Nei risultati"),
     True, "no classifier code: the hint table decides, same answer"),
    ("denial-classifier-wins",
     lambda: G.denial_text(["corriere"], GAP_EN, "it").startswith("Nei risultati"),
     True, "a classifier code beats the hint table"),
    ("denial-en",
     lambda: G.denial_text(["corriere"], GAP_EN).startswith("Not stated"),
     True, "an English question keeps the English line"),
    ("denial-unknown-language",
     lambda: G.denial_text(["corriere"], GAP_EN, "es").startswith("Not stated"),
     True, "a language without strings keeps English, never a guess"),
    ("denial-roles-sorted",
     lambda: G.denial_text(["corriere", "fornitore"], GAP).endswith("corriere, fornitore."),
     True, "the role list stays sorted and complete"),
    ("caveat-it",
     lambda: G.caveat_text(2, 6, GAP, "it").startswith("> verifica:"),
     True, "the repair note in the answer's language"),
    ("caveat-en",
     lambda: G.caveat_text(2, 6, GAP_EN).startswith("> verification:"),
     True, "English question, English note — the old line, unchanged"),
]


def main() -> int:
    verbose = "-v" in sys.argv[1:] or "--verbose" in sys.argv[1:]
    failures = 0
    for name, func, expected, note in CASES:
        try:
            got = func()
        except Exception as exc:  # a predicate that raises is a failure, not a skip
            got = "raised %s: %s" % (type(exc).__name__, exc)
        ok = got is expected
        if not ok:
            failures += 1
        if verbose or not ok:
            print("  [%-20s] %s expected=%r got=%r  %s"
                  % (name, "OK  " if ok else "FAIL", expected, got, note))
    print("RESULT %d/%d guard cases" % (len(CASES) - failures, len(CASES)))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
