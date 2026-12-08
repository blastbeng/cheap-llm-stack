#!/usr/bin/env python3
"""Battery for the intent gate that decides whether a turn needs a tool.

Open WebUI attaches its MCP surface to every request, so the presence of a
schema says nothing about the question. `router/policy.py:needs_tools` is the
deterministic half of that decision, and this battery pins both directions:

  * a prompt answered from the text itself (counting, arithmetic with both
    operands given, reformatting) must not reach the tool tier — measured on the
    board, 6 Dec 2026: "Conta da 1 a 5 separati da virgola. Solo i numeri."
    called `web_search`, costing 30 s and a search for a string it already had;
  * a prompt that points outside itself (a named entity, a price, a URL, a file,
    "today") must keep its tools — grounding is never weakened to save a search.

Pure functions, no network, no models:

    python3 scripts/policycheck.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "router"))

import policy as P  # noqa: E402

CASES = []


def case(fn):
    CASES.append(fn)
    return fn


def _needs(text: str) -> bool:
    return P.needs_tools(text, [{"role": "user", "content": text}], {"tools": [{}]})


@case
def a_counting_sequence_needs_no_tool():
    assert not _needs("Conta da 1 a 5 separati da virgola. Solo i numeri.")
    assert not _needs("Elenca i numeri pari da 2 a 10.")
    assert not _needs("Ripeti questa frase: il cielo è blu.")


@case
def given_arithmetic_needs_no_tool():
    assert not _needs("Quanto fa 2+2?")
    assert not _needs("Conta quanti sono 7*6 e rispondi solo col numero.")


@case
def reformatting_needs_no_tool():
    assert not _needs("Converti in maiuscolo: ciao mondo")
    assert not _needs("Ordina alfabeticamente: pera, mela, banana")
    assert not _needs("Inverti questa stringa: abcdef")


@case
def a_lookup_still_gets_the_tool_surface():
    assert _needs("Chi ha vinto il Mondiale di calcio 2022?")
    assert _needs("Cerca il prezzo di un iPhone 16 su Amazon")
    assert _needs("Che tempo fa a Roma domani?")
    assert _needs("Apri https://example.org")
    assert _needs("Quanto costa un treno Milano-Roma oggi?")


@case
def a_local_verb_next_to_a_lookup_still_gets_the_tool_surface():
    # "elenca" and "conta" alone are local; these point outside the prompt.
    assert _needs("Elenca i file in /tmp")
    assert _needs("Conta i passeggeri del volo AZ123?")  # question, no operands given
    assert _needs("Ripeti le ultime notizie su OpenAI")


@case
def identity_is_not_a_capability_question():
    # "chi sei" used to reach the capability ledger and answer a self-description
    # with tool records ("capability: answer general questions with no external
    # source", measured 7 Dec 2026). Identity is answered by the product itself.
    assert P.is_meta("Chi sei?")
    assert P.is_identity("Chi sei?")
    assert P.is_identity("cosa sei?")
    assert P.is_identity("who are you?")
    # A capability question is meta but not identity: it keeps the ledger.
    assert P.is_meta("spiegami cosa sai fare")
    assert not P.is_identity("spiegami cosa sai fare")
    assert not P.is_identity("quali tool hai?")


@case
def a_two_word_identity_question_is_italian():
    # The self-description is written in the language of the question, and this
    # detector needs two Italian words. "Chi sei?" had none (measured 7 Dec
    # 2026: an Italian identity question answered in English).
    assert P.language("Chi sei?") == "it"
    assert P.language("Cosa sei?") == "it"
    assert P.language("Who are you?") == "en"
    assert P.language("What are you?") == "en"


@case
def the_language_guess_never_invents_english():
    # `language_guess` is the fallback the router uses when the classifier names
    # no code (ROUTER_CLASSIFIER=0, a timeout, a cached failure). It detects
    # Italian and leaves everything else unknown, so a French or German question
    # is not relabelled English — the fixed-sentence tables only carry it/en.
    mayor = "Chi è il sindaco del comune di Miradolo Terme nel 2026?"
    assert P.language_guess(mayor) == "it"
    assert P.language_guess("Who is the mayor of Miradolo Terme in 2026?") == ""
    assert P.language_guess("Qui est le maire de Miradolo Terme en 2026 ?") == ""
    assert P.language_guess("Wer ist der Bürgermeister von Miradolo Terme?") == ""
    # `language` keeps its English default, which is what the identity sentence
    # needs for every language it does not know.
    assert P.language(mayor) == "it"
    assert P.language("Who is the mayor?") == "en"


@case
def no_tools_means_no_capability_records():
    # The ledger describes the surface the client connected. With nothing
    # connected it is empty, so the turn is answered like any other instead of
    # quoting an invented "answer general questions" record back at the user.
    assert P.capability_items([]) == []
    assert P.capability_items([{"type": "function",
                                "function": {"name": "unknown_tool"}}]) == []
    items = P.capability_items([
        {"type": "function", "function": {"name": "mcp-tools-lite_web_search"}},
        {"type": "function", "function": {"name": "find_tool"}},
    ])
    texts = " ".join(item["text"] for item in items)
    assert "search the web" in texts and "100+ catalogue tools" in texts


@case
def the_existing_exclusions_still_hold():
    assert not _needs("cosa sai fare?")
    assert not _needs("ciao")
    assert not _needs("spiegami come funziona la fotosintesi")
    assert not _needs("### Task: generate a title\n### Chat History: ...")


@case
def the_language_guess_covers_a_short_time_question():
    # Measured on the board, 7 Dec 2026: this sentence carries one listed
    # function word ("quanti"), so the silent-classifier fallback left it
    # unknown and an English fixed sentence reached an Italian user. "giorni"
    # and "mancano" are in the list now, so the timestamped question is Italian
    # and an English one still is not.
    assert P.italian_score("Quanti giorni mancano a Natale 2026?") >= 3
    assert P.language_guess("Quanti giorni mancano a Natale 2026?") == "it"
    assert P.language_guess("Che giorno era ieri?") == "it"
    assert P.language_guess("What day is it today?") == ""
    assert P.language_guess("Quel jour sommes-nous ?") == ""


@case
def an_italian_interrogative_survives_a_foreign_name():
    # Measured on the board, 8 Dec 2026: "Chi era Nikola Tesla?" scored 1 on the
    # function words ("chi"), the classifier labelled it `en` because the name
    # dominates, and the fixed refusal went out in English. The interrogative
    # is the signal, not the count.
    assert P.italian_ask("Chi era Nikola Tesla?")
    assert P.italian_ask("Chi ha scritto I Promessi Sposi?")
    assert P.italian_ask("Quanto costa un biglietto?")
    assert P.italian_ask("Dove si trova il Kilimanjaro?")
    # A borrowed token is not a language: hyphenated compounds and English
    # questions keep their own reading.
    assert not P.italian_ask("Which chi-square test should I use?")
    assert not P.italian_ask("What time is it?")


@case
def a_continuation_is_elliptical_not_just_short():
    # `is_continuation` separates "leans on the thread" from "asks its own
    # question" for the one decision that spends a classifier call on it: a
    # sticky `fast` tier re-decides unless the turn continues the thread.
    assert P.is_continuation("E quanto costa?")
    assert P.is_continuation("Come stai?")
    assert P.is_continuation("Poi?")
    assert P.is_continuation("approfondisci il discorso sui modelli MoE con esempi")
    assert P.is_continuation("spiegami meglio il three-way handshake")

    # A standalone question that happens to be short is not a continuation:
    # this is the measured 262 s case, and it must be re-decided cold.
    assert not P.is_continuation("Quali sono i tre fiumi più lunghi d'Europa?")
    assert not P.is_continuation("Spiega come funziona il protocollo TCP in dettaglio")
    assert not P.is_continuation("")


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
