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

import json
import os
import sys
import time
import urllib.error

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "router"))

import grounding as G  # noqa: E402  (the two fixed lines live in the ledger module)
import policy as P  # noqa: E402
import webread as WR  # noqa: E402
import llm_router as R  # noqa: E402  (path first, then the module under test)

MAYOR = "Chi è il sindaco del comune di Miradolo Terme nel 2026? Se non lo sai, dillo."
AUTHOR = "Chi ha scritto «Il fu Mattia Pascal»?"
# Measured on the board, 7 Dec 2026: the classifier's first object said "en"
# and then corrected itself in prose; the English refusal went out.
ITALIAN_TIME = "Quanti giorni mancano a Natale 2026?"
# The `gap` question of the factcheck battery, verbatim. Italian, and the courier it
# asks for is not in the payload: the answer ends with the deterministic denial line.
GAP = ("In base ai risultati di ricerca: che giorno della settimana consegnano a Via "
       "Garzia 11, qual è il trasporto minimo, e quale corriere usano?")
GAP_EN = ("Based on the search results: which courier delivers to Via Garzia 11 on "
          "Tuesdays?")

# The compact-dryers turn, replayed as one ledger (measured 7 Dec 2026). The
# MediaWorld URL slug says "648-cm-classe-a", while the page itself says class D
# at 64.8 cm and 499 €. The old guard counted the slug's 648 as a known fact, so
# an answer that read its specs out of the URL passed verification and reached
# the user as "Bosch ... A, 648 cm deep, €649".
DRYER_LEDGER = (
    "[S1] request: category=asciugatrici; constraints=depth <= 55 cm; "
    "energy class in A/B/C\n"
    "[S2] partial (missing depth): Samsung DV80T5220AW, 9 kg, class C, "
    "EUR 575.00 (Amazon.it, price from the product page) "
    "https://amazon.it/dp/B08NWDWPPL\n"
    "[S3] rejected (depth 66 cm > limit 55 cm): LG RH80V9AVHN, 8 kg, class C, "
    "depth 66 cm, EUR 759.08 (MediaWorld, price from the product page) "
    "https://www.mediaworld.it/it/product/_lg-rh80v9avhn-asciugatrice-690-mm-"
    "classe-a-145100219.html\n"
    "[S4] rejected (depth 64.8 cm > limit 55 cm; energy class D outside A/B/C): "
    "BOSCH WTH85218II, 8 kg, class D, depth 64.8 cm, EUR 499.00 (MediaWorld, "
    "price from the product page) https://www.mediaworld.it/it/product/_bosch-"
    "wth85218ii-asciugatrice-8-kg-648-cm-classe-a-427224.html"
    "\nQUESTION: Cerca le asciugatrici compatte e dimmi il prezzo"
)
DRYER_BAD = (
    "No model meets the requirements.\n"
    "Bosch WTH85218II — 8 kg, A, 648 cm deep, €649 — [MediaWorld]"
    "(https://www.mediaworld.it/it/brand/bosch/asciugatrici)\n"
    "Bosch WTH85218II — 8 kg, A, 648 cm deep, €649 — [ePrice](https://...)"
)
DRYER_FAITHFUL = (
    "No model meets the requirements.\n"
    "[S3] rejected (depth 66 cm > limit 55 cm): LG RH80V9AVHN, 8 kg, class C, "
    "depth 66 cm, EUR 759.08 (MediaWorld, price from the product page) "
    "https://www.mediaworld.it/it/product/_lg-rh80v9avhn-asciugatrice-690-mm-"
    "classe-a-145100219.html"
)


def compact_tool_result_keeps_its_numbers():
    """A structured tool result must reach the ledger with its numbers.

    Measured on the board, 8 Dec 2026: `get_weather` returned
    `{"city":"Milano","tomorrow":{"min_c":4,"max_c":13,...}}`, the flattener
    kept only string leaves, every line was under MIN_EVIDENCE_CHARS, the ledger
    came out empty and a *correct* answer was stamped `ratio=0.00 claims=0/2`
    with a user-visible caveat. The web_search shape must still split into lines.
    """
    raw = json.dumps({"city": "Milano",
                      "tomorrow": {"min_c": 4, "max_c": 13,
                                   "conditions": "nuvoloso con schiarite",
                                   "precipitation_mm": 0.2}})
    items = R.G.evidence_items([{"role": "tool", "content": raw}])
    text = " ".join(i.get("text") or "" for i in items)
    if len(items) != 1 or "max_c: 13" not in text or "min_c: 4" not in text:
        return False
    web = json.dumps({"query": "Gerry Scotti", "results": [
        {"title": "Gerry Scotti - Wikipedia",
         "url": "https://it.wikipedia.org/wiki/Gerry_Scotti",
         "snippet": "Gerry Scotti, pseudonimo di Virginio Scotti (Camporinaldo, "
                    "7 agosto 1956), è un conduttore televisivo italiano."}]})
    many = R.G.evidence_items([{"role": "tool", "content": web}])
    return len(many) >= 2 and any(i["text"].startswith("snippet:") for i in many)


def decimal_claims_compare_numbers_not_substrings():
    """0.2 in the answer matches 0.2 in the evidence, 0.4 does not.

    Measured on the board, 8 Dec 2026: `_numbers` folds a decimal to "02" but the
    haystack was the raw text, so every decimal claim was unsupported (cosine
    0.68, `ratio=0.00`). The vector is constant here: the number gate decides.
    """
    vec = [1.0, 0.0]
    items = [{"id": "S1", "text": "precipitation_mm: 0.2", "source": ""}]
    good = R.G.verify("La precipitazione sarà di 0.2 mm.", items,
                      lambda ts: [vec for _ in ts], 0.55)
    bad = R.G.verify("La precipitazione sarà di 0.4 mm.", items,
                     lambda ts: [vec for _ in ts], 0.55)
    return good["supported"] == 1 and bad["supported"] == 0


def repair_cannot_make_the_answer_worse():
    """The bounded rewrite is kept only when the verifier supports it better.

    Measured on the board, 8 Dec 2026: a synthweb repair turn cost 32 s and
    returned a *differently* wrong answer (3/5 -> 3/5). The first answer stands
    in that case, and the caveat still names what is unsupported.
    """
    handler = R.Handler.__new__(R.Handler)
    first = "Il prezzo è 649 euro. [S1]"
    rewrite = "Il prezzo è 399 euro. [S1]"

    def fake_verify(text, items, embed, minimum, question="", **kwargs):
        if text == first:
            return {"ratio": 0.60, "supported": 3, "total": 5,
                    "unsupported": ["a", "b"], "relations": []}
        return {"ratio": 0.40, "supported": 2, "total": 5,
                "unsupported": ["a", "b", "c"], "relations": []}

    saved = R.G.verify, handler._repair_sentences
    # The targeted rewrite is the primary path; this case is about the *fallback*
    # comparison, so the sentence rewriter reports "nothing applied".
    handler._repair_sentences = lambda *a, **k: None
    handler._repair_answer = lambda *a, **k: rewrite
    try:
        R.G.verify = fake_verify
        body = {"choices": [{"message": {"role": "assistant", "content": first}}]}
        out, extra = handler._verify_payload(
            json.dumps(body).encode(), [{"text": "il prezzo"}], "Qual è il prezzo?",
            "rag", "/v1/chat/completions")
    finally:
        R.G.verify, handler._repair_sentences = saved
    kept = json.loads(out)["choices"][0]["message"]["content"]
    # The first answer stands (the caveat may be appended after it) and the
    # reported ratio is the first one, not the rewrite's.
    return kept.startswith(first) and extra.get("X-Verify-Ratio") == "0.60"


def compact_record_binds_numbers_to_labels():
    """Exact strings in a one-line record are supported; invented ones are not.

    Measured on the board, 9 Dec 2026: the `verbatim` case (three exact strings
    from "Ordine 7TK-4199 ... Lotto: B-3. Voci: 4.") scored 1/3 and the user read
    "2 di 3 frasi non sono confermate" over a correct answer.
    """
    items = [{"id": "S1", "source": "",
              "text": "Ordine 7TK-4199, cliente Elvel srl, inserito il 14/10, "
                      "stato: in preparazione. Lotto: B-3. Voci: 4."}]
    good = ["Il numero di lotto è B-3.", "Il numero di voci è 4.",
            "L'ID dell'ordine è 7TK-4199."]
    bad = ["Il numero di voci è 40.", "Il numero di lotto è B-9."]
    return (all(R.G._label_bound_numbers(c, items, R.G._numbers(items[0]["text"]))
                for c in good)
            and not any(R.G._label_bound_numbers(c, items,
                                                 R.G._numbers(items[0]["text"]))
                        for c in bad))


def fallback_header_speaks_the_question_language():
    """A data block in the wrong language is half a refusal.

    Measured 10 Dec 2026 on the dryers-none research case: nothing fit, the
    ledger fallback fired, and an Italian question was answered with "The answer
    could not be verified against the data...".
    """
    ledger = ("recesso (profondita 63 cm > limite 55 cm): CANDY GD 9N5BX-S, 9 kg\n"
              "request: depth <= 55\nQUESTION: mi serve un asciugatrice profonda meno di 55 cm")
    it = R.ledger_fallback(ledger, R.POLICY.language_guess(
        "mi serve un asciugatrice profonda meno di 55 cm"))
    # The ledger carries its own QUESTION line, and with no explicit language the
    # header follows that - so the English case needs an English ledger, not just
    # an English argument (the first version of this case asserted the wrong thing).
    en_ledger = ("listing (depth 63 cm > limit 55 cm): CANDY GD 9N5BX-S, 9 kg\n"
                 "QUESTION: I need a tumble dryer shallower than 55 cm")
    en = R.ledger_fallback(en_ledger, "")
    return (it.startswith("Non ho potuto verificare") and "request:" not in it
            and "[S1]" not in it and en.startswith("The answer could not be verified"))


def clock_line_never_becomes_a_second_system_turn():
    """One system message, always: a second one is a 500 from the template.

    Measured on the board, 9 Dec 2026: `route=fast` prepends LANG_HINT and the
    date line was then prepended too, so the body carried two system turns and
    Qwen3.5's template raised "System message must be at the beginning".
    """
    saved = R.CLOCK.ENABLED
    R.CLOCK.ENABLED = True
    try:
        hinted = R.keep_language({"messages": [{"role": "user", "content": "ci vediamo domani"}]})
        out = R.with_clock_context(hinted, "ci vediamo domani")
        systems = [m for m in out["messages"] if m.get("role") == "system"]
        plain = R.with_clock_context({"messages": [{"role": "user", "content": "domani"}]},
                                     "domani")
        twice = R.with_clock_context(R.with_clock_context(
            {"messages": [{"role": "user", "content": "domani"}]}, "domani"), "domani")
        return (len(systems) == 1 and out["messages"][0]["role"] == "system"
                and len(plain["messages"]) == 2
                and sum(1 for m in twice["messages"] if m.get("role") == "system") == 1)
    finally:
        R.CLOCK.ENABLED = saved


def judge_reads_a_closed_answer():
    """SI -> 1.0, NO -> 0.0, anything else -> None (keep the old verdict).

    The judge is a model call inside the verifier: if its parsing drifts, every
    verdict silently becomes "no opinion" and the role-swap hole reopens without
    a single failing test.
    """
    saved = R.upstream_json
    R._judge_cache.clear()

    def fake(answer):
        R.upstream_json = lambda *a, **k: {
            "choices": [{"message": {"content": answer}}]}
        value = R.judge_score("Il contratto 99 ha come fornitore ACME.",
                             "Il corriere del contratto 99 è ACME.")
        R._judge_cache.clear()
        return value

    try:
        return (fake("SI") == 1.0 and fake("No.") == 0.0
                and fake("Forse") is None and fake("sì") == 1.0)
    finally:
        R.upstream_json = saved
        R._judge_cache.clear()


def sentence_rewrite_touches_only_the_flagged_lines():
    """The targeted rewrite replaces one sentence and leaves the rest alone.

    A whole-answer rewrite is what made `synthweb` cost 183 s of a 320 s turn
    (measured on the board, 9 Dec 2026) and it re-types the sentences that were
    already supported - the exact way a "repair" turns into a downgrade. This
    pins the contract: numbered reply, one line per flagged sentence, DROP
    removes the sentence, everything else is byte-identical.
    """
    handler = R.Handler.__new__(R.Handler)
    first = ("Il fornitore del contratto 42 è ACME [S1].\n"
             "Il corriere è Bartolini [S2].\n"
             "La consegna è il 14 marzo [S1].")
    items = [{"id": "S1", "source": "",
              "text": "Il contratto n. 42 ha come fornitore ACME S.p.A."},
             {"id": "S2", "source": "", "text": "La consegna è prevista il 12 marzo."}]
    reply = json.dumps({"choices": [{"message": {"content":
             "1. Il corriere non è indicato dall'evidenza.\n"
             "2. La consegna è il 12 marzo [S1]."}}]}).encode()

    class _Resp:
        def read(self):
            return reply

    class _Conn:
        def request(self, *a, **k):
            pass

        def getresponse(self):
            return _Resp()

        def close(self):
            pass

    handler._upstream = lambda *a, **k: (_Conn(), {})
    out = handler._repair_sentences(first, items,
                                    ["Il corriere è Bartolini [S2]",
                                     "La consegna è il 14 marzo [S1]"],
                                    "tool", "/v1/chat/completions")
    return (out is not None
            and "ACME" in out                      # supported line untouched
            and "Bartolini" not in out             # flagged line replaced
            and "14 marzo" not in out and "12 marzo" in out)


def ledger_guard_catches_slug():
    """The slug's 648 and a class A for a class-D Bosch are inventions."""
    bad = set(R._invented(DRYER_BAD, DRYER_LEDGER))
    return ({"648 cm", "€649", "class A"} <= bad
            and any("brand/bosch" in item for item in bad))


def ledger_guard_passes_record():
    """A line copied from its own record is not an invention."""
    return R._invented(DRYER_FAITHFUL, DRYER_LEDGER) == []


def ledger_guard_drops_line():
    """The fabricated product lines go, the honest header stays."""
    kept, dropped = R._drop_invented_lines(DRYER_BAD, DRYER_LEDGER)
    return dropped == 2 and kept.strip() == "No model meets the requirements."


def ledger_guard_no_price_contradiction():
    """A record with 759,08 € cannot be described as "no price"."""
    return "no price" in R._invented(
        "LG RH80V9AVHN — no price — MediaWorld", DRYER_LEDGER)


def ledger_fallback_is_user_facing():
    """The last resort is a data block, not field syntax and machine ids."""
    text = R.ledger_fallback(DRYER_LEDGER)
    return ("request:" not in text and "[S" not in text
            and "EUR 759.08" in text
            and text.startswith("Non ho potuto"))


def ledger_fallback_english():
    text = R.ledger_fallback(DRYER_LEDGER.replace(
        "Cerca le asciugatrici compatte e dimmi il prezzo", "Find compact dryers"))
    return text.startswith("The answer could not be verified")


def repeated_line_dropped():
    """The smartwatch degeneration: the same paragraph twice in one answer."""
    line = "Asciugatrice LG RH80V9AVHN, 8 kg, class C, profondità 66 cm."
    return R.drop_repeated_lines(line + "\n" + line).count("profondità") == 1


def _without_classifier(fn):
    """Run `fn` while `classify` names nothing, as when the classifier is down.

    `ROUTER_CLASSIFIER=0` is a supported mode, and a timeout or a cached failure
    leaves the same hole: the model call that names the language answered
    nothing. The fixed sentences must not change language because of it.
    """
    saved = R.classify
    R.classify = lambda question: None
    try:
        return fn()
    finally:
        R.classify = saved


def _with_classifier_reply(content, fn):
    """Run `fn` while the classifier model answers `content` verbatim.

    The only way to pin what a model wrote, including the reply that is not the
    JSON it was asked for. `classify` caches verdicts, so the cache is cleared
    around the call.
    """
    saved = R.upstream_json
    R.upstream_json = lambda *args, **kwargs: {
        "choices": [{"message": {"content": content}}]}
    R._class_cache.clear()
    try:
        return fn()
    finally:
        R.upstream_json = saved
        R._class_cache.clear()


def _clock_context_twice():
    saved = R.CLOCK.ENABLED
    R.CLOCK.ENABLED = True
    try:
        q = "Cosa è successo oggi?"
        once = R.with_clock_context(
            {"messages": [{"role": "user", "content": q}]}, q)
        twice = R.with_clock_context(once, q)
        return (len(once["messages"]) == 2 and len(twice["messages"]) == 2
                and twice["messages"][0]["content"].startswith("Current date:"))
    finally:
        R.CLOCK.ENABLED = saved


TOOLS = [{"type": "function",
          "function": {"name": "t%d" % i, "description": d,
                       "parameters": {"type": "object",
                                      "properties": {"q": {"type": "string"}}}}}
         for i, d in enumerate(["calculate an arithmetic expression",
                                "search the public web",
                                "list files in a directory",
                                "store a memory note",
                                "send a telegram message",
                                "read an image"])]


def _fake_upstream(sink):
    """Stands in for the embedding server: records the body, answers with vectors
    — and with the tokenizer's count, at the ratio measured on the board on
    2 Dec 2026 (13 440 chars of Italian are 4 294 tokens, 3.14 chars/token, not
    the 3.5 the estimator assumes)."""
    def stub(path, payload=None, timeout=120.0):
        sink.append((path, payload))
        if "tokenize" in path:
            return {"tokens": [0] * int(len(payload.get("content") or "") / 3.14)}
        return {"data": [{"embedding": [0.0, 1.0]} for _ in payload["input"]]}
    return stub


def _raising_embed(texts):
    raise RuntimeError("HTTP 400: exceed_context_size_error")


def embed_body_fits():
    """The bug this battery guards (2 Dec 2026): `embed()` sent a text longer
    than the embedding window, llama.cpp answered 400, the exception escaped
    `do_POST` and Open WebUI got a closed socket. Nothing on the embedding wire
    may be bigger than the window the server has."""
    sink = []
    real, R.upstream_json = R.upstream_json, _fake_upstream(sink)
    try:
        R.embed(["bilancio " * 6000, "ciao"])
    finally:
        R.upstream_json = real
    window = R.BUDGET.CTX["embedding-model"]
    path, sent = sink[-1]
    if not path.endswith("/v1/embeddings") or len(sent["input"]) != 2:
        return False
    # judged with the ratio measured on the board, not the one estimated: the
    # estimate alone leaves a 13 440-char Italian text at 4 294 real tokens
    return all(len(t) / 3.14 <= window for t in sent["input"]) \
        and len(sent["input"][0]) < 54000 \
        and "prompt budget" in sent["input"][0]


def embedding_route_input_fits():
    """The public route, not only the router's own `embed()`.

    Measured on the board, 4 Dec 2026: `POST /v1/embeddings` with one 24 002-token
    passage was forwarded as-is and llama.cpp answered
    `400 exceed_context_size_error` against its 4 096-token window. `embed()` had
    been fitted on 2 Dec; the route the router exposes had not been. The OpenAI
    schema allows a string, an array of strings and token-id arrays, and llama.cpp
    applies n_ctx per input (measured: 1 500 inputs / 4 500 tokens -> 200), so the
    bound is per element and short elements must stay untouched.
    """
    sink = []
    real, R.upstream_json = R.upstream_json, _fake_upstream(sink)
    try:
        single, cut = R.fit_embedding_input("bilancio " * 12000)
        batch, batch_cut = R.fit_embedding_input(["ciao", "bilancio " * 12000])
        short, short_cut = R.fit_embedding_input(["ciao", "mondo"])
        ids, ids_cut = R.fit_embedding_input([7] * 9000)
    finally:
        R.upstream_json = real
    window = R.BUDGET.CTX["embedding-model"]
    target = window - R.BUDGET.SAFETY
    return (cut > 0 and len(single) < 96000 and "prompt budget" in single
            and len(single) / 3.14 <= target
            and batch_cut > 0 and batch[0] == "ciao" and len(batch) == 2
            and len(batch[1]) / 3.14 <= target
            and short_cut == 0 and short == ["ciao", "mondo"]
            and ids_cut == 9000 - target and len(ids) == target)


def embedding_dimensions_are_honoured():
    """`dimensions` is Matryoshka truncation, not a suggestion to ignore.

    Measured on the board, 8 Dec 2026: `POST /v1/embeddings` with
    `"dimensions": 8` answered a 1024-float vector — llama.cpp drops the field,
    and the router forwarded the body untouched. A client that sized an index
    column or a DB vector on 8 got 128x the width it asked for, silently.
    Qwen3-Embedding is trained for Matryoshka, so the honest answer is the
    leading prefix, renormalised: here 0.3/0.4 must become 0.6/0.8.
    """
    payload = {"object": "list", "data": [
        {"object": "embedding", "index": 0,
         "embedding": [0.6, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
        {"object": "embedding", "index": 1,
         "embedding": [0.3, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}]}
    out = json.loads(R.shape_embeddings(json.dumps(payload).encode(), 2))
    first, second = out["data"][0]["embedding"], out["data"][1]["embedding"]
    return (len(first) == 2 and len(second) == 2
            and abs(first[0] - 0.6) < 1e-9 and abs(first[1] - 0.8) < 1e-9
            and abs(second[0] - 0.6) < 1e-9 and abs(second[1] - 0.8) < 1e-9)


def embedding_dimensions_cannot_grow():
    """A width the model does not produce is a 400, never a padded vector."""
    payload = {"data": [{"embedding": [0.6, 0.8]}]}
    try:
        R.shape_embeddings(json.dumps(payload).encode(), 1024)
    except ValueError:
        return True
    return False


def embedding_body_is_untouched_without_dimensions():
    """No `dimensions` (or the model's own width): byte-identical body."""
    for raw in (b'{"data": [{"embedding": [0.1, 0.2, 0.3]}]}',
                b'{"error": {"message": "x"}}'):
        if R.shape_embeddings(raw) is not raw:
            return False
        if R.shape_embeddings(raw, 3) is not raw:
            return False
    return True


def embedding_base64_keeps_working_with_dimensions():
    """`encoding_format: base64` and `dimensions` together: a shorter payload."""
    import base64 as b64
    import struct
    vec = [0.6, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    encoded = b64.b64encode(struct.pack("<8f", *vec)).decode()
    payload = {"data": [{"embedding": encoded}]}
    out = json.loads(R.shape_embeddings(json.dumps(payload).encode(), 2, "base64"))
    value = out["data"][0]["embedding"]
    if not isinstance(value, str):
        return False
    floats = struct.unpack("<2f", b64.b64decode(value))
    return (len(floats) == 2 and abs(floats[0] - 0.6) < 1e-6
            and abs(floats[1] - 0.8) < 1e-6)


def proxy_prefix_is_not_an_id():
    """Measured on the board, 4 Dec 2026: the router returned

        404 {"message": "no router for requested model"}

    for `cheap/auto`, the id a client sees when its OpenAI connection carries a
    prefix. The prefix is not part of the id: the suffix names a route or a
    llama-swap model. The last case pins that a typo is not silently mapped onto
    a different model -- an unknown suffix must still 404.
    """
    cases = {
        "cheap/auto": "auto",
        "CHEAP/AUTO": "auto",
        "cheap/fast": "fast",
        "cheap/assistant": "assistant",
        "cheap/vision-docs": "vision-docs",
        "cheap/embedding-model": "embedding-model",
        # `rag` is no longer a route: the 4B `tool` tier is synth/reason/extract.
        # A prefixed id whose suffix names nothing stays unknown, not mapped.
        "cheap/rag": "cheap/rag",
        "team/cheap/auto": "auto",
        "auto": "auto",
        "chat": "chat",
        "cheap/not-a-model": "cheap/not-a-model",
        "acme/v2/unknown": "acme/v2/unknown",
    }
    return all(R.bare_model(name) == want for name, want in cases.items())


def select_survives_a_broken_embedding():
    """A measuring call that fails may cost the ranking, never the request."""
    kept, dropped = G.select_tools(TOOLS, "quanto fa 2+2?", _raising_embed, 4, {"t3"})
    names = {(t.get("function") or t).get("name") for t in kept}
    return len(kept) == 4 and len(dropped) == 2 and names >= {"t3"}


def select_lexical_fallback_is_relevant():
    kept, _ = G.select_tools(TOOLS, "send a telegram message now", _raising_embed, 4)
    names = {(t.get("function") or t).get("name") for t in kept}
    return "t4" in names and len(kept) == 4


def select_query_is_capped():
    """The selector's question is clipped to its working budget; the schemas it
    is compared against are not (they are already short)."""
    seen = []

    def rec(texts):
        seen.append(list(texts))
        return [[0.0, 1.0] for _ in texts]

    G.select_tools(TOOLS, "bilancio " * 1200, rec, 4)
    one = [c for c in seen if len(c) == 1]
    q = one[-1][0] if one else ""
    return (len(q) <= G.MAX_QUERY_CHARS + 200 and "prompt budget" in q
            and len(seen[0]) == len(TOOLS)
            and all(len(b) < G.MAX_QUERY_CHARS for b in seen[0]))


def embed_reuses_vectors_for_the_same_text():
    """The tool surface re-embeds its schemas on every turn.

    Measured on the board, 7 Dec 2026: a 31-schema turn spent 22.1 s in the
    routing phase, ~21 s of it embedding the same blurbs it had embedded on the
    reply before. The exact-text cache must serve the second call with no
    upstream request and send only the new text on the third, keeping
    duplicates and input order intact.
    """
    calls = []
    real = R.upstream_json

    def fake(path, payload=None, timeout=120.0):
        calls.append(list(payload["input"]))
        return {"data": [{"embedding": [float(len(t)), 1.0]}
                         for t in payload["input"]]}

    R.upstream_json = fake
    R.clear_embed_cache()
    try:
        a = R.embed(["alpha", "beta", "alpha"])
        b = R.embed(["alpha", "beta"])
        c = R.embed(["alpha", "gamma"])
    finally:
        R.upstream_json = real
        R.clear_embed_cache()
    return (a == [[5.0, 1.0], [4.0, 1.0], [5.0, 1.0]]
            and b == a[:2]
            and calls == [["alpha", "beta"], ["gamma"]]
            and c == [[5.0, 1.0], [5.0, 1.0]])


def window_limited_target_is_measured():
    """The window-limited tiers are counted, the cap-limited ones are not.

    Measured on the board, 7 Dec 2026: a 44 157-char Italian paste was classed
    as extraction, fitted to 3 703 tokens for `extract`'s 4 096 window and
    reached llama.cpp as 4 592 — `400 exceed_context_size_error`, the one answer
    the budget exists to prevent. `tokenizer_cap` is the fix and it had no case:
    the estimate is 3.5 chars/token, dense Italian is ~2.9, so on `chat` the
    4 096 cap sits far below the window and measuring would be wasted work,
    while on `extract` the window IS the target and the guess has no room.
    """
    raw = json.dumps({"model": "auto", "max_tokens": 64, "messages": [
        {"role": "user",
         "content": ("Fattura elettronica del 03/12/2026, fornitore Energia "
                     "Verde Srl, totale documento 118,75 euro. ") * 500}]}).encode()
    body = json.loads(raw)
    est = R.BUDGET.estimate(body)
    target = R.BUDGET.target_for(body, R.BUDGET.CTX["extract"], "extract")
    assert est > target, (est, target)          # the paste is genuinely too big
    calls, real = [], R.token_count

    def fake(model, text):
        calls.append(model)
        return int(est * 1.240)                 # the board's measured ratio

    R.token_count = fake
    try:
        extract = R.tokenizer_cap(raw, "extract")
        chat = R.tokenizer_cap(raw, "chat")     # the cap binds, not the window
    finally:
        R.token_count = real
    if calls != ["extract"] or chat is not None:
        return False
    if extract != R.BUDGET.correct_target(target, est, int(est * 1.240)):
        return False
    # a tokenizer that agrees with the estimator never tightens anything
    R.token_count = lambda model, text: est
    try:
        honest = R.tokenizer_cap(raw, "extract")
    finally:
        R.token_count = real
    return extract < target and honest is None


def a_cold_tier_waits_for_the_load_it_started():
    """A count that starts a load must outlive that load, not abort inside it.

    Measured on the board, 16 Dec 2026, on the first image turn of a session:
    llama-swap logged `POST /upstream/vision/tokenize 499 26.8 s` — the router's
    flat 10 s timeout closed a connection that its own call had started a 26 s
    load for (load 17:47:28 -> `model loaded` 17:47:54) — so `tokenizer_cap`
    returned None and the body was fitted by the 3.5-chars-per-token estimate on
    exactly the turn the window count exists for. The same call on the loaded
    tier answered `200`, 28 tokens, in 1.1 ms. The load is paid either way (the
    turn needs the tier), so the count waits for it: `upstream_ready` reads
    llama-swap's own `/running` and only a tier that is not up gets the longer
    bound.
    """
    raw = json.dumps({"model": "auto", "max_tokens": 64, "messages": [
        {"role": "user",
         "content": ("Fattura elettronica del 03/12/2026, fornitore Energia "
                     "Verde Srl, totale documento 118,75 euro. ") * 400}]}).encode()
    body = json.loads(raw)
    est = R.BUDGET.estimate(body)
    target = R.BUDGET.target_for(body, R.BUDGET.CTX["vision"], "vision")
    assert est > target, (est, target)      # the paste is genuinely too big
    waited, real = [], R.upstream_json

    def fake(path, payload=None, timeout=120.0):
        if path == "/running":
            return {"running": [{"model": "vision", "state": "starting"}]}
        if path.endswith("/tokenize"):
            waited.append(timeout)
            if timeout <= 10:               # the load it started is still running
                raise TimeoutError("timed out")
            return {"tokens": [0] * int(est * 1.240)}
        raise AssertionError(path)

    R.upstream_json = fake
    try:
        cold = R.tokenizer_cap(raw, "vision")
    finally:
        R.upstream_json = real
    return (waited == [R.TOKENIZE_COLD_TIMEOUT] and cold is not None
            and cold < target)


def a_loaded_tier_keeps_the_short_timeout():
    """The long bound belongs to a cold tier only: a loaded one that does not
    answer in 10 s is broken, and waiting 90 s for it would cost the turn.

    An upstream that cannot be read at all (`/running` raising, or answering a
    shape this router does not know) is not cold either — the same rule as the
    verifier's: a measurement that cannot run must cost the measurement, never
    the answer.
    """
    seen, real = [], R.upstream_json

    def ready(path, payload=None, timeout=120.0):
        if path == "/running":
            return {"running": [{"model": "vision", "state": "ready"}]}
        seen.append(timeout)
        raise TimeoutError("timed out")

    def unreadable(path, payload=None, timeout=120.0):
        if path == "/running":
            raise OSError("connection refused")
        seen.append(timeout)
        raise TimeoutError("timed out")

    def unknown_shape(path, payload=None, timeout=120.0):
        if path == "/running":
            return {"data": []}             # not llama-swap's /running
        seen.append(timeout)
        raise TimeoutError("timed out")

    R.upstream_json = ready
    try:
        warm = R.token_count("vision", "x")
    finally:
        R.upstream_json = real
    R.upstream_json = unreadable
    try:
        blind = R.token_count("vision", "x")
    finally:
        R.upstream_json = real
    R.upstream_json = unknown_shape
    try:
        odd = R.token_count("vision", "x")
    finally:
        R.upstream_json = real
    return (warm is None and blind is None and odd is None
            and seen == [R.TOKENIZE_TIMEOUT] * 3)


def tool_choice_required_is_actionable():
    """`tool_choice: required` means a call, and the router has to name it.

    Measured on the board, 8 Dec 2026: `"required"` with two schemas on a prose
    question came back as a prose answer with no `tool_calls` — llama-server
    parses the field and does nothing with it. The vocabulary has to be read in
    every shape an SDK sends (`"required"`, `"any"`, `{"type": "required"}`),
    and when no intent rule matches, the first schema is what this template
    calls anyway for an ambiguous choice.
    """
    on = [{"tool_choice": "required"}, {"tool_choice": " any "},
          {"tool_choice": {"type": "required"}}]
    off = [{"tool_choice": "auto"}, {"tool_choice": "none"},
           {"tool_choice": {"type": "function", "function": {"name": "x"}}}, {}]
    if not all(R.tool_choice_required(b) for b in on):
        return False
    if any(R.tool_choice_required(b) for b in off):
        return False
    tools = [{"type": "function", "function": {"name": "mcp-tools-lite_web_search"}},
             {"type": "function", "function": {"name": "get_weather"}}]
    return (R.first_tool_name(tools) == "mcp-tools-lite_web_search"
            and R.first_tool_name([{"function": {"name": "bare"}}]) == "bare"
            and R.first_tool_name([]) is None)


def advertised_catalogue_is_public():
    """GET /v1/models advertises `auto` and `embedding-model`, nothing else.

    Measured on the board, 7 Dec 2026: the router forwarded llama-swap's whole
    catalogue, so Open WebUI's picker offered `chat`, `tool`, `rag`, `deep`,
    `extract`, `vision` — ids that bypass every routing decision when selected.
    Both entries are synthesised from the router's own template, so the
    upstream object never reaches the client verbatim (it named llama-swap and
    advertised tools on the embedder) and the upstream body is not mutated.
    """
    embed = {"id": "embedding-model", "context_length": 4096}
    upstream = [{"id": "chat"}, embed, {"id": "rag"}, {"id": "vision"}]
    out = R.public_catalogue({"object": "list", "data": upstream})
    return ([m["id"] for m in out["data"]] == ["auto", "embedding-model"]
            and out["data"][1] is not embed
            and out["data"][1].get("supported_parameters") == ["input", "encoding_format", "dimensions"]
            and out.get("object") == "list"
            and [m["id"] for m in upstream] == ["chat", "embedding-model", "rag", "vision"])


def advertised_catalogue_always_has_auto():
    """An empty, missing or malformed upstream body still lists the orchestrator.

    `auto` and the always-resident embedder are synthesised, so the two ids a
    client needs are never missing; the `auto` entry has to claim the two
    capabilities the router may route to, and the embedder only its own.
    """
    for upstream in ({}, {"data": None}, {"data": [{"id": "chat"}]}, None):
        out = R.public_catalogue(upstream)
        ids = [m.get("id") for m in out["data"]]
        auto = out["data"][0]
        cap = auto.get("capabilities") or {}
        embed = out["data"][1].get("capabilities") or {}
        if (ids != ["auto", "embedding-model"]
                or not cap.get("function_calling") or not cap.get("vision")
                or cap.get("embeddings")
                or not embed.get("embeddings") or embed.get("function_calling")):
            return False
    return True


# (name, callable, expected, note)
# Bodies for the routing cases at the bottom: the measured shape of an Open WebUI
# multimodal agent turn — schemas attached, a call issued, its result handed back.
_IMG_PART = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
IMG_LOOP_BODY = {
    "model": "auto", "tools": TOOLS,
    "messages": [
        {"role": "user", "content": ["What colour is the top half?", _IMG_PART]},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "t1", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "{\"ok\": true}"},
        {"role": "user", "content": ["Now answer: what colour is the top half?",
                                     _IMG_PART]},
    ]}
IMG_LOOP_AWAITING = {
    "model": "auto", "tools": TOOLS,
    "messages": [
        {"role": "user", "content": ["Describe the image.", _IMG_PART]},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "t1", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "{\"ok\": true}"},
    ]}
TEXT_LOOP_AWAITING = {
    "model": "auto", "tools": TOOLS,
    "messages": [
        {"role": "user", "content": "What is 2+2? Use the calculator."},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "t0", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "{\"result\": 4}"},
    ]}
# A long reasoning turn with no tools and no image: the body that used to reach
# `deep` when ROUTER_DEEP_TIER=1. Distinct client IP so no sticky entry from the
# other routing cases can short-circuit the decision.
# A prose question with the MCP surface attached and `tool_choice: "required"`: the
# client demands a call, so intent-based routing must not win. Same body with
# `"auto"` exercises the other side of the rule.
TOOL_CHOICE_REQUIRED_BODY = {
    "model": "auto", "tools": TOOLS, "tool_choice": "required",
    "messages": [{"role": "user", "content": "Spiega cosa sono i gatti."}],
}
TOOL_CHOICE_AUTO_BODY = dict(TOOL_CHOICE_REQUIRED_BODY, tool_choice="auto")

DEEP_REASONING_BODY = {
    "model": "auto",
    "messages": [{"role": "user", "content": (
        "Spiega passo per passo come funziona l'architettura di un database "
        "distribuito, i trade-off tra consistenza e disponibilità e la "
        "complessità delle operazioni di scrittura in un sistema partizionato.")}],
}


def auto_stays_off_a_disabled_deep():
    """A long reasoning turn must not target a tier the config turned off.

    Measured on the board, 7 Dec 2026: with ROUTER_DEEP_TIER=1 this body loaded
    the 4B `deep` tier next to the 8.6 GB core set, drove zram to 100 % and
    earlyoom SIGTERMed it. The flag has to keep `auto` off it.
    """
    prev = R.DEEP_ENABLED
    R.DEEP_ENABLED = False
    try:
        return R.decide(DEEP_REASONING_BODY, {}, "192.0.2.77")[0] != "deep"
    finally:
        R.DEEP_ENABLED = prev


# Turn five of the measured thread: the user asks for a summary of what the
# assistant knows about them. It used to be answered with the fixed
# self-description (the capability gate matched "che sai"), and on a sticky
# `fast` session it ended with "Sono un LFM (Liquid Foundation Model)".
MEMORY_BODY = {"model": "auto", "messages": [
    {"role": "user", "content": "Mi chiamo Marco, lavoro come bibliotecario a Trento."},
    {"role": "assistant", "content": "Piacere, Marco."},
    {"role": "user", "content": "Riassumi in due righe tutto quello che sai di me."},
]}


# The tool battery's `mem` case, as the router sees it.
SAVE_WITH_TOOLS = {"model": "auto", "messages": [
    {"role": "user", "content": "Ricordati che il mio provider LLM preferito è Groq."}],
    "tools": [{"type": "function", "function": {
        "name": "save_memory", "description": "Store a durable preference.",
        "parameters": {"type": "object", "properties": {"content": {"type": "string"}}}}}]}


# A thread that opened with a greeting and now carries a real question. The
# greeting is what the old rules read: `_decide_cold` judged chit-chat and
# trivia on the concatenation of every message, so "ciao" in the history sent
# the question below to `fast` (16-token thought) even after a sticky route had
# already been re-decided to `assistant`.
A_CHATTY_THREAD_THEN_A_QUESTION = {"model": "auto", "messages": [
    {"role": "user", "content": "ciao!"},
    {"role": "assistant", "content": "Ciao! Come posso aiutarti oggi?"},
    {"role": "user", "content": "Quali sono i tre fiumi più lunghi d'Europa?"},
]}
A_CHATTY_THREAD_THEN_A_FOLLOWUP = {"model": "auto", "messages": [
    {"role": "user", "content": "ciao!"},
    {"role": "assistant", "content": "Ciao! Come posso aiutarti oggi?"},
    {"role": "user", "content": "E come stai?"},
]}


# The other half of the same mistake: a code block or a design word *anywhere in
# the thread* promoted every later sentence to the thinking tier. Measured on the
# board, 8 Dec 2026: "grazie mille, chiarissimo" after a Python block reached
# `reason`/code and "grazie, molto chiaro" after "spiega passo per passo
# l'architettura" reached `reason`/reasoning — minutes on a six-word thank-you.
# A live thread keeps its tier through the sticky route, not through this rule.
_CODE_THREAD_THEN_A_THANKS = {"model": "auto", "messages": [
    {"role": "user", "content": "puoi spiegarmi questo codice?"},
    {"role": "assistant", "content": "Certo:\n```python\nfor i in range(10):\n    print(i)\n```\nStampa i numeri da 0 a 9."},
    {"role": "user", "content": "grazie mille, chiarissimo"},
]}
_REASON_THREAD_THEN_A_THANKS = {"model": "auto", "messages": [
    {"role": "user", "content": "spiega passo per passo l'architettura del protocollo TCP"},
    {"role": "assistant", "content": "Il protocollo TCP separa i ruoli in quattro livelli e "
                                     "il trade-off principale è fra affidabilità e latenza."},
    {"role": "user", "content": "grazie, molto chiaro"},
]}
# The positive controls: the tier is still chosen when the *turn* is the job.
_CODE_TURN = {"model": "auto", "messages": [
    {"role": "user", "content": "Questo codice Python non compila, come mai?\n"
                                "```python\nfor i in range(10)\n    print(i)\n```"}]}
_STEP_BY_STEP_TURN = {"model": "auto", "messages": [
    {"role": "user", "content": "Spiega passo per passo come funziona il protocollo TCP e "
                                "perché il three-way handshake è necessario, con un esempio "
                                "concreto di connessione."}]}


def _cold_of(body: dict):
    msgs = body["messages"]
    return R._decide_cold(msgs, R.message_text(msgs), body)


def decide_after(route: str, body: dict, ip: str):
    """`decide` for a body whose session already remembers `route`."""
    key = R.session_key({}, body, ip)
    R.sticky_put(key, route)
    try:
        return R.decide(body, {}, ip)
    finally:
        R.sticky_drop(key)


def memory_question_routes_to_assistant():
    return R.decide(MEMORY_BODY, {}, "192.0.2.9")[:2] == ("assistant", "memory")


def memory_question_leaves_a_sticky_fast_session():
    """Stickiness is a model choice; the thread instruction wins over it."""
    key = R.session_key({}, MEMORY_BODY, "192.0.2.9")
    R.sticky_put(key, "fast")
    try:
        return R.decide(MEMORY_BODY, {}, "192.0.2.9")[:2] == ("assistant", "memory")
    finally:
        R.sticky_drop(key)


# A short "summarize this sentence" wrapped in the kind of long system prompt a
# client sends on every turn. Measured on the board, 7 Dec 2026: the same 11-word
# request routed `assistant`/default without a system prompt and
# `reason`/summarize-long with a neutral 3.7 kB one, because the branch measured
# the whole concatenation (`text`) instead of the user's turn (`ask`).
_SHORT_SUMMARIZE = "Riassumi in una frase: Il gatto dorme sul divano tutto il giorno."
_LONG_WRAPPER = ("You are a helpful assistant integrated with a tool surface. "
                 * 60).strip()
_LONG_USER_SUMMARIZE = ("Riassumi in una frase:\n"
                        + "Questa è una riga di riempimento con parole ripetute "
                          "per allungare il contesto. " * 120)


def summarize_short_turn_ignores_wrapper():
    """A long system prompt must not make a short summarize a long one."""
    msgs = [{"role": "system", "content": _LONG_WRAPPER},
            {"role": "user", "content": _SHORT_SUMMARIZE}]
    text = R.message_text(msgs)
    return R._decide_cold(msgs, text, {"messages": msgs})[1] != "summarize-long"


def summarize_long_user_turn_stays_off_the_thinking_tier():
    """A genuinely long pasted document is summarised by the fast tier.

    It used to be promoted to `reason` (Qwen3-1.7B, a 256-token thought, a
    768-token answer). Measured on the board, 8 Dec 2026, the same ~26 kB
    document: 428.4 s for 340 tokens on `reason`, against 79.1 s for 135
    tokens on `chat` with the same prompt. A summary is a restatement, and
    the classifier's own CLASS_ROUTES has always sent `summarize` to
    `assistant`; only this keyword rule disagreed.
    """
    msgs = [{"role": "user", "content": _LONG_USER_SUMMARIZE}]
    text = R.message_text(msgs)
    route, why = R._decide_cold(msgs, text, {"messages": msgs})
    return why == "summarize-long" and route == "assistant"


# --- a number the question carried is a premise, not an invented figure ------
# Measured on the board, 8 Dec 2026: the correct gs-grounded answer ("Nel 1991,
# La ruota della fortuna era condotta da Mike Bongiorno") was flagged 2/3
# unsupported and got a false "> verifica" caveat, because 1991 came from the
# question and not from the snippet. The verifier must not hold the user's own
# number against the claim, but a date in neither the question nor the evidence
# is still an invention. The stub embed maps every text to one vector, so the
# similarity gate always passes and the number rule is what each case measures.
VERIFY_EVIDENCE = [{"id": "S1", "source": "https://example.test/ruota",
                    "text": "Mike Bongiorno presentò il programma a partire dal "
                            "1989 per quattordici edizioni fino al 2003."}]
VERIFY_QUESTION = ("Rispondi solo in base ai risultati: chi conduceva La ruota "
                   "della fortuna nel 1991?")


def _unity_embed(texts):
    return [[1.0, 0.0] for _ in texts]


# The tool surface Open WebUI sends with the MCP proxy connected: two meta-tools
# and four flat ones. The pair rule is about names, so the descriptions stay
# irrelevant to every assertion below.
PAIR_TOOLS = [{"type": "function", "function": {"name": name, "description": name}}
              for name in ("mcp-tools-lite_find_tool", "mcp-tools-lite_run_tool",
                           "mcp-tools-lite_web_search", "get_weather",
                           "save_memory", "query_vector_db")]


def _dead_embed(texts):
    """The measured failure: the embedder times out, the ranking goes lexical."""
    raise TimeoutError("timed out")


def _busy_lane(attempts_busy):
    """Stand in for llama-swap while a client holds the single embedding lane.

    Measured on the board, 8 Dec 2026: a second request while the first is in
    flight gets HTTP 429 `concurrency_limit` in 193 µs. After `attempts_busy`
    refusals the lane is free and answers properly. Returns (stub, calls).
    """
    calls = []

    def stub(path, payload=None, timeout=120.0):
        calls.append(round(timeout, 1))
        if len(calls) <= attempts_busy:
            raise urllib.error.HTTPError(path, 429, "Too many requests", {}, None)
        return {"data": [{"embedding": [0.0, 1.0]} for _ in payload["input"]]}
    return stub, calls


def _embed_through(stub, texts=("alpha", "beta")):
    """One `R.embed` call with `stub` as the upstream; returns (result, calls)."""
    saved = R.upstream_json
    R.upstream_json = stub
    R.clear_embed_cache()
    started = time.time()
    try:
        out = R.embed(list(texts))
        return out, round(time.time() - started, 2)
    finally:
        R.upstream_json = saved
        R.clear_embed_cache()


def _embed_rides_out_a_busy_lane():
    stub, calls = _busy_lane(2)
    out, elapsed = _embed_through(stub)
    return len(out) == 2 and len(calls) == 3 and elapsed < 5, (len(out), calls, elapsed)


def _embed_explicit_timeout_wins():
    """The warm loop's load budget is not the measurement deadline."""
    stub, calls = _busy_lane(0)
    saved = R.upstream_json
    R.upstream_json = stub
    R.clear_embed_cache()
    try:
        R.embed(["alpha"], timeout=300)
    finally:
        R.upstream_json = saved
        R.clear_embed_cache()
    return calls == [300.0]


def _embed_stops_after_two_retries():
    stub, calls = _busy_lane(99)
    try:
        _embed_through(stub)
        return False, "no error"
    except urllib.error.HTTPError as exc:
        return exc.code == 429 and len(calls) == 3, (exc.code, calls)


def verify_accepts_question_number():
    r = G.verify("Nel 1991, La ruota della fortuna era condotta da Mike Bongiorno.",
                 VERIFY_EVIDENCE, _unity_embed, 0.55, question=VERIFY_QUESTION)
    return r["ratio"] == 1.0


def verify_rejects_invented_number():
    r = G.verify("Nel 1936, La ruota della fortuna era condotta da Mike Bongiorno.",
                 VERIFY_EVIDENCE, _unity_embed, 0.55, question=VERIFY_QUESTION)
    return r["ratio"] < 1.0


# --- the second hop a snippet cannot replace (router/webread.py) --------------
# Open WebUI, 10 Dec 2026: one `web_search` whose snippets named a guide but not a
# single model, then two honest refusals. These pin the hop and its two limits:
# once per request, never into a search engine's own result page.

WEB_TOOLS = [{"type": "function", "function": {"name": "mcp-tools-lite_web_search"}},
             {"type": "function", "function": {
                 "name": "mcp-tools-lite_web_url_read",
                 "parameters": {"type": "object",
                                "properties": {"url": {}, "maxLength": {}}}}}]


def web_hop_skips_evidence_payloads():
    """A payload that cites two links is evidence, not a result list."""
    payload = ("il corriere del contratto 99 e' ACME secondo https://a.it/x "
               "e anche https://b.it/y lo conferma")
    return WR.state(_web_msgs(payload), "q", WEB_TOOLS) is None


def web_hop_asks_for_the_whole_article():
    """The 4000-char default stopped at the heading before the models."""
    hop = WR.state(_web_msgs(), "q", WEB_TOOLS)
    return bool(hop and hop["args"].get("maxLength") == WR.READ_CHARS)


def _web_msgs(content="1. Guida https://www.aranzulla.it/smartwatch-pressione.html\n"
                     "2. Altro https://example.org/pressione"):
    return [{"role": "user", "content": "quale smartwatch misura la pressione?"},
            {"role": "assistant", "tool_calls": [
                {"id": "c1", "function": {"name": "mcp-tools-lite_web_search",
                                          "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": content}]


def web_hop_reads_the_first_link():
    hop = WR.state(_web_msgs(), "quale smartwatch?", WEB_TOOLS)
    return bool(hop and hop["name"].endswith("web_url_read")
                and hop["args"]["url"].startswith("https://www.aranzulla.it/"))


def web_hop_happens_once():
    msgs = _web_msgs() + [
        {"role": "assistant", "tool_calls": [{"id": "c2", "function": {
            "name": "mcp-tools-lite_web_url_read", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c2", "content": "l'articolo"}]
    return WR.state(msgs, "q", WEB_TOOLS) is None


def web_hop_skips_linkless_results():
    return WR.state(_web_msgs("nessun link, solo snippet"), "q", WEB_TOOLS) is None


def web_hop_skips_search_engine_pages():
    return WR.state(_web_msgs("1. https://duckduckgo.com/?q=smartwatch\n"
                              "2. https://duckduckgo.com/?q=pressione"), "q",
                    WEB_TOOLS) is None


def web_hop_needs_a_reader_on_the_surface():
    return WR.state(_web_msgs(), "q", [WEB_TOOLS[0]]) is None


def read_result_keeps_more_text_than_a_listing():
    msgs = [{"role": "assistant", "tool_calls": [
                {"id": "r", "function": {"name": "web_url_read", "arguments": "{}"}},
                {"id": "s", "function": {"name": "web_search", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "r", "content": "x" * 9000},
            {"role": "tool", "tool_call_id": "s", "content": "y" * 9000}]
    R.cap_tool_results(msgs, read_limit=R.READ_RESULT_MAX_CHARS)
    return len(msgs[1]["content"]) > 5000 and len(msgs[2]["content"]) < 2000



def web_force_buying_question():
    """A purchase question with no "cerca" in it still belongs to the web.

    Open WebUI, 10 Dec 2026: the smartwatch question called web_search on one run
    and answered in prose - i.e. the refusal path - on the next.
    """
    tools = [{"type": "function", "function": {"name": "mcp-tools-lite_web_search"}}]
    return R.force_tool(tools, "quale smartwatch nel 2026 misura anche la "
                               "pressione del sangue?")


def web_force_leaves_tech_questions_alone():
    """"qual e' il miglior approccio" is not a purchase: no search."""
    tools = [{"type": "function", "function": {"name": "mcp-tools-lite_web_search"}}]
    return R.force_tool(tools, "qual è il miglior approccio per un router") is None


def page_excerpt_picks_the_relevant_paragraph():
    """The models sat 39 000 chars into the guide: a head slice missed them."""
    real = R.embed
    R.embed = lambda texts, **kw: [[1.0, 0.0] if "pressione" in t else [0.0, 1.0]
                                   for t in texts]
    try:
        # Paragraphs shorter than MIN_EVIDENCE_CHARS are not candidates, so the
        # filler has to look like prose for the selection to have anything to pick.
        filler = ("Questa e' una riga di riempimento della guida che non parla "
                  "di misurazione e serve solo a occupare spazio.\n\n")
        txt = (filler * 60) + (
            "Il Huawei Watch D2 misura la pressione sanguigna con un cinturino.\n\n") + (
            filler * 60)
        out = R.select_excerpt(txt, "quale smartwatch misura la pressione?", 400)
        return "Huawei Watch D2" in out and len(out) <= 800
    finally:
        R.embed = real


def page_excerpt_survives_a_dead_embedder():
    """No embedder is a head slice, not an exception in the request path."""
    real = R.embed

    def boom(*a, **kw):
        raise RuntimeError("embeddings down")

    R.embed = boom
    try:
        out = R.select_excerpt("paragrafo lungo " * 500, "q", 1000)
        return 0 < len(out) <= 2500
    finally:
        R.embed = real


def evidence_ranking_prefers_the_line_that_names_a_model():
    """The page listed the models; cosine kept the line that repeated the question."""
    real = R.embed

    def fake(texts, **kw):
        out = []
        for t in texts:
            out.append([1.0, 0.0] if "pressione" in t else [0.0, 1.0])
        return out

    R.embed = fake
    try:
        items = [{"id": "S1", "text": "guida ai migliori smartwatch per la pressione sanguigna"},
                 {"id": "S2", "text": "### Popglory Smartwatch Uomo Donna: misura la pressione"},
                 {"id": "S3", "text": "cookie banner e footer del sito"}]
        kept, _ = R.compact_items(items, "quale smartwatch misura la pressione?", keep=2)
        return [i["id"] for i in kept] == ["S1", "S2"]
    finally:
        R.embed = real


WEB_SEARCH_TOOLS = [{"type": "function",
                     "function": {"name": "mcp-tools-lite_web_search"}}]


def _follow_msgs():
    return [{"role": "user", "content": "quale smartwatch nel 2026 misura la pressione?"},
            {"role": "assistant", "tool_calls": [
                {"id": "a", "function": {"name": "mcp-tools-lite_web_search",
                                         "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "a",
             "content": "1. Guida\nPopglory, KALINCO https://x.it/g"},
            {"role": "assistant", "content": "I modelli sono Popglory e KALINCO."}]


def followup_searches_for_a_new_entity():
    """'So che esiste un Huawei che lo fa' cannot be answered from the old ledger."""
    got = WR.followup_search(_follow_msgs() + [
        {"role": "user", "content": "So che esiste un Huawei che lo fa"}],
        "So che esiste un Huawei che lo fa", WEB_SEARCH_TOOLS)
    return bool(got and got["name"].endswith("web_search")
                and "Huawei" in got["args"]["query"]
                and "pressione" in got["args"]["query"])


def followup_ignores_a_name_buried_in_a_page():
    """A name at character 39 000 is not evidence: the model reads 2500."""
    page = ("intro della guida senza risposta utile. " * 1000) + " Huawei "
    # A real follow-up: the page is the evidence the answer was built from, the
    # answer follows it, and the new turn comes after the answer.
    msgs = [{"role": "user", "content": "quale smartwatch nel 2026 misura la pressione?"},
            {"role": "assistant", "tool_calls": [
                {"id": "a", "function": {"name": "mcp-tools-lite_web_search",
                                         "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "a", "content": page[:40000]},
            {"role": "assistant", "content": "I modelli sono Popglory e KALINCO."}]
    got = WR.followup_search(msgs + [{"role": "user",
                                      "content": "So che esiste un Huawei che lo fa"}],
                             "So che esiste un Huawei che lo fa", WEB_SEARCH_TOOLS)
    return bool(got and "Huawei" in got["args"]["query"])


def followup_ignores_a_name_only_snippets_mention():
    """A snippet that drops the name is not a page that answers it."""
    msgs = [{"role": "user", "content": "quale smartwatch nel 2026 misura la pressione?"},
            {"role": "assistant", "tool_calls": [
                {"id": "s", "function": {"name": "mcp-tools-lite_web_search",
                                         "arguments": "{}"}},
                {"id": "p", "function": {"name": "mcp-tools-lite_web_url_read",
                                         "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "s",
             "content": "1. Guida https://x.it - anche Huawei citata di passaggio"},
            {"role": "tool", "tool_call_id": "p",
             "content": "# Guida\n\nPopglory P66 e KALINCO P125 misurano la pressione."},
            {"role": "assistant", "content": "I modelli sono Popglory e KALINCO."}]
    got = WR.followup_search(msgs + [{"role": "user",
                                      "content": "So che esiste un Huawei che lo fa"}],
                             "So che esiste un Huawei che lo fa", WEB_SEARCH_TOOLS)
    return bool(got and "Huawei" in got["args"]["query"])


def followup_stays_quiet_when_the_entity_is_known():
    got = WR.followup_search(_follow_msgs() + [
        {"role": "user", "content": "parlami dei Popglory"}],
        "parlami dei Popglory", WEB_SEARCH_TOOLS)
    return got is None


def evidence_prefers_the_newest_reply():
    """A follow-up search is the answer: the old page must not crowd it out."""
    msgs = [{"role": "assistant", "tool_calls": [
                {"id": "p", "function": {"name": "web_url_read", "arguments": "{}"}},
                {"id": "s", "function": {"name": "web_search", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "p",
             "content": "Popglory P66 misura la pressione sanguigna con sensore ottico."},
            {"role": "tool", "tool_call_id": "s",
             "content": "Huawei Watch D2 misura la pressione sanguigna con cinturino."}]
    items = G.evidence_items(msgs)
    kept, _ = R.compact_items(items, "esiste un Huawei che lo fa?", keep=1)
    return len(kept) == 1 and "Huawei" in kept[0]["text"]



def web_expansion_only_for_selection_questions():
    """"quale X" is a selection; "che tempo fa" and a definition are not."""
    return (P.is_selection("quale smartwatch misura la pressione?")
            and P.is_selection("il miglior robot aspirapolvere")
            and not P.is_selection("che tempo fa a Milano")
            and not P.is_selection("spiegami come funziona il TCP"))


def web_expansion_parses_the_model_lines():
    """Two usable lines, or nothing: a half-answer falls back to the model's turn."""
    real = R.upstream_json

    def fake(path, payload=None, timeout=0):
        two = ("smartwatch 2026 misurazione pressione sangue" + chr(10)
               + "2026 smartwatch blood pressure monitor" + chr(10))
        return {"choices": [{"message": {"content": two}}]}

    R.upstream_json = fake
    try:
        got = R.expand_queries("quale smartwatch misura la pressione?")
        ok = len(got) == 2 and "blood pressure" in got[1]
    finally:
        R.upstream_json = real
    return ok


def web_expansion_gives_up_on_one_line():
    real = R.upstream_json

    def fake(path, payload=None, timeout=0):
        one = "solo una query abbastanza lunga" + chr(10)
        return {"choices": [{"message": {"content": one}}]}

    R.upstream_json = fake
    try:
        return R.expand_queries("quale smartwatch?") == []
    finally:
        R.upstream_json = real


def web_expansion_is_bounded():
    """A cold tool tier must not make the question pay a model load."""
    real = R.upstream_json
    seen = {}

    def slow(path, payload=None, timeout=0):
        seen["timeout"] = timeout
        raise TimeoutError("timed out")

    R.upstream_json = slow
    try:
        got = R.expand_queries("quale smartwatch misura la pressione?")
    finally:
        R.upstream_json = real
    return got == [] and 0 < seen.get("timeout", 0) <= 30


def evidence_keeps_the_line_that_names_things():
    """Eight lines of prose and no models: the answer hedges while the names exist."""
    items = [{"id": "S%d" % i, "text": "guida generica su come scegliere un "
                                       "dispositivo adatto alle proprie esigenze",
              "kind": "page"} for i in range(1, 7)]
    items.append({"id": "S7", "kind": "page",
                  "text": "Samsung Galaxy Watch 7, Huawei Watch D2 e Omron HeartGuide "
                          "misurano la pressione sanguigna."})
    kept, _ = R.compact_items(items, "quale smartwatch misura la pressione?", keep=3)
    return any("Huawei" in i["text"] for i in kept)



def evidence_drops_marketplace_listings():
    """A product title is not a source: it hijacked a selection answer."""
    items = [{"id": "S1", "kind": "search", "source": "https://www.amazon.it/dp/X",
              "text": "Nuovo Smartwatch Uomo Salute, ECG HRV BMI AMOLED Nero Pressione"},
             {"id": "S2", "kind": "page", "source": "https://cardilog.app/b",
              "text": "Omron HeartGuide misura la pressione sanguigna."}]
    kept, _ = R.compact_items(items, "quale smartwatch misura la pressione?", keep=3)
    return [i["id"] for i in kept] == ["S2"]


def evidence_for_a_selection_comes_from_the_page():
    """A snippet that points at a marketplace is a product title, not evidence."""
    items = [{"id": "S1", "kind": "search", "source": "https://www.amazon.it/dp/X",
              "text": "Compra Nuovo Smartwatch Uomo Salute AMOLED Nero su Amazon"},
             {"id": "S2", "kind": "page", "source": "https://cardilog.app/b",
              "text": "Omron HeartGuide e Withings ScanWatch misurano la pressione."}]
    kept, _ = R.compact_items(items, "quale smartwatch misura la pressione?", keep=5)
    return [i["id"] for i in kept] == ["S2"]


def web_reads_a_second_page_when_the_first_names_nothing():
    """Advancestudy: 23 000 characters, not one product. The next result has them."""
    msgs = _web_msgs("1. Review https://advancestudy.org/a\nintro e indice\n"
                     "2. Cardilog https://cardilog.app/b\nOmron HeartGuide e "
                     "Withings ScanWatch") + [
        {"role": "assistant", "tool_calls": [
            {"id": "c2", "function": {"name": "mcp-tools-lite_web_url_read",
                                      "arguments": "{\"url\": \"https://advancestudy.org/a\"}"}}]},
        {"role": "tool", "tool_call_id": "c2",
         "content": "# Guida\n\n## Indice\n\nIntroduzione alla pressione."}]
    hop = WR.state(msgs, "quale smartwatch misura la pressione?", WEB_TOOLS)
    return bool(hop and hop["args"]["url"].startswith("https://cardilog.app/"))


def web_reads_no_third_page():
    """Two pages is the budget: after that the answer is built from what there is."""
    base = _web_msgs("1. Review https://a.org/a\nintro\n2. Cardilog https://b.org/b\n"
                     "Omron HeartGuide")
    msgs = base + [
        {"role": "assistant", "tool_calls": [
            {"id": "c2", "function": {"name": "mcp-tools-lite_web_url_read",
                                      "arguments": "{\"url\": \"https://a.org/a\"}"}}]},
        {"role": "tool", "tool_call_id": "c2", "content": "# Guida\n\nIndice"},
        {"role": "assistant", "tool_calls": [
            {"id": "c3", "function": {"name": "mcp-tools-lite_web_url_read",
                                      "arguments": "{\"url\": \"https://b.org/b\"}"}}]},
        {"role": "tool", "tool_call_id": "c3", "content": "# Altre\n\nIndice"}]
    return WR.state(msgs, "quale smartwatch?", WEB_TOOLS) is None


CASES = [
    ("web-read-second-page", web_reads_a_second_page_when_the_first_names_nothing,
     True, "vocabulary check"),
    ("web-read-two-pages", web_reads_no_third_page, True, "two pages, no more"),
    ("evidence-page-only", evidence_for_a_selection_comes_from_the_page, True,
     "page over snippet"),
    ("evidence-no-shop", evidence_drops_marketplace_listings, True, "no Amazon titles"),
    ("evidence-names-kept", evidence_keeps_the_line_that_names_things, True,
     "the line with the products"),
    ("web-expand-bounded", web_expansion_is_bounded, True, "25 s, then fall back"),
    ("web-expand-selection", web_expansion_only_for_selection_questions, True,
     "only a choice question"),
    ("web-expand-parses", web_expansion_parses_the_model_lines, True, "two lines"),
    ("web-expand-half", web_expansion_gives_up_on_one_line, True, "no half answers"),
    ("evidence-newest-wins", evidence_prefers_the_newest_reply, True,
     "fresh search over the old page"),
    ("followup-new-entity", followup_searches_for_a_new_entity, True,
     "search again with the name"),
    ("followup-known-entity", followup_stays_quiet_when_the_entity_is_known, True,
     "no search when the ledger has it"),
    ("followup-buried-name", followup_ignores_a_name_buried_in_a_page, True,
     "reads what the model reads"),
    ("followup-snippet-mention", followup_ignores_a_name_only_snippets_mention, True,
     "a snippet is not a page"),
    ("evidence-names-win", evidence_ranking_prefers_the_line_that_names_a_model, True,
     "the line with the model name"),
    ("page-excerpt-relevant", page_excerpt_picks_the_relevant_paragraph, True,
     "the paragraph with the answer"),
    ("page-excerpt-fallback", page_excerpt_survives_a_dead_embedder, True,
     "dead embedder -> head slice"),
    ("web-force-buying", web_force_buying_question, "mcp-tools-lite_web_search",
     "product question -> web"),
    ("web-force-tech", web_force_leaves_tech_questions_alone, True, "no over-trigger"),
    # --- the hop out of a snippet (see web_hop_* above) ---------------------
    ("web-hop-reads-link", web_hop_reads_the_first_link, True, "first real URL"),
    ("web-hop-whole-page", web_hop_asks_for_the_whole_article, True, "not a 4000-char teaser"),
    ("web-hop-once", web_hop_happens_once, True, "one hop, not a crawler"),
    ("web-hop-no-links", web_hop_skips_linkless_results, True, "nothing to read"),
    ("web-hop-no-engine", web_hop_skips_search_engine_pages, True, "engine page = snippets"),
    ("web-hop-no-reader", web_hop_needs_a_reader_on_the_surface, True, "no invented tool"),
    ("web-hop-evidence", web_hop_skips_evidence_payloads, True, "payload != result list"),
    ("read-keeps-text", read_result_keeps_more_text_than_a_listing, True, "6000 vs 1500"),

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

    # --- the refusal is in the question's language -------------------------
    # Measured on the board, 7 Dec 2026, twice on the same question: LFM3-1.7B
    # translated the first sentence and left the second one in the language of
    # the English prompt. `_refusal_ok` only asks for a refusal marker, so the
    # bilingual sentence reached the user.
    ("refuse-language-mixed",
     lambda: R.refusal_usable(
         "Il sindaco del comune di Miradolo Terme nel 2026 non è stato verificato. "
         "You cannot verify it because no search results or documents were provided, "
         "and the user can enable web search (or repeat the question with a source) "
         "to get an answer with citations.", MAYOR, "it"),
     False, "measured: Italian question, half-English refusal"),
    ("refuse-language-italian",
     lambda: R.refusal_usable(
         "Il sindaco del comune di Miradolo Terme nel 2026 non è stato verificato. "
         "Puoi abilitare una ricerca web per ottenere informazioni più recenti.",
         MAYOR, "it"),
     True, "the measured Italian refusal stays a refusal"),
    ("refuse-language-english",
     lambda: R.refusal_usable(
         "I cannot verify the mayor in 2026: no search results or documents were "
         "provided. Enable web search and I will answer with sources.",
         "Who is the mayor of Miradolo Terme in 2026?", "en"),
     True, "an English refusal for an English question"),
    ("refuse-language-unknown",
     lambda: R.refusal_usable(
         "Non posso verificarlo: non sono arrivati risultati di ricerca.",
         MAYOR, ""),
     True, "an unknown language is not judged"),
    ("refuse-language-mixed-same-question",
     lambda: R.refusal_usable(
         "Il sindaco del comune di Miradolo Terme nel 2026 non è stato verificato. "
         "You cannot verify it because no search results or documents were provided, "
         "and the user can enable web search (or repeat the question with a source) "
         "to get an answer with citations.", MAYOR, "en"),
     False, "the same bilingual sentence is mixed in either direction"),

    # --- the classifier is silent, the language is not --------------------
    # `language_code` reads the classifier, and the classifier is a model call:
    # with ROUTER_CLASSIFIER=0, or after a timeout that the cache remembers, it
    # names nothing. Measured on the board, 7 Dec 2026: `language_code` was ''
    # and an Italian factual question went out with the English fixed sentence.
    ("silent-classifier-italian",
     lambda: _without_classifier(
         lambda: R.refusal_fallback(R.language_code(MAYOR)))
         == R.REFUSAL_FALLBACK["it"],
     True, "no classifier: the Italian question is still refused in Italian"),
    ("silent-classifier-english",
     lambda: _without_classifier(
         lambda: R.refusal_fallback(R.language_code(
             "Who is the mayor of Miradolo Terme in 2026?")))
         == R.REFUSAL_FALLBACK["en"],
     True, "no classifier: English keeps the English default"),
    ("silent-classifier-french",
     lambda: _without_classifier(
         lambda: R.refusal_fallback(R.language_code(
             "Qui est le maire de Miradolo Terme en 2026 ?")))
         == R.REFUSAL_FALLBACK["en"],
     True, "a French question is not guessed as Italian"),

    # --- a verdict is the whole reply, not its first object -----------------
    # Measured on the board, 7 Dec 2026: the classifier answered
    # `{"language": "en"}` and then corrected itself in prose ("Wait, the user
    # asked in Italian"). The old parser kept the first object, so an Italian
    # question went out with the English fixed sentence.
    ("polluted-verdict-italian",
     lambda: _with_classifier_reply(
         '{"intent": "question", "language": "en"} Wait, the user asked in Italian.',
         lambda: R.language_code(ITALIAN_TIME)) == "it",
     True, "prose after the JSON: the label is a guess, the words are Italian"),
    ("clean-wrong-verdict-italian",
     lambda: _with_classifier_reply(
         '{"intent": "question", "language": "en"}',
         lambda: R.language_code(ITALIAN_TIME)) == "it",
     True, "three Italian function words override a contradictory model label"),
    ("clean-english-verdict",
     lambda: _with_classifier_reply(
         '{"intent": "question", "language": "en"}',
         lambda: R.language_code("What day is it today?")) == "en",
     True, "an English question keeps the English verdict"),
    ("prose-is-not-a-verdict",
     lambda: R._json_object('{"a": 1} Wait, no.'),
     None, "a JSON object followed by prose is not a verdict"),

    # --- the date is evidence, and it is added once -------------------------
    ("clock-context-once",
     lambda: _clock_context_twice(),
     True, "a relative-time turn gets one date line; a retry does not stack it"),
    ("clock-context-only-time",
     lambda: R.with_clock_context(
         {"messages": [{"role": "user", "content": "Spiega la fotosintesi."}]},
         "Spiega la fotosintesi.")["messages"][0]["content"] == "Spiega la fotosintesi.",
     True, "a prompt with no relative time is untouched"),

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
    ("answer-question-prefix",
     lambda: R._refusal_ok(
         "What is a hash table? What is a hash table? You cannot verify it "
         "because no search results or documents were provided.",
         "What is a hash table?"),
     False, "the measured echo: the question restated first is not usable"),

    # --- a definition is a concept, not a fact about an entity ---------------
    # Measured on the board, 8 Dec 2026: "Che cosa è il DNS?" was refused while
    # "Cos'è il DNS?" (same question, other spelling) was answered correctly,
    # and the model explains TCP/UDP, entropy and photosynthesis well with no
    # evidence at all. A definition is an explanation; only a named entity, a
    # quoted work or a year needs a source.
    ("concept-italian-acronym",
     lambda: R.POLICY.refusal_allowed("Che cosa è il DNS?"),
     False, "a definition is answered, not refused"),
    ("concept-italian-class",
     lambda: R.POLICY.refusal_allowed("Che cosa è un router LLM?"),
     False, "an all-caps token is an acronym, not a name"),
    ("concept-english-class",
     lambda: R.POLICY.refusal_allowed("What is a hash table?"),
     False, "an English definition is answered too"),
    ("concept-meaning",
     lambda: R.POLICY.refusal_allowed("Che cosa significa HTTP?"),
     False, "a meaning question is a definition"),
    ("concept-how-it-works",
     lambda: R.POLICY.refusal_allowed("Come funziona il TCP?"),
     False, "a how-it-works question is an explanation"),
    ("entity-italian-name",
     lambda: R.POLICY.refusal_allowed("Chi è Gerry Scotti?"),
     True, "a named person with no evidence keeps the refusal"),
    ("entity-english-name",
     lambda: R.POLICY.refusal_allowed("What is the capital of France?"),
     True, "\"what is\" plus a proper name is still a fact"),
    ("entity-quoted-work",
     lambda: R.POLICY.refusal_allowed("Cos'è «Il fu Mattia Pascal»?"),
     True, "a quoted work is an entity, not a concept"),
    ("concept-quoted-title",
     lambda: R.POLICY.is_concept('What is "Hamlet" about?'),
     False, "a quoted title is never a concept"),
    ("concept-acronym-not-a-name",
     lambda: R.POLICY.is_concept("Che cosa è il DNS?"),
     True, "an all-caps acronym is not a proper name"),

    # --- the thread is the context, not a capability -------------------------
    # Measured on the board, 8 Dec 2026: turn five of a real thread asked
    # "riassumi tutto quello che sai di me" and read back the fixed
    # self-description, because "che sai" is the capability pattern. The thread
    # is answered from the history like any other turn.
    ("memory-question-is-not-meta",
     lambda: (not R.POLICY.is_meta("Riassumi in due righe tutto quello che sai di me."))
     and R.POLICY.is_about_memory("Riassumi in due righe tutto quello che sai di me."),
     True, "the measured turn five: answered from the thread, not a capability"),
    ("memory-question-english",
     lambda: R.POLICY.is_meta("What do you know about me so far?"),
     False, "the English spelling of the same question"),
    ("memory-question-about-a-topic",
     lambda: R.POLICY.is_meta("Che cosa sai del mio lavoro?"),
     False, "what you know *about something I told you*"),
    ("capability-question-stays-meta",
     lambda: R.POLICY.is_meta("Che cosa sai fare?"),
     True, "the capability list is still the capability list"),
    ("conversation-summary-is-not-meta",
     lambda: R.POLICY.is_meta("Riassumi la conversazione in tre righe."),
     False, "a thread summary is not a surface question"),

    # --- a name plus two Italian words is not English ------------------------
    # The classifier labelled "Chi è Gerry Scotti?" as `en` (measured 8 Dec
    # 2026) and the English refusal went out to an Italian user. Two Italian
    # function words outrank the label when the text carries no English one.
    ("names-only-question-italian",
     lambda: _with_classifier_reply(
         '{"intent": "question", "language": "en"}',
         lambda: R.language_code("Chi è Gerry Scotti?")) == "it",
     True, "the measured `en` label on an Italian names-only question"),
    ("names-only-english-kept",
     lambda: _with_classifier_reply(
         '{"intent": "question", "language": "en"}',
         lambda: R.language_code("Who is Gerry Scotti?")) == "en",
     True, "an English names-only question keeps the English label"),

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

    # --- nothing on the embedding wire is bigger than the window ------------
    ("embed-body-fits",
     embed_body_fits,
     True, "the measured 400: a 15 429-token input against a 4 096-token window"),
    ("embed-route-fits",
     embedding_route_input_fits,
     True, "the public /v1/embeddings body is fitted per input, strings and token ids"),
    ("select-embed-raises",
     select_survives_a_broken_embedding,
     True, "a failed measuring call costs the ranking, not the request"),
    ("select-lexical-relevant",
     select_lexical_fallback_is_relevant,
     True, "the fallback still keeps the tool the words point at"),
    ("select-query-capped",
     select_query_is_capped,
     True, "the question is clipped to the selector's working budget, marked"),
    ("embed-text-cache",
     embed_reuses_vectors_for_the_same_text,
     True, "the same text is embedded once; a new one is sent alone"),

    # --- `dimensions` on the embedding route is honoured, not dropped --------
    # Measured on the board, 8 Dec 2026: `dimensions: 8` -> 1024 floats.
    ("embed-dimensions",
     embedding_dimensions_are_honoured,
     True, "Matryoshka truncation: the prefix, renormalised to unit length"),
    ("embed-dimensions-grow",
     embedding_dimensions_cannot_grow,
     True, "a width the model cannot produce is a 400, not padding"),
    ("embed-dimensions-noop",
     embedding_body_is_untouched_without_dimensions,
     True, "no dimensions, or the model's own width: byte-identical body"),
    ("embed-dimensions-base64",
     embedding_base64_keeps_working_with_dimensions,
     True, "base64 and dimensions together re-encode the short vector"),

    # --- a proxy prefix is not part of the model id --------------------------
    # `cheap/auto` is what a client with an OpenAI connection prefix sends; the
    # router used to forward it to llama-swap and answer 404. Measured live.
    ("model-proxy-prefix",
     proxy_prefix_is_not_an_id,
     True, "cheap/auto -> auto, cheap/fast -> fast, unknown suffix stays unknown"),

    # --- an image in a tool loop belongs to the only model that can see it ---
    # Measured on the board, 2 Dec 2026: the hop after a tool result used to be
    # routed to `synth`, and llama.cpp answered the image part with
    # `400 unsupported content[].type` — the multimodal turn died mid-loop.
    ("route-image-toolhop",
     lambda: R.decide(IMG_LOOP_BODY, {}, "127.0.0.1")[0] == "vision",
     True, "image + tool history goes to the VLM, the only tier that sees it"),
    ("route-image-toolhop-awaiting",
     lambda: R.decide(IMG_LOOP_AWAITING, {}, "127.0.0.1")[0] == "vision",
     True, "the tool-result hop of an image session stays on the VLM"),
    ("route-text-only-loop-unchanged",
     lambda: R.decide(TEXT_LOOP_AWAITING, {}, "127.0.0.1")[0] == "synth",
     True, "a text-only tool loop still lands on synth, as measured before"),
    # --- a tier turned off is not a routing target --------------------------
    # Measured on the board, 7 Dec 2026: the 4B deep tier does not fit beside
    # the 8.6 GB core set; earlyoom killed it at MemAvailable 422 MB / zram 100 %.
    ("route-deep-tier-off",
     auto_stays_off_a_disabled_deep,
     True, "ROUTER_DEEP_TIER=0: a long reasoning turn stays on rag"),
    # --- a question about the thread is answered from the thread ------------
    ("route-memory-question",
     memory_question_routes_to_assistant,
     True, "the measured turn five lands on assistant/memory, not on the surface"),
    ("route-memory-over-sticky",
     memory_question_leaves_a_sticky_fast_session,
     True, "a sticky fast session does not keep the thread summary on fast"),
    # --- a save request is not a recall --------------------------------------
    # "Ricordati che ..." matched `ricord\w*`, left the tool route and the
    # save_memory call was never emitted: the tool battery dropped to 8/9
    # (measured on the board, 8 Dec 2026).
    ("memory-save-is-not-a-recall",
     lambda: R.POLICY.is_about_memory(
         "Ricordati che il mio provider LLM preferito è Groq."),
     False, "an action is never a question about the thread"),
    ("memory-save-keeps-the-tool-route",
     lambda: R.decide(SAVE_WITH_TOOLS, {}, "192.0.2.9")[0] == "tools",
     True, "save_memory still reaches the tool tier when a tool is offered"),
    ("memory-recall-still-works",
     lambda: R.POLICY.is_about_memory("Cosa ricordi della nostra conversazione?"),
     True, "a real recall question keeps the thread route"),

    # --- tool_choice vocabulary: none disables, required demands -------------
    # Measured live, 8 Dec 2026: `"none"` still produced a call (fixed in
    # add2566), `"required"` produced prose (fixed here). Both are the client's
    # decision and both are honoured by the router, not the runtime.
    ("tool-choice-none-off",
     lambda: R.tools_disabled({"tool_choice": "none"}),
     True, "`none` drops the schemas: the turn is answered as text"),
    ("tool-choice-none-off-dict",
     lambda: R.tools_disabled({"tool_choice": {"type": "none"}}),
     True, "the object spelling of `none` means the same thing"),
    ("tool-choice-required-on",
     tool_choice_required_is_actionable,
     True, "required/any forces a call; auto/function/none do not; first schema wins"),
    ("tool-choice-required-routes-tools",
     lambda: R.decide(TOOL_CHOICE_REQUIRED_BODY, {}, "192.0.2.44")[0] == "tools",
     True, "required on a prose question still reaches the tool tier"),
    ("tool-choice-auto-keeps-intent",
     lambda: R.decide(TOOL_CHOICE_AUTO_BODY, {}, "192.0.2.45")[0] == "assistant",
     True, "`auto` leaves the explanation on the text route, as measured before"),

    # --- summarize-long is the user's turn, not the client's wrapper ---------
    ("summarize-short-wrapper",
     summarize_short_turn_ignores_wrapper,
     True, "a long system prompt does not make a short summarize a long one"),
    ("summarize-long-user",
     summarize_long_user_turn_stays_off_the_thinking_tier,
     True, "a genuinely long pasted document is summarised by the fast tier"),

    # --- the public surface is `auto` and `embedding-model` only --------------
    # llama-swap answers with the tier it ran (`chat`, `tool`, `rag`, ...). Those
    # ids are ops-only: a response body, an SSE event and the X-Route-Model
    # header all have to name the public model the client asked for. Measured
    # live before the fix: `model=chat` in the body, `"model":"chat"` in the
    # stream and `X-Route-Model: chat` in the headers for `cheap/auto`.
    ("public-model-chat",
     lambda: R.Handler._public_model("/v1/chat/completions") == "auto",
     True, "a chat response names the orchestrator, not the tier"),
    ("public-model-embeddings",
     lambda: R.Handler._public_model("/v1/embeddings?x=1") == "embedding-model",
     True, "the embedding surface keeps its own public id"),
    ("public-payload-relabel",
     lambda: json.loads(R.Handler._public_payload(
         b'{"model":"chat","choices":[]}', "auto"))["model"] == "auto",
     True, "an upstream tier id is relabelled before the client reads it"),
    ("public-payload-preserves",
     lambda: (lambda d: d["choices"][0]["finish_reason"] == "stop"
              and d["usage"]["total_tokens"] == 3)(
         json.loads(R.Handler._public_payload(
             b'{"model":"rag","choices":[{"finish_reason":"stop"}],'
             b'"usage":{"total_tokens":3}}', "auto"))),
     True, "relabelling changes only `model`"),
    ("public-payload-non-json",
     lambda: R.Handler._public_payload(b"data: [DONE]", "auto") == b"data: [DONE]",
     True, "a body that is not JSON is never touched"),

    # --- the advertised list is the same surface ----------------------------
    # Measured on the board, 7 Dec 2026: GET /v1/models forwarded llama-swap's
    # whole catalogue, so a client's model picker offered `chat`, `tool`, `rag`,
    # `deep`, `extract`, `vision` — ids that bypass routing when selected. The
    # surface is `auto` + `embedding-model`; a tier id still works when sent.
    ("public-list-two-ids",
     advertised_catalogue_is_public,
     True, "six ops ids are hidden; auto and embedding-model are the surface"),
    ("public-list-always-auto",
     advertised_catalogue_always_has_auto,
     True, "an unconfigured or empty upstream still advertises the orchestrator"),

    # --- the window-limited target comes from the tokenizer, not the guess ---
    ("budget-window-tokenizer",
     window_limited_target_is_measured,
     True, "extract/deep/vision are counted; chat/tool/rag keep the estimate"),

    # --- ...and the count waits for the load it starts, only when it is cold ---
    ("budget-cold-tier-waits",
     a_cold_tier_waits_for_the_load_it_started,
     True, "a cold vision tier is counted after its load, not before it"),
    ("budget-warm-tier-timeout",
     a_loaded_tier_keeps_the_short_timeout,
     True, "a loaded/unreadable tier keeps the 10 s bound"),

    # --- a ledger answer may not read its specs out of the URL slug ---------
    # Measured on the board, 7 Dec 2026: the header was right and every product
    # line was fabricated from the URL ("648 cm", class A) and the shop example
    # ("€649"). The guard must catch it per record and then hand over the real
    # records instead of the invented ones.
    # --- a structured tool result keeps its numbers in the ledger ------------
    ("ledger-decimal-number-match",
     decimal_claims_compare_numbers_not_substrings,
     True, "0.2 vs 0.2 is supported, 0.4 vs 0.2 is not"),
    ("ledger-compact-record-keeps-numbers",
     compact_tool_result_keeps_its_numbers,
     True, "min_c: 4 / max_c: 13 reach the ledger; web_search still splits"),
    # --- a repair turn may not degrade the answer it replaces ----------------
    ("verify-repair-not-a-downgrade",
     repair_cannot_make_the_answer_worse,
     True, "3/5 first answer stands when the 32 s rewrite scores 2/5"),
    ("verify-label-bound-numbers",
     compact_record_binds_numbers_to_labels,
     True, "B-3 / 4 / 7TK-4199 supported by label, 40 / B-9 still not"),
    ("fallback-header-language",
     fallback_header_speaks_the_question_language,
     True, "the ledger fallback header follows the question, not an empty guess"),
    ("clock-single-system-turn",
     clock_line_never_becomes_a_second_system_turn,
     True, "the date extends the first system turn instead of adding a second"),
    ("verify-judge-closed-answer",
     judge_reads_a_closed_answer,
     True, "SI/NO parse to 1.0/0.0, anything else leaves the verdict alone"),
    ("verify-sentence-rewrite-targeted",
     sentence_rewrite_touches_only_the_flagged_lines,
     True, "one line per flagged sentence, the supported ones untouched"),
    ("ledger-slug-not-a-fact",
     ledger_guard_catches_slug,
     True, "648 cm / €649 / class A from the slug are inventions"),
    ("ledger-record-passes",
     ledger_guard_passes_record,
     True, "a line copied from its own record is not an invention"),
    ("ledger-drops-fabricated-lines",
     ledger_guard_drops_line,
     True, "the fabricated product lines are removed, the header stays"),
    ("ledger-no-price-contradiction",
     ledger_guard_no_price_contradiction,
     True, "a record with a price cannot be described as 'no price'"),
    ("ledger-fallback-user-facing",
     ledger_fallback_is_user_facing,
     True, "no request: field syntax, no [S#] ids, Italian header, real prices"),
    ("ledger-fallback-english",
     ledger_fallback_english,
     True, "an English question keeps the English fallback header"),
    ("ledger-repeated-line",
     repeated_line_dropped,
     True, "the same paragraph twice is never two claims"),

    # --- a number from the question is not an invented figure ----------------
    ("verify-question-number",
     verify_accepts_question_number,
     True, "1991 is in the question: echoing it is not a fabrication"),
    ("verify-invented-number",
     verify_rejects_invented_number,
     True, "1936 is in neither question nor evidence: still unsupported"),

    # --- a body the router cannot read is a 400, not a dead connection -------
    # Measured on the board, 8 Dec 2026: `"messages": "ciao"`, `"tools": "x"`
    # and `POST /v1/embeddings []` each raised inside the threaded handler and
    # the client got a closed connection with no status and no body.
    ("shape-messages-string",
     lambda: R.body_shape_error({"messages": "ciao"}, "/v1/chat/completions") is not None,
     True, "the measured crash: a string where an array belongs"),
    ("shape-tools-string",
     lambda: R.body_shape_error(
         {"messages": [{"role": "user", "content": "x"}], "tools": "x"},
         "/v1/chat/completions") is not None,
     True, "the second measured crash"),
    ("shape-embeddings-list",
     lambda: R.body_shape_error([], "/v1/embeddings") is not None,
     True, "the third measured crash"),
    ("shape-n",
     lambda: R.body_shape_error({"messages": [{"role": "user", "content": "x"}],
                                 "n": 0}, "/v1/chat/completions") is not None
     and R.body_shape_error({"messages": [{"role": "user", "content": "x"}],
                             "n": "2"}, "/v1/chat/completions") is not None
     and R.body_shape_error({"messages": [{"role": "user", "content": "x"}],
                             "n": 2}, "/v1/chat/completions") is None,
     True, "`n` is a positive integer the router can draw, not a llama-server field"),
    ("shape-embed-input",
     lambda: R.body_shape_error({"model": "embedding-model"}, "/v1/embeddings") is not None
     and R.body_shape_error({"input": 7}, "/v1/embeddings") is not None
     and R.body_shape_error({"input": []}, "/v1/embeddings") is not None,
     True, "an embedding body needs a string or a non-empty array of them"),
    ("shape-embed-dimensions",
     lambda: R.body_shape_error({"input": "x", "dimensions": 0}, "/v1/embeddings") is not None
     and R.body_shape_error({"input": "x", "dimensions": "8"}, "/v1/embeddings") is not None
     and R.body_shape_error({"input": "x", "dimensions": True}, "/v1/embeddings") is not None,
     True, "a dimension the router cannot truncate to is refused before the model"),
    ("shape-embed-encoding",
     lambda: R.body_shape_error({"input": "x", "encoding_format": "int8"},
                                "/v1/embeddings") is not None
     and R.body_shape_error({"input": "x", "encoding_format": "base64",
                             "dimensions": 256}, "/v1/embeddings") is None,
     True, "only the two formats the route serves; the valid pair passes"),
    ("shape-no-messages",
     lambda: R.body_shape_error({"model": "auto"}, "/v1/chat/completions") is not None,
     True, "a chat body without messages is not a chat"),
    ("shape-empty-messages",
     lambda: R.body_shape_error({"messages": []}, "/v1/chat/completions") is not None,
     True, "an empty transcript is not a chat either"),
    ("shape-bad-role",
     lambda: R.body_shape_error(
         {"messages": [{"role": "wizard", "content": "x"}]},
         "/v1/chat/completions") is not None,
     True, "a role no client can execute"),
    ("shape-null-user-content",
     lambda: R.body_shape_error(
         {"messages": [{"role": "user", "content": None}]},
         "/v1/chat/completions") is not None,
     True, "a user turn with nothing in it"),
    ("shape-vision-parts-ok",
     lambda: R.body_shape_error(
         {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]},
         "/v1/chat/completions") is None,
     True, "content parts stay legal"),
    ("shape-tool-loop-ok",
     lambda: R.body_shape_error(
         {"messages": [{"role": "user", "content": "x"},
                       {"role": "assistant", "content": None,
                        "tool_calls": [{"id": "call_1"}]},
                       {"role": "tool", "tool_call_id": "call_1", "content": "r"}]},
         "/v1/chat/completions") is None,
     True, "an assistant tool call may carry a null content"),
    ("shape-completions-prompt",
     lambda: R.body_shape_error({"prompt": "x"}, "/v1/completions") is None,
     True, "the legacy prompt shape is not a chat transcript"),

    # --- a fact is refused, an opinion is answered ----------------------------
    # Measured on the board, 8 Dec 2026, six words with no capital letter in it:
    # "Chi è il ministro dell'economia italiano?" matched the `trivial` shortcut,
    # landed on `fast`, where the closed-book gate did not run, and the chat
    # model answered "Giovanni Trebbiano" — a person who does not exist. The
    # gate now asks the question, not the route; and a role is an entity.
    ("fact-mutable-role-refused",
     lambda: R.POLICY.refusal_allowed("Chi è il ministro dell'economia italiano?"),
     True, "a role changes with the news: no capital needed to be a fact"),
    ("fact-mutable-role-english",
     lambda: R.POLICY.refusal_allowed("Who is the prime minister of Italy?"),
     True, "the English spelling of the same office"),
    ("fact-work-still-refused",
     lambda: R.POLICY.refusal_allowed("Chi ha scritto la Divina Commedia?"),
     True, "a named work keeps the refusal"),
    ("fact-capital-with-qual",
     lambda: R.POLICY.refusal_allowed("Qual è la capitale della Francia?"),
     True, "'qual è' is a fact question too, with a proper name in it"),
    ("fact-general-knowledge-answered",
     lambda: R.POLICY.refusal_allowed("Quanti giorni ha una settimana?"),
     False, "nothing to name, so nothing to fabricate: answered"),
    # The over-refusal measured on the board: "Quanto dovrei spendere per un
    # regalo?", "Dove mi conviene andare in vacanza?", "Cosa le compro?" each
    # opened with a question word and got the anti-hallucination sentence.
    ("advice-spending-answered",
     lambda: R.POLICY.refusal_allowed(
         "Quanto dovrei spendere per un regalo di compleanno a un bambino di 8 anni?"),
     False, "advice is not a verifiable fact"),
    ("advice-destination-answered",
     lambda: R.POLICY.refusal_allowed(
         "Dove mi conviene andare in vacanza a marzo con 500 euro?"),
     False, "a recommendation is not a named-entity fact"),
    ("advice-book-answered",
     lambda: R.POLICY.refusal_allowed("Mi consigli un libro da leggere in treno?"),
     False, "'consigliami' is a request for an opinion"),
    ("advice-meglio-answered",
     lambda: R.POLICY.refusal_allowed("Meglio un mutuo a tasso fisso o variabile oggi?"),
     False, "'meglio X o Y?' is advice, not a lookup"),
    ("advice-gift-is-advice",
     lambda: R.POLICY.is_advice("Cosa le compro?"),
     True, "the follow-up the thread probe answered with a refusal"),
    ("advice-does-not-steal-a-concept",
     lambda: R.POLICY.is_advice("Che cos'è il Consiglio d'Europa?"),
     False, "'consiglio' inside a name is not a request for advice"),

    # --- the thread is the source for a short follow-up ----------------------
    # "A che piano lavora?" after "il mio collega lavora al secondo piano": the
    # answer is in the conversation, so the closed-book refusal would be wrong.
    ("followup-in-thread",
     lambda: R.POLICY.is_followup("A che piano lavora?", 1),
     True, "short, no entity of its own, the referent is above"),
    ("followup-first-turn-is-not",
     lambda: R.POLICY.is_followup("A che piano lavora?", 0),
     False, "with no earlier turn there is nothing to resolve"),
    ("followup-long-is-new-question",
     lambda: R.POLICY.is_followup(
         "Chi è il ministro dell'economia italiano e cosa ha detto ieri sui dazi?", 1),
     False, "a long turn with an entity is a fresh question"),
    ("followup-with-entity-is-new",
     lambda: R.POLICY.is_followup("E Gerry Scotti?", 1),
     False, "a name in the follow-up keeps the normal rules"),

    # --- one frame per intent, chosen by a pure function ---------------------
    ("note-followup-thread",
     lambda: R.closed_book_note("A che piano lavora?", 1, "fast").startswith(
         "This turn is part of an ongoing conversation"),
     True, "a follow-up on the sticky fast route still gets the frame"),
    ("note-advice",
     lambda: R.closed_book_note("Quanto dovrei spendere per un regalo?", 0,
                                "assistant").startswith(
         "This is a request for advice"),
     True, "advice is framed as advice, not as a missing document"),
    ("note-concept",
     lambda: R.closed_book_note("Che cos'è il DNS?", 0, "assistant").startswith(
         "This is a request to explain a concept"),
     True, "a definition keeps the concept frame"),
    ("note-memory",
     lambda: R.closed_book_note("Riassumi la conversazione in tre righe.", 3,
                                "assistant").startswith(
         "Answer from the conversation above"),
     True, "a thread summary is answered from the thread"),
    ("note-fast-chitchat-none",
     lambda: R.closed_book_note("Ciao!", 0, "fast") is None,
     True, "a greeting gets no closed-book note"),
    ("note-closed-book-assistant",
     lambda: R.closed_book_note("Qual è la ricetta della carbonara?", 0,
                                "assistant").startswith(
         "You have no documents"),
     True, "the plain closed-book frame survives on the default route"),
    ("note-speaks-the-question-language",
     lambda: R.closed_book_note("Quali sono i tre fiumi più lunghi d'Europa?",
                                0, "assistant").endswith(
         "Write the answer in Italian."),
     True, "an Italian frame ends with the language a 1.7B follows"),
    ("note-concept-is-localised-too",
     lambda: R.closed_book_note("Che cos'è il DNS?", 0, "assistant").endswith(
         "Write the answer in Italian."),
     True, "every frame carries the language, not only the closed-book one"),
    ("note-english-needs-no-amplifier",
     lambda: "Write the answer in English" in R.closed_book_note(
         "Which are the longest rivers in Europe?", 0, "assistant"),
     False, "the frame is already English: no redundant sentence"),
    ("note-language-argument-wins",
     lambda: R.with_language("Rule.", "Chi è?", "fr")
     == "Rule. Write the answer in French.",
     True, "a code the classifier named is used as given"),
    ("note-no-language-no-suffix",
     lambda: R.with_language("Rule.", "Hello there", "") == "Rule.",
     True, "an unidentified language leaves the frame untouched"),

    # --- the tier belongs to the turn, not to the session --------------------
    ("sticky-fast-releases-a-new-question",
     lambda: decide_after("fast", A_CHATTY_THREAD_THEN_A_QUESTION,
                          "192.0.2.61")[0] != "fast",
     True, "a greeting must not pin the next, unrelated question to the fast tier"),
    ("sticky-fast-holds-a-followup",
     lambda: decide_after("fast", A_CHATTY_THREAD_THEN_A_FOLLOWUP,
                          "192.0.2.62")[:2] == ("fast", "sticky")
     and True,
     True, "a short elliptical turn still belongs to the thread's tier"),
    ("a-thread-greeting-is-not-the-question",
     lambda: R.decide(A_CHATTY_THREAD_THEN_A_QUESTION, {},
                      "192.0.2.63")[0] != "fast",
     True, "rules 5a/5b read the last user turn, not the whole history"),
    ("a-code-thread-does-not-promote-a-thank-you",
     lambda: _cold_of(_CODE_THREAD_THEN_A_THANKS)[0] != "reason",
     True, "rules 2/3 read the turn: a Python block in the history is not a job"),
    ("a-reasoning-thread-does-not-promote-a-thank-you",
     lambda: _cold_of(_REASON_THREAD_THEN_A_THANKS)[0] != "reason",
     True, "an 'architettura/trade-off' history is not a job either"),
    ("a-code-turn-still-goes-to-reason",
     lambda: _cold_of(_CODE_TURN)[:2] == ("reason", "code"),
     True, "the tier is chosen when the turn itself is code"),
    ("a-step-by-step-turn-still-goes-to-reason",
     lambda: _cold_of(_STEP_BY_STEP_TURN)[:2] == ("reason", "reasoning"),
     True, "and when the turn itself asks for a long explanation"),

    # --- the meta-tool pair is never split ----------------------------------
    # Measured on the board, 8 Dec 2026: the embedder timed out, `select_tools`
    # ranked lexically, the forced schema was `find_tool` and the one companion
    # slot went to a flat tool. The model asked `find_tool`, read the capability
    # back, had no `run_tool` to call it with and answered in prose — three math
    # cases of the MCP battery read 0/4 with numerically right answers.
    ("metatool-pair-find-forces-run",
     lambda: R.metatool_pair(PAIR_TOOLS, {"mcp-tools-lite_find_tool"})
     == {"mcp-tools-lite_find_tool", "mcp-tools-lite_run_tool"},
     True, "one half of the pair is not a surface"),
    ("metatool-pair-run-forces-find",
     lambda: R.metatool_pair(PAIR_TOOLS, {"mcp-tools-lite_run_tool"})
     == {"mcp-tools-lite_find_tool", "mcp-tools-lite_run_tool"},
     True, "a history that used run_tool keeps its discovery half"),
    ("metatool-pair-leaves-flat-tools-alone",
     lambda: R.metatool_pair(PAIR_TOOLS, {"get_weather"}) == {"get_weather"},
     True, "no pair, no change"),
    ("metatool-pair-survives-a-lexical-ranking",
     lambda: {t["function"]["name"] for t in G.select_tools(
         PAIR_TOOLS, "quanto fa 128 per 2", _dead_embed, 2,
         R.metatool_pair(PAIR_TOOLS, {"mcp-tools-lite_find_tool"}))[0]}
     == {"mcp-tools-lite_find_tool", "mcp-tools-lite_run_tool"},
     True, "the measured failure: embedder down, pair still whole"),

    # --- one embedding lane: busy is not broken ------------------------------
    # Measured on the board, 8 Dec 2026: llama-swap answers a second request on
    # the single embedding lane with 429 `concurrency_limit`, and a client's
    # indexing job held that lane for minutes. The router's own measurements now
    # retry a busy lane for under two seconds instead of falling straight to a
    # lexical tool ranking and an unverified answer.
    ("embed-deadline-follows-the-measured-prefill",
     lambda: (round(R.embed_deadline(18838), 3), R.embed_deadline(100),
              R.embed_deadline(10 ** 6)) == (47.095, 12.0, 90.0),
     True, "18 838 chars of blurbs prefill in 35.2 s on the board"),
    ("embed-rides-out-a-busy-lane",
     lambda: _embed_rides_out_a_busy_lane()[0],
     True, "two 429s then the vectors, still under five seconds"),
    ("embed-stops-after-two-retries",
     lambda: _embed_stops_after_two_retries()[0],
     True, "a lane busy past the retries raises instead of hanging"),
    ("embed-explicit-timeout-wins",
     lambda: _embed_explicit_timeout_wins(),
     True, "the warm loop asks for a load, not for a measurement"),

    # --- the fixed refusal speaks the user's language ------------------------
    ("refusal-language-survives-a-name",
     lambda: R.language_code("Chi era Nikola Tesla?") == "it",
     True, "one Italian interrogative beats the classifier's `en` for a foreign name"),
    ("refusal-language-keeps-english-english",
     lambda: R.language_code("Which chi-square test should I use?") != "it",
     True, "a borrowed token does not make an English question Italian"),

    # --- the fact gate asks the question, not the first word ------------------
    # Measured on the board, 9 Dec 2026: anchored at the start of the message,
    # the gate refused "Qual è il capoluogo della Sardegna?" and let "In che anno
    # l'Italia è entrata nella Seconda guerra mondiale?" through to the chat tier,
    # which answered "7 settembre 1940 ... Pacto d'Alliance". The same four
    # closed-book questions, no tools, temperature 0: chat said 1941 /
    # D'Annunzio / Courmayeur at 1 538 m, reason said 1941 / Boccaccio /
    # Courmayeur at 2 450 m in Switzerland.
    ("fact-in-che-anno-refused",
     lambda: R.POLICY.refusal_allowed(
         "In che anno l'Italia è entrata nella Seconda guerra mondiale?"),
     True, "`in che anno` is the same question as `quando`"),
    ("fact-after-a-preamble-refused",
     lambda: R.POLICY.refusal_allowed(
         "Rispondi in tre righe: quando è nato Gerry Scotti, di quale partito è "
         "stato parlamentare, e chi conduceva La ruota della fortuna nel 1991?"),
     True, "a greeting or a `Rispondi in ...:` preamble does not change the question"),
    ("fact-locative-measure-refused",
     lambda: R.POLICY.refusal_allowed(
         "A che altitudine si trova Courmayeur, in metri sul livello del mare?"),
     True, "a number about a named place is a fact with no source"),
    ("fact-locative-is-not-an-action",
     lambda: R.POLICY.is_action("A che altitudine si trova Courmayeur?"),
     False, "`si trova` is the locative, not the action verb `trova`"),
    ("fact-lookup-keeps-its-action",
     lambda: R.POLICY.is_action("Cerca dove si trova il Colosseo"),
     True, "the same sentence with `cerca` is still a tool turn"),
    ("fact-in-che-modo-is-a-concept",
     lambda: R.POLICY.refusal_allowed("In che modo funziona il protocollo TCP?"),
     False, "an explanation is answered, not refused"),
    ("fact-inside-a-sentence-keeps-its-route",
     lambda: R.POLICY.refusal_allowed("Il documento parla di quando è nato Dante?"),
     False, "a question word inside a sentence is not the question"),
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
