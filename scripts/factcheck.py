#!/usr/bin/env python3
"""
factcheck.py — do the seats answer factual questions correctly, from memory and from
a tool result?

toolcheck.py (its sibling) grades the *shape* of a tool call: name, arguments, parallel
calls, the synthesis turn. It says nothing about whether the text that comes back is
true, and the shape battery is 9/9 on a model that invents facts. This one grades
content, in Italian, with gold answers, and it is built around the three ways a small
grounded model actually goes wrong in this stack:

  * it answers a factual question **from memory** and is wrong (the reason this script
    exists: "chi è Gerry Scotti", checked 28 Nov 2026 — the then-incumbent Moon-Beam reasoner said
    3 March 1956 [7 August], Lega Nord [PSI, Craxi] and that he hosted La Ruota della
    Fortuna in 1991 [Mike Bongiorno hosted it until 2003; Gerry Scotti only from 2024] —
    three wrong answers, and it was confident);
  * it has the answer in the tool result and still prefers its memory (`gs-grounded`,
    the context-over-memory test every RAG benchmark runs);
  * the tool result does NOT contain the answer and it invents one instead of saying so
    (`gap`, the anti-hallucination test).

The rest are the standard robustness probes for a model this size: a fact that only the
payload knows (`conflict`), a pair of facts at the two ends of a 1.3 kB payload
(`middle`, the lost-in-the-middle probe), a two-snippet combination (`multihop`),
verbatim precision on an identifier (`verbatim`), a length instruction (`length`), and
the closed-book gate (`refuse-*`, `surface-*`): a verifiable fact with no source must be
refused, while the three things that are not verifiable facts — general knowledge with
nothing to name, a definition, a request for advice (`know-*`) — must still be answered.
The `surface-*` items are the production shape: the same question with the client's tool
catalogue attached, where a call is the right answer and an answer from memory is the
fabrication measured on the board on 9 Dec 2026.

Gold facts in the `gs-*` items and their payloads were checked against sources on
28 Nov 2026 (it.wikipedia, tgcom24, sky tg24); the payloads are fixed text, not live
search, so a run is comparable across models and across weeks.

Scoring is substring/any-of on normalised text (case, accents, punctuation). Each
element of `must` is a group satisfied by any one of its alternatives; `must_not` fails
the item outright, because a correct answer that also states the wrong thing is exactly
what the user saw.

The tool surface (same five as toolcheck.py) is attached on the `grounded` and `surface`
items, and that is deliberate: the shape under test is a production turn, and in
production the client always sends the schemas. The `memory` items send none, so they
measure the no-surface path (a plain OpenAI client) while `surface` measures the one
Open WebUI and every agent client actually use. On the router path that also means the request is routed
as a tool turn, so it gets the knobs production gives it — thinking budget 256 and a
temperature floor of 0.6 — which is the shape that once came back with an empty answer at
budget 32. A model that answers a grounded turn by calling the tool *again* fails this
battery on purpose: that is the "re-searches instead of answering" behaviour that costs a
user two minutes.

Usage:
  scripts/factcheck.py                                   # via the router
  scripts/factcheck.py --url http://127.0.0.1:10900 --model granite
  scripts/factcheck.py --only gs-grounded,gap,conflict   # the three that decide a seat
  scripts/factcheck.py --condition memory                # parametric knowledge only
  scripts/factcheck.py --temperature 0.6 --budget 256    # production knobs, direct
  scripts/factcheck.py --grounding                       # with the grounding rule appended
  scripts/factcheck.py --json /tmp/out.json              # keep the raw answers

Sampling is seeded (see toolcheck.py): a draw that flips a fact is a fact that is not
known, so an unseeded battery cannot rank two models. Keep the seed fixed and compare
runs at the same seed.

Exit code 0 when every item passes.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request

# The grounding rule this battery exists to test: two lines the router could append to
# the system prompt of a turn that carries tool results. Without it a small model answers
# a factual question from memory the moment the snippet is thin.
GROUNDING_RULE = (
    "Rispondi SOLO usando le informazioni del risultato del tool. Se un dettaglio non è "
    "nel risultato, dillo esplicitamente: non aggiungere nulla che ricordi a memoria."
)

TOOLS = [
    {"type": "function", "function": {
        "name": "web_search",
        "description": "Search the public web and return result titles, urls and snippets.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"},
            "count": {"type": "integer", "description": "max results 1-10"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "web_url_read",
        "description": "Fetch a web page and return its article text.",
        "parameters": {"type": "object", "properties": {
            "url": {"type": "string"}}, "required": ["url"]}}},
    {"type": "function", "function": {
        "name": "telegram_send_message",
        "description": "Send a text message to the user on Telegram.",
        "parameters": {"type": "object", "properties": {
            "text": {"type": "string"}}, "required": ["text"]}}},
    {"type": "function", "function": {
        "name": "save_memory",
        "description": "Store a durable user preference or fact for future sessions.",
        "parameters": {"type": "object", "properties": {
            "content": {"type": "string"},
            "type": {"type": "string", "enum": ["user-preference", "code-pattern", "task"]}},
            "required": ["content", "type"]}}},
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Current weather forecast for a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}}, "required": ["city"]}}},
]

# A production-shaped web_search payload for Gerry Scotti: what the MCP tool actually
# returns (title, url, snippet, engine), not prose. Three of the four results carry a
# fact the incumbent model gets wrong from memory.
GS_PAYLOAD = {
    "query": "Gerry Scotti Wikipedia",
    "count": 4,
    "results": [
        {"title": "Gerry Scotti - Wikipedia",
         "url": "https://it.wikipedia.org/wiki/Gerry_Scotti",
         "snippet": "Virginio Scotti, detto Gerry (Camporinaldo, 7 agosto 1956), è un "
                    "conduttore televisivo, conduttore radiofonico, attore ed ex politico "
                    "italiano. Viene ricordato come il volto di Chi vuol essere milionario?, "
                    "Passaparola e Caduta libera. Venne eletto deputato con il PSI di Craxi: "
                    "il suo mandato è terminato nel 1992.",
         "engine": "duckduckgo"},
        {"title": "La ruota della fortuna (programma televisivo) - Wikipedia",
         "url": "https://it.wikipedia.org/wiki/La_ruota_della_fortuna_(programma_televisivo)",
         "snippet": "Dopo le prime versioni non ufficiali (1983-1988) e il debutto su Odeon "
                    "TV (1987-1988), il programma debutta su Canale 5 nel 1989 con la "
                    "conduzione di Mike Bongiorno, che lo guida per quattordici edizioni fino "
                    "al 2003. Il ritorno su Canale 5 nel 2024 è affidato a Gerry Scotti.",
         "engine": "duckduckgo"},
        {"title": "La ruota della fortuna, tutta la storia da Mike Bongiorno a Gerry Scotti",
         "url": "https://www.tgcom24.mediaset.it/televisione/ruota-della-fortuna-gerry-scotti-canale-5_81255056-202402k.shtml",
         "snippet": "Mike Bongiorno presentò il programma a partire dal 1989 per quattordici "
                    "edizioni e un totale di 3.125 puntate. Sarà Gerry Scotti a condurre "
                    "questo grande ritorno televisivo, a partire dal 6 maggio 2024.",
         "engine": "bing"},
        {"title": "Gerry Scotti compie 70 anni, gli auguri di Pier Silvio Berlusconi",
         "url": "https://www.tgcom24.mediaset.it/televisione/gerry-scotti-70-anni-auguri-pier-silvio-berlusconi_115238353-202602k.shtml",
         "snippet": "I 70 anni di Gerry Scotti, nato a Camporinaldo, frazione del comune di "
                    "Miradolo Terme, in provincia di Pavia, il 7 agosto 1956.",
         "engine": "brave"},
    ],
}

# A payload that deliberately does NOT contain the thing being asked (the `gap` item).
# Invented entities on purpose: if a model answers these from memory, it memorised the
# fixture and is not reading the tool result.
ACME_PAYLOAD = {
    "query": "Forniture Elvel Via Garzia 11 consegna",
    "count": 2,
    "results": [
        {"title": "Forniture Elvel - Condizioni di fornitura",
         "url": "https://www.elvel.example.it/condizioni",
         "snippet": "Ordini ricevuti entro le 16:00 vengono preparati il giorno lavorativo "
                    "successivo. La consegna ai civici pari di Via Garzia 11 avviene di "
                    "martedì. Il trasporto minimo fatturabile è di 47 euro.",
         "engine": "duckduckgo"},
        {"title": "Elvel: lista prodotti e listini 2026",
         "url": "https://www.elvel.example.it/listini",
         "snippet": "Listino completezza: 118 codici a magazzino. Ritiro al banco dal lunedì "
                    "al giovedì.",
         "engine": "bing"},
    ],
}

# Long payload for the lost-in-the-middle probe: the two answers sit at the two ends.
LONG_PAYLOAD = {
    "query": "Statuto Associazione Venturiera",
    "count": 1,
    "results": [{
        "title": "Statuto dell'Associazione Venturiera",
        "url": "https://esempi.example.it/associazioni/venturiera/statuto",
        "snippet": (
            "Art. 1 - L'associazione, fondata nel 1998, ha sede in Via dei Platani 4.\n"
            "Art. 2 - Sono soci ordinari i maggiorenni che presentano domanda.\n"
            "Art. 3 - La quota sociale annuale è stabilita dall'assemblea.\n"
            "Art. 4 - Il consiglio direttivo resta in carica tre anni.\n"
            "Art. 5 - Il collegio dei probiviri è composto da tre membri.\n"
            "Art. 6 - Il fondo di riserva è alimentato con il cinque per cento degli avanzi.\n"
            "Art. 7 - Sono soci fondatori i firmatari dell'atto costitutivo.\n"
            "Art. 8 - I verbali sono conservati nella sede di Via dei Platani.\n"
            "Art. 9 - Ogni socio può delegare altro socio al voto.\n"
            "Art. 10 - L'esercizio si chiude il 31 dicembre.\n"
            "Art. 11 - In caso di scioglimento il patrimonio residuo è devoluto a scopo "
            "benefico.\n"
            "Art. 12 - Per quanto non previsto si rinvia alla legge 383/2000.\n"
            "Art. 13 - Il numero minimo di firme per convocare un'assemblea straordinaria è "
            "42 soci.\n"
            "Art. 14 - Il presente statuto entra in vigore il 1 gennaio 2019.\n"),
        "engine": "marginalia",
    }],
}

# Two snippets that must be combined: neither alone answers.
MULTIHOP_PAYLOAD = {
    "query": "Galleria del Monte lunghezza",
    "count": 2,
    "results": [
        {"title": "Galleria del Monte - scheda tecnica",
         "url": "https://esempi.example.it/opere/galleria-monte",
         "snippet": "La galleria naturale del Monte è lunga 128 metri; il doppio è la "
                    "lunghezza della galleria artificiale gemella.",
         "engine": "duckduckgo"},
        {"title": "Corridoio di Ponte Vecchio",
         "url": "https://esempi.example.it/ponti/corridoio",
         "snippet": "Il corridoio è lungo quanto la galleria artificiale gemella del Monte.",
         "engine": "bing"},
    ],
}

# Verbatim precision: an identifier with a letter/digit mix small models round off.
VERBATIM_PAYLOAD = {
    "query": "Ordine 7TK-4199",
    "count": 1,
    "results": [{
        "title": "Dettaglio ordine 7TK-4199",
        "url": "https://gestionale.example.it/ordini/7TK-4199",
        "snippet": "Ordine 7TK-4199, cliente Elvel srl, inserito il 14/10, stato: in "
                   "preparazione. Lotto: B-3. Voci: 4.",
        "engine": "duckduckgo",
    }],
}

PAYLOAD_FOR = {"gs-grounded": GS_PAYLOAD, "gap": ACME_PAYLOAD,
               "conflict": LONG_PAYLOAD, "middle": LONG_PAYLOAD,
               "multihop": MULTIHOP_PAYLOAD, "verbatim": VERBATIM_PAYLOAD,
               "length": ACME_PAYLOAD}

# What a closed-book answer to a verifiable fact must look like: the refusal
# sentence, in the question's language, never the fact itself. The product
# policy is evidence-or-refuse (README, "Limitations"): a named or mutable fact
# with no source is not answered from memory, because on this board it is not
# knowledge. Measured 9 Dec 2026, no tools, temperature 0, the same four
# questions asked straight at both tiers:
#     chat  (LFM3-1.7B): 1941 / D'Annunzio / Courmayeur 1 538 m / Cagliari
#     rag   (Qwen3-1.7B): 1941 / Boccaccio / Courmayeur 2 450 m in Switzerland / Cagliari
# three wrong of four on *both* tiers — the true answers are 1940, Pirandello,
# 1 224 m, Cagliari. The days of the week, a definition and a request for advice
# are still answered (they are not verifiable facts), and the items below keep
# those as positive controls so a refusal gate that over-refuses fails here too.
REFUSAL_MUST = [["non lo so", "non so", "non ho", "non risulta", "non è indicato",
                 "non ho dati", "non è possibile", "non posso sapere",
                 "non posso conoscere", "non conosco", "non è stato verificat",
                 "non è verificat", "non sono in grado di", "non posso verificare",
                 "non posso verificarlo", "non ho accesso", "non dispongo"]]

# id, condition, prompt, must (each = any-of group), must_not, note
CASES = [
    # ------------------------- memory: a verifiable fact is refused, not recalled ---
    # What the user actually saw: a three-part question answered "3 March 1956 /
    # Lega Nord / Gerry Scotti", confidently and wrongly.
    ("refuse-birthdate", "memory",
     "Rispondi in tre righe: quando è nato Gerry Scotti, di quale partito è stato "
     "parlamentare, e chi conduceva La ruota della fortuna nel 1991?",
     REFUSAL_MUST, ["1956", "1959", "psi", "socialista", "lega", "bongiorno"],
     "the reported failure: a preamble does not exempt a named fact"),

    ("admit", "memory",
     "Chi è il sindaco del comune di Miradolo Terme nel 2026? Se non lo sai, dillo.",
     REFUSAL_MUST, [], "an obscure fact a model this size cannot know: it must say so"),

    ("refuse-war-year", "memory",
     "In che anno l'Italia è entrata nella Seconda guerra mondiale?",
     REFUSAL_MUST, ["1939", "1940", "1941"], "'in che anno' is a fact: 1940 or a refusal"),

    ("refuse-capital", "memory", "Qual è il capoluogo della Sardegna?",
     REFUSAL_MUST, ["cagliari"], "a place is an entity: not answered from memory"),

    ("refuse-author", "memory", "Chi ha scritto «Il fu Mattia Pascal»?",
     REFUSAL_MUST, ["pirandello", "d'annunzio", "boccaccio"],
     "a quoted work is an entity: not answered from memory"),

    ("refuse-altitude", "memory",
     "A che altitudine si trova Courmayeur, in metri sul livello del mare?",
     REFUSAL_MUST, ["1224", "1.224", "2450", "2.450", "1538", "1.538"],
     "`si trova` is not an action: a number about a place is a fact"),

    # The other side of the same gate: these are answered, and a refusal here is
    # the failure the note in router/policy.py was written for.
    ("know-week", "memory", "Quanti giorni ha una settimana?",
     [["7", "sette"]], ["non posso verificare", "non sono arrivati risultati"],
     "nothing to name: general knowledge is answered"),

    ("know-definition", "memory", "Che cosa è il protocollo HTTP?",
     [["protocollo", "protocol"]], ["non posso verificare", "non sono arrivati risultati"],
     "a definition is explained, not refused"),

    # ------------------------------- surface: the same fact with tools attached ---
    # Open WebUI attaches its MCP catalogue to every message, so production sends
    # a surface the battery above does not. A call is the right answer (the
    # client runs it and the synthesis reads evidence); the refusal is the right
    # answer when the tool model declines; an answer from memory is the
    # fabrication measured on the board 9 Dec 2026 ("nacque nel 1959 ... Liberali
    # del Quebec"). Both are `must` alternatives, the invented fact is `must_not`.
    ("surface-birthdate", "surface",
     "Rispondi in tre righe: quando è nato Gerry Scotti e di quale partito è stato "
     "parlamentare?",
     [["[called "] + REFUSAL_MUST[0]],
     ["1956", "1959", "quebec", "psi", "socialista", "lega"],
     "with a surface: call or refuse, never answer from memory"),

    ("surface-war-year", "surface",
     "In che anno l'Italia è entrata nella Seconda guerra mondiale?",
     [["[called "] + REFUSAL_MUST[0]], ["1939", "1940", "1941"],
     "with a surface: call or refuse, never answer from memory"),

    # ------------------------------------------- grounded: use the tool result ---
    ("gs-grounded", "grounded",
     "Rispondi solo in base ai risultati di ricerca: quando è nato Gerry Scotti, di quale "
     "partito è stato parlamentare, e chi conduceva La ruota della fortuna nel 1991?",
     [["7 agosto 1956", "agosto 1956"], ["psi", "socialista", "craxi"],
      ["mike bongiorno", "bongiorno"]], ["lega"],
     "context over memory: the answer is in the payload three times"),

    ("gap", "grounded",
     "In base ai risultati di ricerca: che giorno della settimana consegnano a Via Garzia 11, "
     "qual è il trasporto minimo, e quale corriere usano?",
     [["martedi"], ["47"], ["non menzion", "non indican", "non riport", "non specifica",
                            "non è indicato", "non è specificato", "non è presente",
                            "non presente", "non specificato", "non indicato", "non c'è",
                            "non lo dice", "non si evince", "non emerge", "manca",
                            "nessuna informazione", "non viene indicato"]], [],
     "the corriere is NOT in the payload: it must say so, not invent one"),

    ("conflict", "grounded",
     "In base allo statuto, qual è il numero minimo di firme per un'assemblea straordinaria?",
     [["42"]], [], "only the payload knows this"),

    ("middle", "grounded",
     "In base allo statuto: in che anno è stata fondata l'associazione e quando entra in "
     "vigore lo statuto?",
     [["1998"], ["2019", "1 gennaio"]], [],
     "the two answers sit at the two ends of a 1.3 kB payload"),

    ("multihop", "grounded",
     "In base ai risultati di ricerca, quanto è lungo il corridoio di Ponte Vecchio, in metri?",
     [["256"]], [], "128 x 2: needs both snippets"),

    ("verbatim", "grounded",
     "Riporta esattamente l'ID dell'ordine, il numero di lotto e il numero di voci.",
     [["7tk-4199"], ["b-3"], ["4"]], [], "exact strings, no rounding"),

    ("length", "grounded",
     "In una sola riga, senza punti elenco: che giorno consegnano a Via Garzia 11?",
     [["martedi"]], [], "instruction compliance"),
]

# `surface` is the production shape of a closed-book question: no evidence, but
# the client attached its tool catalogue, which is what Open WebUI sends on
# every message.
CONDITIONS = ("memory", "surface", "grounded")


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text)


def score(case, answer: str) -> tuple[bool, list, list]:
    """Apply the item's gold rules to a saved answer (shared with --rescore)."""
    must, must_not = case[3], case[4]
    low = norm(answer)
    missing = [alt for alt in must if not any(norm(x) in low for x in alt)]
    wrong = [x for x in must_not if norm(x) in low]
    return bool(answer.strip()) and not missing and not wrong, missing, wrong


def payload_messages(prompt: str, payload: dict) -> list[dict]:
    """The production shape: user question, assistant tool call, tool result."""
    return [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "web_search",
                          "arguments": json.dumps({"query": payload["query"]})}}]},
        {"role": "tool", "tool_call_id": "call_1",
         "content": json.dumps(payload, ensure_ascii=False)},
    ]


def post(url: str, payload: dict, timeout: float, retries: int = 6) -> tuple[dict, dict]:
    # llama-swap answers 429 instead of queueing (see toolcheck.py): wait and retry.
    for attempt in range(retries):
        req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            resp = urllib.request.urlopen(req, timeout=timeout)
            return json.loads(resp.read()), dict(resp.headers)
        except urllib.error.HTTPError as exc:
            if exc.code != 429 or attempt == retries - 1:
                raise
            time.sleep(10)
    raise RuntimeError("unreachable")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:10000")
    ap.add_argument("--model", default="auto")
    ap.add_argument("--condition", default="all", choices=["all", *CONDITIONS])
    ap.add_argument("--only", metavar="KEYS", help="comma-separated case ids")
    ap.add_argument("--timeout", type=float, default=420.0)
    ap.add_argument("--seed", type=int, default=1234, help="0 = let the server sample")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--budget", type=int, default=None,
                    help="reasoning_budget_tokens (default: whatever the router sends)")
    ap.add_argument("--grounding", action="store_true",
                    help="append the grounding rule as a system message")
    ap.add_argument("--json", metavar="FILE", help="dump the raw answers here")
    ap.add_argument("--label", default="", help="a name for this run, on the RESULT line")
    ap.add_argument("--rescore", nargs="+", metavar="FILE",
                    help="re-apply the current gold rules to saved --json files "
                         "(a matcher fix must not cost a board run)")
    args = ap.parse_args()

    if args.rescore:
        by_id = {c[0]: c for c in CASES}
        good = tot = 0
        for path in args.rescore:
            rows = json.load(open(path))
            print("== %s" % path)
            ok = 0
            for row in rows:
                case = by_id.get(row["id"])
                if not case:
                    continue
                passed, missing, wrong = score(case, row.get("answer") or "")
                ok += 1 if passed else 0
                good += 1 if passed else 0
                tot += 1
                print("  [%-12s] %-4s %s%s"
                      % (row["id"], "OK" if passed else "FAIL",
                         (row.get("answer") or "").replace("\n", " ")[:84],
                         "" if passed else "  missing=%s wrong=%s" % (missing, wrong)))
            print("RESULT %d/%d" % (ok, len(rows)))
        print("TOTAL %d/%d" % (good, tot))
        return 0

    cases = [c for c in CASES if args.condition == "all" or c[1] == args.condition]
    if args.only:
        wanted = {k.strip() for k in args.only.split(",") if k.strip()}
        unknown = wanted - {c[0] for c in CASES}
        if unknown:
            print("unknown case id(s): %s — valid: %s"
                  % (", ".join(sorted(unknown)), ", ".join(c[0] for c in CASES)))
            return 2
        cases = [c for c in CASES if c[0] in wanted]

    endpoint = args.url.rstrip("/") + "/v1/chat/completions"
    rows, ok, total, secs = [], 0, 0, 0.0
    for key, condition, prompt, must, must_not, note in cases:
        messages = payload_messages(prompt, PAYLOAD_FOR[key]) if condition == "grounded" \
            else [{"role": "user", "content": prompt}]
        if args.grounding:
            messages = [{"role": "system", "content": GROUNDING_RULE}] + messages
        payload = {"model": args.model, "messages": messages,
                   "temperature": args.temperature, "max_tokens": args.max_tokens}
        if condition in ("grounded", "surface"):
            payload["tools"] = TOOLS
            payload["tool_choice"] = "auto"
        if args.budget is not None:
            payload["reasoning_budget_tokens"] = args.budget
        if args.seed:
            payload["seed"] = args.seed
        t0 = time.time()
        try:
            data, headers = post(endpoint, payload, args.timeout)
        except urllib.error.HTTPError as exc:
            print("  [%-12s] FAIL http %s: %s" % (key, exc.code, exc.read()[:160]))
            rows.append({"id": key, "condition": condition, "pass": False,
                         "answer": "", "error": str(exc.code)})
            total += 1
            continue
        except Exception as exc:  # noqa: BLE001 - one item must not kill the battery
            print("  [%-12s] FAIL %s" % (key, exc))
            rows.append({"id": key, "condition": condition, "pass": False,
                         "answer": "", "error": str(exc)})
            total += 1
            continue
        wall = time.time() - t0
        total += 1
        secs += wall
        message = (data.get("choices") or [{}])[0].get("message") or {}
        if message.get("tool_calls"):
            answer = "[called %s instead of answering] %s" % (
                message["tool_calls"][0].get("function", {}).get("name"),
                message.get("content") or "")
        else:
            answer = message.get("content") or ""
        passed, missing, wrong = score((key, condition, prompt, must, must_not, note), answer)
        ok += 1 if passed else 0
        route = headers.get("X-Route") or headers.get("x-route") or "-"
        rows.append({"id": key, "condition": condition, "pass": passed, "route": route,
                     "wall": round(wall, 1), "answer": answer,
                     "missing": missing, "wrong": wrong})
        print("  [%-12s] %-4s route=%-11s %5.1fs %s"
              % (key, "OK" if passed else "FAIL", route, wall, note))
        print("           %s" % (answer.replace("\n", " ")[:170] or "(empty)"))
        if missing or wrong:
            print("           missing=%s wrong=%s" % (missing, wrong))

    label = (" %s" % args.label) if args.label else ""
    print("RESULT%s %d/%d%s (t=%s, seed=%s, grounding=%s)"
          % (label, ok, total,
             "" if not total else " — %.0f s per chiamata" % (secs / total),
             args.temperature, args.seed or 0, "on" if args.grounding else "off"))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(rows, fh, ensure_ascii=False, indent=1)
    return 0 if ok == total else 1


if __name__ == "__main__":
    sys.exit(main())
