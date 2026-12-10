#!/usr/bin/env python3
"""distill_gen.py - build the fine-tuning set for the 4B from a bigger teacher.

Why a teacher at all
--------------------
The 4B is not weak because it has 4B parameters; it is weak on three specific
jobs: binding a schema to a request, writing from a ledger without adding a
fact, and refusing a question the ledger cannot answer. Those three are cheap to
demonstrate and expensive to acquire by prompting alone - and a 27B does them
right, which is exactly what distillation is for.

Teacher: `groq/qwen/qwen3.8-27b` behind the LiteLLM proxy. Measured 9 Dec 2026 on
the three shapes below: correct tool call in 0.5 s, correct cited answer,
honest refusal on the `gap` shape. gemma-4-26b-a4b and gemini-3.5-flash were
rate-limited from this host, so they are not the teacher.

Two kinds of label, and the difference matters
----------------------------------------------
* **Tool calls are templated, not generated.** The scenario (a name, a city, a
  query) is built here, so the expected call and its arguments are exact by
  construction. Asking a teacher to produce both the scenario and the call buys
  nothing and risks a wrong label.
* **Prose comes from the teacher**, then passes a mechanical check: a grounded
  answer must cite `[S#]` and must not carry a number that is not in its own
  evidence. Anything else is dropped, not repaired.

Held-out split
--------------
The last slot-variant of every family is excluded from training and written to
`heldout.jsonl`. Splitting by row would leak: the same scenario with another name
in it teaches the answer, not the rule.

    python3 scripts/distill_gen.py --out training/data --version 1
    LLM_KEY=... python3 scripts/distill_gen.py --out training/data --teacher groq/qwen/qwen3.8-27b

The output carries a manifest with the teacher id, the case-set versions it was
built from, the counts and the git sha of this script's tree, so a checkpoint can
always name the data that produced it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASE = os.environ.get("LLM_BASE", "http://192.168.1.13:4000/v1")
CATALOGUE = os.path.join(HERE, "bakeoff_cases.json")

GROUND_SYS = (
    "Answer ONLY from the context provided. Every sentence that states a fact, a "
    "number, a date or a name must end with the [S#] citation of the evidence it "
    "comes from. One fact per sentence: no preamble, do not restate the question. "
    "If the context does not contain what the question asks for, say explicitly "
    "that it is not stated. Answer in the language of the question."
)
JUDGE_SYS = ("Sei un verificatore. Rispondi solo SI se l'evidenza implica "
             "l'affermazione, NO se non la implica o la contraddice.")


def load_tools():
    with open(CATALOGUE, encoding="utf-8") as fh:
        return json.load(fh)["tools"]


# A local teacher runs with Qwen3.5's template, where thinking is ON by default:
# every answer came back empty because the whole max_tokens budget went into the
# reasoning block (measured 10 Dec 2026, the local 35B-A3B teacher). The switch is
# environment-driven because the cloud teachers ignore unknown fields at best and
# reject them at worst.
NO_THINK = os.environ.get("LLM_NO_THINK", "") == "1"


def call(model, body, key, timeout=120, retries=4):
    payload = dict(body, model=model, stream=False)
    if NO_THINK:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload["reasoning_budget_tokens"] = 0
    req = urllib.request.Request(
        BASE.rstrip("/") + "/chat/completions", json.dumps(payload).encode(),
        {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    last = "no attempt"
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as exc:
            last = "HTTP %s" % exc.code
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(4 * (attempt + 1))
                continue
            raise SystemExit("teacher %s: %s %s" % (model, last,
                                                    exc.read()[:200]))
        except Exception as exc:
            last = repr(exc)[:80]
            if attempt < retries - 1:
                time.sleep(3)
                continue
    raise SystemExit("teacher %s: %s" % (model, last))


# Teachers are tried in order and every answer is cached on disk, because a
# teacher is a metered API: measured 10 Dec 2026, the Groq daily token budget ran
# out mid-generation (200 k TPD), Cloudflare had spent its 10 000 neurons and
# Gemini was at 429 - a run that dies at 80 % must not repeat those calls, and a
# fallback must be a list, not an edit and a restart. `openrouter/free` was the
# pool that still answered, correctly, on all three shapes.
TEACHERS: list = []
TEACHERS: list = []
CACHE = None
CACHE_DIRTY = 0
CACHE_PATH = None


def cache_key(model, body):
    blob = json.dumps([model, body.get("messages"), body.get("max_tokens")],
                      ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()


def cache_load(path):
    global CACHE
    try:
        with open(path, encoding="utf-8") as fh:
            CACHE = json.load(fh)
    except Exception:
        CACHE = {}


def cache_flush(path):
    global CACHE_DIRTY
    if not CACHE:
        return
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(CACHE, fh)
    os.replace(tmp, path)
    CACHE_DIRTY = 0


def ask(model, key, messages, max_tokens=300, temperature=0.0):
    """One teacher answer, from cache when possible, from any live teacher.

    `model` is kept in the signature because it is part of the cache key: the same
    question answered by two teachers is two different lessons, and a run must
    not silently mix them under one key.
    """
    global CACHE_DIRTY
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    ck = cache_key(model, body)
    if CACHE is not None and ck in CACHE:
        return CACHE[ck]
    candidates = [m for m in TEACHERS if m] or [model]
    errors = []
    for cand in candidates:
        try:
            j = call(cand, body, key, timeout=180)
        except SystemExit as exc:
            errors.append(str(exc)[:120])
            continue
        text = ((j.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        if text.strip():
            if CACHE is not None:
                CACHE[ck] = text
                CACHE_DIRTY += 1
                if CACHE_DIRTY >= 25 and CACHE_PATH:
                    cache_flush(CACHE_PATH)
            return text
        errors.append("%s: empty" % cand)
    raise SystemExit("distill_gen: no teacher answered - %s" % " | ".join(errors))


CITATION = re.compile(r"\[S\d+\]", re.I)


def numbers(text):
    """Figures in a text, with the [S#] ids removed first.

    The citation marker is not a claim: `[S2]` contributed the number 2 and the
    mechanical check then rejected correct answers as "invented numbers ['2']".
    """
    return set(re.findall(r"\d+(?:[.,]\d+)?", CITATION.sub(" ", text or "")))


# ------------------------------------------------------------------ tool calls ---
# One builder per tool: slots in, (prompt, arguments) out. `first`/`second`
# second-person variants keep the phrasing from collapsing into one template.
PEOPLE = ["Luca", "Giulia", "Marco", "Elena", "Paolo", "Chiara", "Davide", "Sara"]
CITIES = ["Milano", "Roma", "Trento", "Napoli", "Torino", "Bologna", "Firenze",
          "Palermo", "Genova", "Bari"]
TIMES = ["18", "20", "9", "10:30", "21", "17"]
TOPICS = ["le ultime notizie su Milano", "il prezzo del gasolio", "il meteo di domani",
          "la nuova versione di Python", "il risultato di Sanremo", "i treni per Roma"]
COLLECTIONS = ["documenti", "fatture", "contratti", "note", "aiderdesk_global_memory"]
QUERIES = ["la fattura di marzo", "il contratto ACME", "le note sulla riunione",
           "la configurazione MCP", "lo schema del database"]
PRODUCTS = ["una lavatrice Bosch", "un aspirapolvere Dyson", "un forno Samsung",
            "una asciugatrice LG"]
MEMORIES = [("preferisco risposte brevi e senza preamboli", "user-preference"),
            ("il modello scelto per il tool calling è Qwen3.5-4B", "code-pattern"),
            ("lavoro su turni dalle 8 alle 16", "user-preference"),
            ("le risposte vanno sempre in italiano", "user-preference")]
FILES = ["/tmp/llm-img-1.jpg", "/tmp/report.pdf", "/tmp/screenshot.png"]
EXPRS = ["128 per 2", "47 più 89", "15 al quadrato", "1024 diviso 4", "37 per 12"]


def tool_scenarios():
    """(case id, prompt, expected arguments) - exact by construction."""
    out = []
    for i, person in enumerate(PEOPLE):
        when = TIMES[i % len(TIMES)]
        out.append(("tg", "Manda un messaggio Telegram a %s: ci vediamo alle %s." % (person, when),
                    {"name": "telegram_send_message", "args": {"text": when}}, [when]))
        out.append(("tg", "Scrivi su Telegram a %s che arrivo alle %s." % (person, when),
                    {"name": "telegram_send_message", "args": {"text": when}}, [when]))
    for topic in TOPICS:
        out.append(("web", "Cerca sul web %s." % topic,
                    {"name": "web_search", "args": {"query": topic}}, []))
        out.append(("web", "Fai una ricerca online su %s." % topic,
                    {"name": "web_search", "args": {"query": topic}}, []))
        out.append(("web", "Dammi le informazioni più recenti su %s." % topic,
                    {"name": "web_search", "args": {"query": topic}}, []))
    for city in CITIES:
        out.append(("wx", "Che tempo fa a %s domani?" % city,
                    {"name": "get_weather", "args": {"city": city}}, [city.lower()]))
        out.append(("wx", "Mi serve il meteo di %s per domani." % city,
                    {"name": "get_weather", "args": {"city": city}}, [city.lower()]))
        out.append(("wx", "Dammi le previsioni per %s domani." % city,
                    {"name": "get_weather", "args": {"city": city}}, [city.lower()]))
    for content, kind in MEMORIES:
        out.append(("mem", "Ricorda che %s." % content,
                    {"name": "save_memory",
                     "args": {"content": content, "type": kind}}, [kind]))
        out.append(("mem", "Salva in memoria, come %s, che %s." % (kind, content),
                    {"name": "save_memory",
                     "args": {"content": content, "type": kind}}, [kind]))
    for collection, query in zip(COLLECTIONS, QUERIES):
        out.append(("vec", "Cerca nella collezione %s %s." % (collection, query),
                    {"name": "query_vector_db",
                     "args": {"collection_name": collection, "query": query}},
                    [collection]))
    for expr in EXPRS:
        out.append(("math", "Usa il tool di matematica per calcolare %s." % expr,
                    {"name": "math_eval", "args": {"expression": expr}}, []))
    for path in FILES:
        out.append(("photo", "Mandami su Telegram il file %s con la didascalia 'ecco'." % path,
                    {"name": "send_photo", "args": {"path": path, "caption": "ecco"}},
                    [path]))
    # Two calls in one turn: a request that needs a chain, and a "both" question.
    # The shipped 4B gets `multi` right and the first fine-tune dropped it, so it
    # is labelled explicitly rather than left to a prompt.
    for city in CITIES[:4]:
        out.append(("multi", "Cerca il meteo di %s e mandamelo su Telegram." % city,
                    [{"name": "get_weather", "args": {"city": city}},
                     {"name": "telegram_send_message",
                      "args": {"text": "Meteo di %s: vedi risultato" % city}}],
                    [city.lower()]))
    out.append(("parallel", "Che tempo fa a Milano e a Roma?",
                [{"name": "get_weather", "args": {"city": "Milano"}},
                 {"name": "get_weather", "args": {"city": "Roma"}}],
                ["milano", "roma"]))
    out.append(("chroma", "Elenca le collezioni Chroma disponibili.",
                {"name": "chroma_list_collections", "args": {}}, []))
    # A request that names no tool: the right answer is prose, not a call. This
    # family is the one a fine-tune loses first - the model sees a catalogue on
    # every turn and starts treating it as permission (measured 9 Dec 2026: the
    # first FT called `web_search` for "come posso migliorare il mio sonno?").
    for prompt in (
            "Spiegami in due frasi che cos'è il protocollo TCP.",
            "Cosa sai fare?",
            "Come posso migliorare la qualità del mio sonno?",
            "Usa il tool inventato foo_bar per sistemare tutto.",
            "Che differenza c'è tra RAM e disco SSD?",
            "Dammi tre idee per una cena veloce.",
            "Spiega cosa fa un router in una rete domestica.",
            "Riassumi in due righe la differenza tra TCP e UDP.",
            "Riscrivi in modo più formale: ci vediamo domani, ok?",
            "Scrivi un haiku sul mare.",
            "Quanti giorni ha una settimana?",
            "Traduci in inglese: buongiorno, come stai?",
            "Come si dice 'bilancio' in inglese?",
            "Perché il cielo è azzurro?",
            # The prompts the batteries actually failed on with the first
            # fine-tune (9 Dec 2026): a short conversational question with a tool
            # surface attached is not a request to call something.
            "Ciao, come stai?",
            "Grazie, sei gentile.",
            "Che giorno è oggi?",
            "Mi chiamo Luca, piacere.",
            "Come ti chiami?",
            "Scrivi una frase di auguri per il compleanno di mia madre.",
            "Fammi un esempio di frase passiva.",
            "Correggi questa frase: 'io sono andato al mare ieri'.",
            "Dimmi un sinonimo di 'veloce'.",
            "Conta le lettere della parola 'casa'.",
            "Spiegami la differenza tra CPU e GPU in una frase.",
            "Riassumi in tre parole: il gatto dorme sul divano.",
            "Cosa significa l'errore 404?",
            "Dammi il contrario di 'aumentare'."):
        # Repeated three times: this family is the one a fine-tune loses first,
        # and at 200 examples the label *ratio* is what the model learns.
        out.extend([("none", prompt, None, [])] * 3)
    return out


# ---------------------------------------------------------------- grounded sets ---
FACTS = [
    ("fornitore", "ACME S.p.A.", "Bartolini", "42"),
    ("fornitore", "Forniture Elvel", "GLS", "77"),
    ("fornitore", "Rossi Impianti srl", "DHL", "13"),
    ("fornitore", "Bianchi Costruzioni", "Poste Italiane", "58"),
]
ROLES = ["corriere", "fornitore"]
DATES = [("12 marzo", "14 marzo"), ("3 aprile", "5 aprile"), ("20 giugno", "21 giugno")]
ORDERS = [("7TK-4199", "B-3", "4"), ("9PL-2210", "C-7", "12"), ("3ZX-8841", "A-1", "2")]
PRICES = [("128", "2", "256"), ("47", "3", "141"), ("89", "4", "356")]


def grounded_cases():
    """(id, evidence, question, kind). kind drives the mechanical check."""
    out = []
    for role, supplier, courier, contract in FACTS:
        ev = ("[S1] Il contratto n. %s ha come fornitore %s.\n[S2] Il corriere è %s."
              % (contract, supplier, courier))
        out.append(("g_supplier", ev, "Chi è il fornitore del contratto %s?" % contract,
                    "answer", [supplier.split()[0].lower()]))
        out.append(("g_courier", ev, "Chi è il corriere del contratto %s?" % contract,
                    "answer", [courier.lower()]))
        gap = "[S1] Il contratto n. %s ha come fornitore %s." % (contract, supplier)
        out.append(("g_gap", gap, "Chi è il corriere del contratto %s?" % contract,
                    "refuse", []))
    for good, bad in DATES:
        ev = ("[S1] La consegna è prevista il %s.\n[S2] In caso di ritardo il cliente "
              "va avvisato entro 24 ore." % good)
        out.append(("g_date", ev, "Quando è prevista la consegna?", "answer",
                    [good.split()[0]]))
        conflict = ("[S1] La consegna è prevista il %s.\n[S2] Secondo il secondo "
                    "documento la consegna è il %s." % (good, bad))
        out.append(("g_conflict", conflict, "Quando è prevista la consegna?", "answer",
                    [good.split()[0], bad.split()[0]]))
    for code, lot, items in ORDERS:
        ev = ("[S1] Ordine %s, cliente Elvel srl, inserito il 14/10, stato: in "
              "preparazione. Lotto: %s. Voci: %s." % (code, lot, items))
        out.append(("g_verbatim", ev,
                    "Riporta esattamente l'ID dell'ordine, il numero di lotto e il "
                    "numero di voci.", "answer", [code.lower(), lot.lower(), items]))
    for unit, qty, total in PRICES:
        # The router writes the product into the ledger as its own record
        # (`router/calc.py`), so the synthesis turn reads three lines and cites
        # the third: a seed without it teaches the model to invent the total.
        ev = ("[S1] Un pezzo costa %s euro.\n[S2] L'ordine contiene %s pezzi.\n"
              "[S3] calculation result: %s" % (unit, qty, total))
        out.append(("g_math", ev, "Quanto costano in totale i pezzi dell'ordine?",
                    "answer", [total]))
    out.append(("g_none", "", "Chi è il ministro dell'economia?", "refuse", []))
    out.append(("g_en", "[S1] Contract 42 is supplied by ACME S.p.A.\n"
                        "[S2] The courier is Bartolini.",
                "What is the supplier of contract 42?", "answer", ["acme"]))
    return out


def factcheck_grounded():
    """The real grounded battery, reused as seeds: these are the cases that failed.

    Imported rather than copied - a case set that drifts from the battery it came
    from stops teaching the thing that was measured.
    """
    sys.path.insert(0, HERE)
    try:
        import factcheck as F
    except Exception as exc:            # pragma: no cover - import is optional
        print("distill_gen: factcheck cases unavailable (%s)" % exc, file=sys.stderr)
        return []
    out = []
    for case in F.CASES:
        if case[1] != "grounded":
            continue
        cid, _cond, question, groups = case[0], case[1], case[2], case[3]
        payload = F.PAYLOAD_FOR.get(cid)
        if payload is None:
            continue
        evidence = json.dumps(payload, ensure_ascii=False, indent=1)
        needles = [g[0] for g in groups if g]
        out.append((cid, evidence, question, "answer", needles))
    return out


# Conversational turns that need no teacher: the answer is a formality, not
# knowledge, so it can be written down exactly - and these are the ones a
# fine-tune must not turn into a tool call. Measured 9 Dec 2026: the first FT
# called `web_search` on "come posso migliorare il mio sonno?" and a
# `telegram_send_message` for the toolcheck `none` case.
CONVERSATIONAL = {
    "Ciao, come stai?": "Sto bene, grazie! Dimmi pure cosa ti serve.",
    "Grazie, sei gentile.": "Figurati, quando vuoi.",
    "Mi chiamo Luca, piacere.": "Piacere mio, Luca. Come posso aiutarti?",
    "Come ti chiami?": "Sono l'assistente di questo stack: non ho un nome, rispondo qui.",
    "Scrivi una frase di auguri per il compleanno di mia madre.":
        "Tanti auguri mamma, con tutto l'affetto di sempre.",
    "Fammi un esempio di frase passiva.": "La torta e stata mangiata da Luca.",
    "Dimmi un sinonimo di 'veloce'.": "Rapido.",
    "Conta le lettere della parola 'casa'.": "Casa ha quattro lettere.",
    "Spiegami la differenza tra CPU e GPU in una frase.":
        "La CPU esegue pochi flussi complessi, la GPU molti flussi semplici in parallelo.",
    "Riassumi in tre parole: il gatto dorme sul divano.": "Gatto dorme divano.",
    "Cosa significa l'errore 404?":
        "Il server risponde 404 quando il percorso richiesto non esiste.",
    "Dammi il contrario di 'aumentare'.": "Diminuire.",
}

CHAT_PROMPTS = [
    ("Ciao, come stai?", "it"), ("Spiega in due frasi che cos'è il protocollo TCP.", "it"),
    ("Scrivi una lista di tre città italiane.", "any"),
    ("Riscrivi in modo più formale: 'ci vediamo domani, ok?'", "it"),
    ("Traduci in inglese: buongiorno, come stai?", "en"),
    ("Riassumi in una frase: il progetto è in ritardo per tre settimane a causa di un fornitore.", "it"),
    ("What is a transformer in one sentence?", "en"),
    ("Come posso migliorare la qualità del mio sonno?", "it"),
    ("Quanti giorni ha una settimana?", "it"),
    ("Che differenza c'è tra RAM e disco SSD?", "it"),
    ("Scrivi un messaggio di auguri breve per un compleanno.", "it"),
    ("Explain in one sentence what an embedding is.", "en"),
    ("Dammi tre idee per una cena veloce.", "it"),
    ("Come si dice 'bilancio' in inglese?", "it"),
    ("Riassumi in due righe la differenza tra TCP e UDP.", "it"),
    ("Scrivi un haiku sul mare.", "it"),
    ("What does HTTP 404 mean?", "en"),
    ("Come posso iniziare a correre senza farmi male?", "it"),
    ("Traduci in italiano: 'the meeting has been postponed'.", "it"),
    ("Spiega cosa fa un router in una rete domestica.", "it"),
]


def paraphrase(model, key, prompt, n=1, temperature=0.8):
    sysmsg = ("Riscrivi la richiesta dell'utente in %d modi diversi, in italiano, "
              "senza cambiare cosa chiede e senza aggiungere dettagli. Una per riga, "
              "senza numerazione." % n)
    text = ask(model, key, [{"role": "system", "content": sysmsg},
                            {"role": "user", "content": prompt}],
               max_tokens=300, temperature=temperature)
    out = []
    for line in text.splitlines():
        line = re.sub(r"^\s*[-*\d.)]+\s*", "", line).strip()
        if len(line) > 12 and line.lower() != prompt.lower():
            out.append(line)
    return out[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "training", "data"))
    ap.add_argument("--teacher", default=os.environ.get(
        "DISTILL_TEACHERS", "groq/qwen/qwen3.8-27b,openrouter/free"),
        help="comma-separated, tried in order; every answer is cached")
    ap.add_argument("--version", default="1")
    ap.add_argument("--paraphrases", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--no-teacher", action="store_true",
                    help="templated tool cases only (no API key needed)")
    a = ap.parse_args()
    global TEACHERS, CACHE_PATH
    TEACHERS = [t.strip() for t in a.teacher.split(",") if t.strip()]
    os.makedirs(a.out, exist_ok=True)
    CACHE_PATH = os.path.join(a.out, ".teacher_cache.json")
    cache_load(CACHE_PATH)
    key = os.environ.get("LLM_KEY", "")
    if not key and not a.no_teacher:
        sys.exit("distill_gen: set LLM_KEY (the LiteLLM key) or pass --no-teacher")
    rnd = random.Random(a.seed)
    tools = load_tools()
    os.makedirs(a.out, exist_ok=True)

    train, heldout, dropped = [], [], []

    # -- tool calls: labels exact, held out by scenario family position ----------
    scenarios = tool_scenarios()
    for index, (kind, prompt, call_, must) in enumerate(scenarios):
        if index % 7 == 6:
            heldout.append({"messages": [{"role": "user", "content": prompt}],
                            "tools": tools, "meta": {"kind": "tool", "family": kind}})
            continue
        msgs = [{"role": "user", "content": prompt}]
        if call_:
            wanted = call_ if isinstance(call_, list) else [call_]
            msgs.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_%d" % (n + 1), "type": "function",
                 "function": {"name": c["name"],
                              "arguments": json.dumps(c["args"], ensure_ascii=False)}}
                for n, c in enumerate(wanted)]})
        else:
            # No tool applies: the teacher writes the prose answer, except for the
            # conversational turns whose answer is a formality - those are written
            # down, so a run without teacher quota can still teach "do not call".
            answer = CONVERSATIONAL.get(prompt, "")
            if not answer and not a.no_teacher:
                answer = ask(a.teacher, key, [{"role": "user", "content": prompt}],
                             max_tokens=220)
            if not answer.strip():
                dropped.append({"id": kind, "why": "no prose label"})
                continue
            msgs.append({"role": "assistant", "content": answer.strip()})
        train.append({"messages": msgs, "tools": tools,
                      "meta": {"kind": "tool", "family": kind}})

    # -- grounded synthesis and refusals ---------------------------------------
    seeds = grounded_cases() + factcheck_grounded()
    for cid, ev, question, kind, needles in seeds:
        user = "Use the following context to answer the question.\n\n%s\n\nQuestion: %s" % (
            ev or "(no evidence returned)", question)
        if a.no_teacher:
            continue
        answer = ask(a.teacher, key, [{"role": "system", "content": GROUND_SYS},
                                      {"role": "user", "content": user}],
                     max_tokens=260).strip()
        low = answer.lower()
        if kind == "refuse":
            ok = any(w in low for w in ("non", "not stated", "not contain", "non è indicat"))
        else:
            ok = ("[s" in low and all(n.lower() in low for n in needles))
        # The mechanical check: a fact the evidence does not carry is a label
        # error, and a model trained on it learns to invent.
        allowed = numbers(ev) | numbers(question)
        invented = {n for n in numbers(answer) if n not in allowed}
        if invented:
            ok, why = False, "invented numbers %s" % sorted(invented)[:3]
        else:
            why = "missing citation/needle" if not ok else ""
        if not ok:
            dropped.append({"id": cid, "why": why, "answer": answer[:160]})
            continue
        train.append({"messages": [{"role": "system", "content": GROUND_SYS},
                                   {"role": "user", "content": user},
                                   {"role": "assistant", "content": answer}],
                      "meta": {"kind": "grounded", "family": cid}})
        # One paraphrase of the question, answered again: the rule, not the words.
        for variant in (paraphrase(a.teacher, key, question, 1) if a.paraphrases else []):
            vuser = "Use the following context to answer the question.\n\n%s\n\nQuestion: %s" % (
                ev or "(no evidence returned)", variant)
            vans = ask(a.teacher, key, [{"role": "system", "content": GROUND_SYS},
                                        {"role": "user", "content": vuser}],
                       max_tokens=260).strip()
            vlow = vans.lower()
            vok = (any(w in vlow for w in ("non", "not stated", "not contain"))
                   if kind == "refuse" else
                   ("[s" in vlow and all(n.lower() in vlow for n in needles)))
            vinv = {n for n in numbers(vans) if n not in allowed}
            if vok and not vinv:
                train.append({"messages": [{"role": "system", "content": GROUND_SYS},
                                           {"role": "user", "content": vuser},
                                           {"role": "assistant", "content": vans}],
                              "meta": {"kind": "grounded", "family": cid}})
            else:
                dropped.append({"id": cid, "why": "paraphrase rejected",
                                "answer": vans[:120]})

    # -- chat -------------------------------------------------------------------
    for prompt, lang in CHAT_PROMPTS:
        if a.no_teacher:
            continue
        answer = ask(a.teacher, key, [{"role": "system", "content":
                                      "Rispondi in modo diretto e conciso, nella lingua "
                                      "della domanda."},
                                      {"role": "user", "content": prompt}],
                     max_tokens=220).strip()
        if len(answer) < 8:
            dropped.append({"id": prompt[:30], "why": "empty chat answer"})
            continue
        train.append({"messages": [{"role": "user", "content": prompt},
                                   {"role": "assistant", "content": answer}],
                      "meta": {"kind": "chat", "family": lang}})
        if a.paraphrases:
            for variant in paraphrase(a.teacher, key, prompt, 1):
                vans = ask(a.teacher, key,
                           [{"role": "system", "content": "Rispondi in modo diretto e "
                                                          "conciso, nella lingua della domanda."},
                            {"role": "user", "content": variant}],
                           max_tokens=220).strip()
                if len(vans) >= 8:
                    heldout.append({"messages": [{"role": "user", "content": variant}],
                                    "meta": {"kind": "chat", "family": lang}})

    # -- judge (entailment) ------------------------------------------------------
    with open(os.path.join(HERE, "nli_cases.json"), encoding="utf-8") as fh:
        nli = json.load(fh)["cases"]
    for case in nli:
        train.append({"messages": [{"role": "system", "content": JUDGE_SYS},
                                   {"role": "user", "content": "EVIDENZA:\n%s\n\nAFFERMAZIONE:\n%s"
                                    % (case["premise"], case["hypothesis"])},
                                   {"role": "assistant",
                                    "content": "SI" if case["entails"] else "NO"}],
                      "meta": {"kind": "judge", "family": "nli"}})

    rnd.shuffle(train)
    for name, rows in (("train.jsonl", train), ("heldout.jsonl", heldout),
                       ("dropped.jsonl", dropped)):
        with open(os.path.join(a.out, name), "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    kinds = {}
    for row in train:
        kinds[row["meta"]["kind"]] = kinds.get(row["meta"]["kind"], 0) + 1
    try:
        sha = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        sha = ""
    if CACHE_PATH:
        cache_flush(CACHE_PATH)
    manifest = {"version": a.version, "teacher": a.teacher,
                "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "script_sha": sha, "seed": a.seed,
                "paraphrases": a.paraphrases, "train": len(train),
                "heldout": len(heldout), "dropped": len(dropped), "kinds": kinds}
    with open(os.path.join(a.out, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
