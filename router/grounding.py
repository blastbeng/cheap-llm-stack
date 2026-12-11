"""Evidence ledger and claim verification for the router.

The router used to trust the model to "answer from the tool result". Two text
models in a row (Moon-Beam, Nemotron-Bolt) showed that a 1-8B model on this
board will happily answer a fact it never read, or read a number and write a
different one. Prompt-level grounding is not a guarantee, so this module makes
it structural:

  * `evidence_items()` turns the `role: tool` messages of a conversation into a
    numbered ledger ([S1], [S2], ...) that is injected in front of the model;
  * `verify()` checks the answer back against that ledger, sentence by
    sentence, with three cheap signals: embedding similarity against the best
    evidence sentence, every number in the claim must appear in that evidence,
    and a capitalized token may not appear out of nowhere;
  * `repair_note()` builds the one retry prompt that asks for the flagged
    sentences to be rewritten from the evidence or dropped.

Nothing here is a model: it runs in milliseconds on the already-resident
embedding model and cannot itself hallucinate a fact. That is the point — a
second LLM judging the first is how error cascades happen (arXiv 2606.07937).
"""

from __future__ import annotations

import json
import os
import re
import sys
import time

import budget as BUDGET   # owns the cut; it imports nothing from here


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default

CITATION_RE = re.compile(r"\[[SC]\d{1,3}\]")
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
# A tool that returns a bare number (`math_eval` -> "256") is the answer, not
# chrome: the 40-char floor below would drop it and the synthesis turn would
# then be asked a calculation with no number in the ledger.
RESULT_RE = re.compile(r"^-?\d+(?:[.,]\d+)?$")
# Relationship words: "X è il corriere", "il fornitore è X". A claim with one of
# these must find the role AND the value in the SAME evidence item, otherwise it
# is binding two true entities with a relation the sources never stated.
ROLES = {"corriere", "spedizioniere", "trasportatore", "vettore", "venditore",
         "fornitore", "produttore", "autore", "gestore", "proprietario",
         "titolare", "distributore", "importatore", "installatore", "manutentore"}
ROLE_WORD_RE = re.compile(r"[A-Za-zÀ-ÿ]+")
WORD_RE = re.compile(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'’-]{2,}")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
URL_RE = re.compile(r"https?://[^\s\"'<>]+")

# Lines shorter than this are chrome ("Home", "Menu", "3 results"), not evidence.
MIN_EVIDENCE_CHARS = 40
_READERS = (("web_url_read", "url"), ("read_url", "url"), ("fetch_url", "url"),
            ("navigate_page", "url"), ("search_and_read", "query"))
_SEARCHES = ("web_search", "search_web", "searxng_search", "searxng_web_search")
MAX_EVIDENCE_ITEMS = 24
MAX_EVIDENCE_CHARS = 32000
# A claim shorter than this is a connective ("Ecco cosa ho trovato:"), not a fact.
MIN_CLAIM_CHARS = 20
# The selector's working budget for the question, in characters (~1 270 tokens
# at 3.14 chars/token, the ratio measured on the board on 2 Dec 2026). A
# question longer than this is a pasted document, and the tool surface does not
# need all of it: it is ranked against a batch of schemas that is ~1 500 tokens
# (measured: that batch alone costs 17-18 s of CPU prefill here), while
# embedding a full 4 294-token question costs over a minute. The window is the
# door, not the budget.
MAX_QUERY_CHARS = _env_int("ROUTER_MAX_QUERY_CHARS", 4000)


def _log(msg: str) -> None:
    """The router's log line; this module cannot import the router (it is
    imported by it), so it writes the same shape itself."""
    sys.stderr.write("%s llm-router %s\n"
                     % (time.strftime("%Y-%m-%dT%H:%M:%S"), msg))
    sys.stderr.flush()


def _text_of(content) -> str:
    """OpenAI message content is a string or a list of typed parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, dict):
                if isinstance(part.get("text"), str):
                    out.append(part["text"])
            elif isinstance(part, str):
                out.append(part)
        return "\n".join(out)
    return "" if content is None else str(content)


def _walk_leaves(value, key: str = "", depth: int = 0):
    """Yield every leaf of a tool result as `key: value`, whatever its shape.

    Numbers used to vanish here — `isinstance(value, str)` only, so a weather
    payload `{"min_c": 4, "max_c": 13}` flattened to `Milano\\nnuvoloso con
    schiarite` and the ledger had no 4 and no 13. The answer then quoted the
    real temperatures and the verifier, which requires every number of a claim
    to be in the evidence, called a correct sentence unsupported (measured on
    the board, 8 Dec 2026: `verify=caveat ratio=0.00 claims=0/2` on a right
    weather answer). The key is kept too: it is what the docstring already
    promised, and "max_c: 13" is what makes the number readable.
    """
    if depth > 6:
        return
    if isinstance(value, dict):
        for item_key, item in value.items():
            yield from _walk_leaves(item, str(item_key), depth + 1)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_leaves(item, key, depth + 1)
    elif isinstance(value, bool):
        yield "%s: %s" % (key, "true" if value else "false") if key else str(value)
    elif isinstance(value, (int, float)):
        yield "%s: %s" % (key, value) if key else str(value)
    elif isinstance(value, str):
        yield "%s: %s" % (key, value) if key else value


def tool_text(message: dict) -> str:
    """Flatten a tool message to plain text, keeping URLs and field names.

    A tool result is often `{"results": [{"title": ..., "url": ..., "snippet":
    ...}]}`. Dropping the keys loses "url:" as a signal, so objects are
    flattened as `key: value` rather than values alone.
    """
    content = message.get("content")
    raw = _text_of(content)
    if raw.lstrip().startswith(("{", "[")):
        try:
            parsed = json.loads(raw)
        except Exception:
            return raw
        lines = []
        for leaf in _walk_leaves(parsed):
            leaf = " ".join(leaf.split())
            if leaf:
                lines.append(leaf)
        return "\n".join(lines)
    return raw


def evidence_items(messages: list[dict], skip_ids: set | None = None) -> list[dict]:
    """Build the [S#] ledger from tool results, newest last.

    One item per meaningful line, so a claim can be tied to a specific
    sentence instead of a 6 kB blob. `source` keeps the first URL seen in the
    same tool message, which is what a citation footer needs. `skip_ids` are
    replies that are not evidence (a find_tool result is a list of schemas:
    its numbers are examples, not facts).
    """
    items: list[dict] = []
    skip_ids = skip_ids or set()
    # Which reply came from a page reader: a page read is the answer, a search hit is
    # the pointer that led to it, and the ranking has to know the difference.
    calls: dict = {}
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "assistant":
            for call in (message.get("tool_calls") or []):
                name = ((call or {}).get("function") or {}).get("name") or ""
                if name and call.get("id"):
                    calls[str(call["id"])] = name
    last_tool = -1
    for pos, message in enumerate(messages):
        if isinstance(message, dict) and message.get("role") == "tool" \
                and str(message.get("tool_call_id")) not in skip_ids:
            last_tool = pos
    for pos, message in enumerate(messages):
        if message.get("role") != "tool":
            continue
        if str(message.get("tool_call_id")) in skip_ids:
            continue
        newest = pos == last_tool
        tool_name = calls.get(str(message.get("tool_call_id")), "")
        kind = ("page" if any(tool_name.endswith(r[0]) for r in _READERS)
                else "search" if any(tool_name.endswith(t) for t in _SEARCHES)
                else "tool")
        text = tool_text(message)
        source = ""
        found = URL_RE.search(text)
        if found:
            source = found.group(0).rstrip(".,);")
        short = " ".join(text.split())
        if len(short) <= 24 and RESULT_RE.match(short):
            items.append({"id": "S%d" % (len(items) + 1),
                          "text": "calculation result: " + short, "source": source,
                          "kind": kind, "newest": newest})
            if len(items) >= MAX_EVIDENCE_ITEMS:
                return items
            continue
        before = len(items)
        for line in text.splitlines():
            line = " ".join(line.split())
            if len(line) < MIN_EVIDENCE_CHARS:
                continue
            # A bare URL is the source of the item, not a fact: keeping it makes
            # the ledger longer and lets a claim "match" the address instead of
            # the sentence that supports it.
            if URL_RE.fullmatch(line):
                continue
            if len(line) > 1200:
                line = line[:1200]
            items.append({"id": "S%d" % (len(items) + 1), "text": line,
                          "source": source, "kind": kind, "newest": newest})
            if len(items) >= MAX_EVIDENCE_ITEMS:
                return items
        # A compact structured result has no line of its own: `city: Milano`,
        # `max_c: 13` are all under MIN_EVIDENCE_CHARS, so the ledger came out
        # empty and every sentence about a *correct* answer scored unsupported.
        # One item for the whole record keeps the numbers and the labels; a
        # result that did yield lines is untouched.
        if len(items) == before and short and not RESULT_RE.match(short):
            items.append({"id": "S%d" % (len(items) + 1),
                          "text": short[:1200], "source": source, "kind": kind,
                          "newest": newest})
            if len(items) >= MAX_EVIDENCE_ITEMS:
                return items
    # Budget is counted on the rendered block, not on item count: 24 snippets of
    # 1.2 kB would still be a 28 kB prompt on a board that prefills at 40 tok/s.
    keep, used = [], 0
    for item in items:
        used += len(item["text"])
        if used > MAX_EVIDENCE_CHARS:
            break
        keep.append(item)
    return keep


def evidence_block(items: list[dict]) -> str:
    # The source URL is deliberately NOT shown to the model: it copied the
    # "— fonte: ..." suffix into its answers (measured on the multihop case).
    # The ledger keeps it for the verifier and for the client footer.
    return "\n".join("[%s] %s" % (item["id"], item["text"]) for item in items)


# Product names in a shopping list have a shape: "Popglory P125", "Watch D2",
# "KALINCO". `proper_names` is built for people and places and misses both the
# sentence-initial brand and the all-caps one (measured 10 Dec 2026).
CODE_RE = re.compile(r"\b[A-Z][A-Za-z]{2,}\s+[A-Z]{1,2}\d{1,4}\b")
CAPS_RE = re.compile(r"\b[A-Z]{4,}\b")


def product_names(text: str) -> list[str]:
    out = [m.group(0) for m in CODE_RE.finditer(text or "")]
    out += [m.group(0) for m in CAPS_RE.finditer(text or "")
            if m.group(0) not in ("HTTP", "HTTPS", "JSON", "AMOLED", "ECG", "HRV")]
    return out


def named_anchor(items: list[dict], limit: int = 8) -> list[str]:
    """Names the evidence keeps repeating: the products a list question asks for.

    A 4B that is told "if a datum is not in the evidence, say it is unavailable" will
    hedge on "quale smartwatch" even when the page lists six of them (measured
    10 Dec 2026, one run in three). The names it keeps repeating are the anchor that
    makes the hedge unnecessary, and they are read off the ledger, never generated.
    """
    counts: dict[str, int] = {}
    spelling: dict[str, str] = {}
    for item in items:
        for name in product_names(str(item.get("text", ""))):
            low = name.lower().strip(".,;:!?\"'")
            counts[low] = counts.get(low, 0) + 1
            spelling.setdefault(low, name.strip(".,;:!?\"'"))
    repeated = sorted(counts, key=lambda low: -counts[low])
    return [spelling[low] for low in repeated[:limit]]


def grounding_note(items: list[dict], question: str = "", plan: bool = False) -> str:
    # Only a "which X" question needs the anchor: on a plan that has already decided
    # ("fits: AEG ...") telling the model to list the repeated names made it list the
    # only repeated one and drop the fitting product (measured 10 Dec 2026, the
    # dryers case).
    import policy as POLICY
    # A plan has already picked a product: the anchor made it list the one name the
    # evidence repeated instead of the one the plan chose (dryers, 10 Dec 2026).
    anchor = [] if plan else (
        named_anchor(items) if POLICY.is_selection(question) else [])
    line = ("Names the evidence repeats (list them when the question asks which): %s\n"
            "List the products the evidence has: never open with 'the context does not "
            "list' while the names are right there.\n\n"
            % ", ".join(anchor)) if anchor else ""
    return (
        "AVAILABLE EVIDENCE (the only trustworthy material for this answer):\n"
        "%s\n\n"
        "%s"
        "RULES: every sentence that states a fact, a number, a date or a name must "
        "end with the citation of the evidence it comes from, for example [S2]. Do "
        "not use your own knowledge: if a datum is not in the evidence, write that "
        "it is unavailable. Never invent figures: report only the ones present. "
        "Answer in the user's language."
    ) % (evidence_block(items), line)


def claims(answer: str) -> list[str]:
    """Split an answer into candidate factual sentences.

    Markdown headings, table separators, list bullets with no verb and the
    citation footer are dropped: they carry no claim to verify, and counting
    them would make the verifier look worse than it is.
    """
    out = []
    for chunk in SENTENCE_RE.split(answer or ""):
        text = " ".join(chunk.split())
        text = text.lstrip("#*-•> ").strip()
        if len(text) < MIN_CLAIM_CHARS:
            continue
        if text.endswith("?") or text.endswith(":"):
            continue
        if set(text) <= set("-| :"):
            continue
        out.append(text)
    return out


def _numbers(text: str) -> set[str]:
    # 1.250 and 1250 are the same number for this check; 1,5 and 1.5 too.
    return {n.replace(".", "").replace(",", "") for n in NUMBER_RE.findall(text)}


def _capitalized(text: str) -> set[str]:
    stop = {"Il", "La", "Lo", "Le", "Gli", "I", "Un", "Una", "Uno", "E", "Ed", "O",
            "Ma", "Se", "Non", "Nel", "Nella", "Per", "Con", "Da", "Del", "Della",
            "The", "A", "An", "And", "Or", "But", "In", "On", "Of", "To", "It"}
    return {w for w in WORD_RE.findall(text) if w[:1].isupper() and w not in stop}


def _best(claim: str, items: list[dict], vectors: list[list[float]], claim_vec: list[float]):
    best, best_score = None, -1.0
    for item, vec in zip(items, vectors):
        score = _cosine(claim_vec, vec)
        if score > best_score:
            best, best_score = item, score
    return best, best_score


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


# Public alias: the router ranks evidence lines with the same measure the
# verifier uses, and two cosines would drift.
def cosine(a: list[float], b: list[float]) -> float:
    return _cosine(a, b)


def verify(answer: str, items: list[dict], embed_fn, threshold: float = 0.55,
           question: str = "", nli_fn=None, nli_min: float = 0.55) -> dict:
    """Check every claim against the ledger.

    Returns `{"total", "supported", "unsupported": [claim...], "ratio"}`.
    `ratio` is the supported share, so a caller can gate on it. The checks are
    deliberately conservative: a claim whose numbers or proper nouns are absent
    from its best evidence sentence is unsupported even when the embedding
    similarity is high, because paraphrase similarity does not notice a wrong
    date — which is exactly the failure this stack kept shipping.

    `question` is the user's turn: a number it already carried is the user's own
    premise, not a figure the model invented, so it is not held against the claim
    (the same rule `_adds_entity` applies to a name the question already had).
    Measured on the board, 8 Dec 2026: the correct gs-grounded answer "Nel 1991,
    La ruota della fortuna era condotta da Mike Bongiorno" was flagged unsupported
    only because 1991 came from the question and not from the snippet, and the
    client got a false "2 di 3 frasi non sono confermate" caveat. A wrong date the
    model writes that is neither in the question nor the evidence (1936 for 1956)
    is still caught.
    """
    claims_ = claims(answer)
    if not claims_:
        return {"total": 0, "supported": 0, "unsupported": [], "ratio": 1.0}
    if not items:
        return {"total": len(claims_), "supported": 0, "unsupported": claims_, "ratio": 0.0}

    texts = [item["text"] for item in items]
    vectors = embed_fn(texts)
    claim_vectors = embed_fn(claims_)
    # A sentence often combines two snippets ("nato il 7 agosto [S1]; deputato
    # dal 1992 [S2]"), so the best single sentence is the wrong yardstick: on a
    # correct answer the verifier flagged 2 of 3 sentences. The whole ledger is
    # a second, looser support path — numbers and names still have to appear in
    # it, which is what catches a wrong date even when the paraphrase matches.
    block = " ".join(texts)
    block_vec = embed_fn([block])[0]
    # The number check has to compare numbers, not substrings: `_numbers` folds
    # "0.2" and "0,2" to "02" and "1.250" to "1250", but the haystack was the raw
    # text, so every decimal claim was unsupported at any similarity (measured on
    # the board, 8 Dec 2026: "la precipitazione sarà di 0.2 mm" against
    # "precipitation_mm: 0.2" — cosine 0.68, flagged unsupported). Same fold on
    # both sides.
    haystack_numbers = _numbers(block + " " + " ".join(i["source"] for i in items))
    # Numbers the user already stated are premises, not claims to verify.
    question_numbers = _numbers(question or "")
    supported, unsupported, relations = 0, [], []
    for claim, vec in zip(claims_, claim_vectors):
        best, score = _best(claim, items, vectors, vec)
        ok = score >= threshold or _cosine(vec, block_vec) >= (threshold - 0.1)
        # The citation marker is not a fact: "[S1]" contributed the number
        # 1 to the check and made a correct sentence look unsupported.
        bare = CITATION_RE.sub(" ", claim)
        if not ok:
            # A compact record does not embed: the cosine between "Il numero di
            # voci è 4." and "Ordine 7TK-4199 ... Voci: 4." is below any sane
            # threshold, and the answer is still exact. The numbers are bound by
            # their label instead of by a vector (measured on the `verbatim`
            # case, 9 Dec 2026: 1/3 -> 3/3, no invented figure passes because the
            # number still has to be in the ledger).
            ok = _label_bound_numbers(bare, items, haystack_numbers | question_numbers)
        if ok:
            haystack = (block + " " + " ".join(i["source"] for i in items)).lower()
            missing_numbers = {n for n in _numbers(bare)
                               if n and n not in haystack_numbers
                               and n not in question_numbers}
            if missing_numbers:
                ok = False
            if ok:
                # A name that is nowhere in the evidence is the classic invented
                # detail ("ha condotto La Ruota della Fortuna" when it was not
                # there). Allow it only if most proper nouns do occur.
                names = _capitalized(bare)
                if names:
                    present = {n for n in names if n.lower() in haystack}
                    ok = len(present) >= max(1, len(names) - 1)
        # A wrong NUMBER is caught above; a wrong RELATION between two true
        # entities is not. On the `gap` case every name existed in the payload
        # ("Forniture Elvel" is the shop in the result title) but the payload
        # never said it was the courier. Bind role and value in one item.
        rel_ok = _relation_ok(bare, items)
        # A lexicon sees the role word and the value in one line; it cannot see
        # that the sentence asserts a different relation. The multilingual NLI
        # sidecar can: the evidence line is the premise, the claim is the
        # hypothesis, and a low entailment means the line does not support it.
        # Applied only to role claims (the documented weak spot) and skipped on
        # denials, which assert no relation. A sidecar that is missing or slow
        # returns None and leaves the old verdict untouched.
        if ok and rel_ok and nli_fn is not None and roles_of(bare) and not re.search(
                r"\b(non|nessun[oa]?|sconosciut[oa])\b", bare, re.I):
            premise = (best or {}).get("text") or ""
            try:
                entailment = nli_fn(premise, bare)
            except Exception:
                entailment = None
            if entailment is not None and entailment < nli_min:
                rel_ok = False
        if ok and rel_ok:
            supported += 1
        else:
            unsupported.append(claim)
            if not rel_ok:
                relations.append(claim)
    return {"total": len(claims_), "supported": supported,
            "unsupported": unsupported, "relations": relations,
            "ratio": supported / float(len(claims_))}


ITALIAN_HINT_RE = re.compile(
    r"\b(il|lo|la|le|gli|che|quale|quanto|quanti|come|dove|perché|del|della|dei|"
    r"sono|è|non|con|per|una|un|nel|nella)\b", re.I)


# The two sentences the pipeline writes itself: the denial of a role no evidence
# states, and the note appended when a repair is still ungrounded. They land inside
# the answer, so they speak the answer's language. Measured on the board, 2 Dec 2026,
# an Italian answer ended with an English "Not stated in the results: corriere."
# (the `gap` case of the factcheck battery): the content was right — the model
# declined instead of inventing a courier — and the user read two languages.
# `line_language` takes the code the classifier already returned for that question
# when the router has it (same cache, no extra model call) and falls back to the
# hint table above. Only the two languages this board actually serves have strings:
# anything else keeps the English sentence rather than a guess.
ANSWER_LINES = {
    "it": {"denial": "Nei risultati non è indicato: %s.",
           "caveat": "> verifica: %d di %d frasi non sono confermate dalle fonti qui "
                     "sopra; trattale come non verificate."},
    "en": {"denial": "Not stated in the results: %s.",
           "caveat": "> verification: %d of %d sentences are not supported by the "
                     "sources above; treat them as unverified."},
}


def line_language(question: str, language: str = "") -> str:
    """Which of the fixed sentences to write, for this question."""
    code = (language or "").strip().lower().split("-")[0].split("_")[0]
    if code in ANSWER_LINES:
        return code
    return "it" if ITALIAN_HINT_RE.search(question or "") else "en"


def denial_text(roles, question: str, language: str = "") -> str:
    """The deterministic "not stated" line, in the language of the answer."""
    roles = ", ".join(sorted(roles))
    return ANSWER_LINES[line_language(question, language)]["denial"] % roles


def caveat_text(missing: int, total: int, question: str, language: str = "") -> str:
    """The deterministic note after a repair that stayed ungrounded."""
    return ANSWER_LINES[line_language(question, language)]["caveat"] % (missing, total)


def roles_of(claim: str) -> set:
    """Relationship words a claim asserts ("corriere", "fornitore", ...)."""
    return {w.lower() for w in ROLE_WORD_RE.findall(claim or "")} & ROLES


# Words that carry no field name in a record: "il numero di voci" has to bind on
# "voci", not on "numero".
LABEL_STOP = {"the", "and", "for", "with", "from", "that", "this", "sono", "della",
              "delle", "degli", "nella", "nelle", "come", "anche", "quale", "quali",
              "numero", "totale", "valore", "quanto", "quanti", "quant", "dell",
              "sul", "sui", "una", "uno", "gli", "che", "non", "per", "con", "del",
              "dei", "dal", "alla", "allo", "alle"}


def _label_bound_numbers(claim: str, items: list[dict], allowed: set[str]) -> bool:
    """A numeric claim whose number is bound to its own label in the ledger.

    A compact record ("Ordine 7TK-4199 ... Lotto: B-3. Voci: 4.") embeds as one
    opaque blob: measured on the board, 9 Dec 2026, the `verbatim` case scored a
    correct answer 1/3 and the user got "2 di 3 frasi non sono confermate" over
    three exact strings. The cosine cannot see that "B-3" answers "numero di
    lotto", but the record can: the label sits next to the number.

    So a claim is supported when every number in it exists in the ledger AND at
    least one of its field words sits within 48 characters of that number in one
    item. A wrong figure is still caught (absent from the ledger), and a wrong
    role is still caught (`_relation_ok` + the judge), which is what keeps this
    from becoming a licence to invent.
    """
    numbers = re.findall(r"\d+(?:[.,]\d+)?", claim)
    if not numbers:
        return False
    if not all(n in allowed or n.replace(",", ".") in allowed for n in numbers):
        return False
    labels = [w for w in re.findall(r"[a-zàèéìòù]{4,}", claim.lower())
              if w not in LABEL_STOP]
    if not labels:
        return False
    for item in items:
        text = (item.get("text") or "").lower()
        for label in labels:
            for lm in re.finditer(r"\b%s\b" % re.escape(label), text):
                for number in numbers:
                    for nm in re.finditer(r"(?<!\d)%s(?!\d)" % re.escape(number), text):
                        if abs(nm.start() - lm.start()) <= 48:
                            return True
    return False


def _relation_ok(claim: str, items: list[dict]) -> bool:
    """True when a role claim ("X è il corriere") is stated by one evidence item."""
    roles = roles_of(claim)
    if not roles:
        return True
    # A denial ("il corriere non è indicato") asserts no relation: nothing to bind.
    if re.search(r"\b(non|nessun[oa]?|sconosciut[oa])\b", claim, re.I):
        return True
    names = _capitalized(claim)
    for item in items:
        text = (item.get("text") or "").lower()
        if not any(role in text for role in roles):
            continue
        if not names or any(name.lower() in text for name in names):
            return True
    return False


def repair_note(unsupported: list[str], items: list[dict]) -> str:
    flagged = "\n".join("- %s" % c for c in unsupported[:6])
    return (
        "The previous answer contains sentences the evidence does not support:\n"
        "%s\n\n"
        "Rewrite it in full using ONLY the evidence below. Every factual sentence "
        "must cite [S#]. Remove the details you cannot find, do not replace them "
        "with others. If the answer is not in the evidence, say so in one "
        "sentence.\n\n%s"
    ) % (flagged, evidence_block(items))


def citation_count(answer: str) -> int:
    return len(CITATION_RE.findall(answer or ""))


def tool_blurb(tool: dict) -> str:
    """Short text used to embed a tool schema for dynamic selection."""
    fn = tool.get("function") if isinstance(tool, dict) else None
    fn = fn or (tool or {})
    name = str(fn.get("name") or "")
    desc = str(fn.get("description") or "")
    params = fn.get("parameters") or {}
    props = params.get("properties") if isinstance(params, dict) else None
    keys = " ".join(list(props)[:8]) if isinstance(props, dict) else ""
    return ("%s %s %s" % (name, desc, keys)).strip()


def _lexical_rank(blurbs: list[str], text: str) -> list[int]:
    """Word-overlap ranking, the shape `select_tools` uses without embeddings."""
    q = {w.lower() for w in WORD_RE.findall(text or "")}
    if not q:
        return list(range(len(blurbs)))
    scored = [(len(q & {w.lower() for w in WORD_RE.findall(b)}), -i, i)
              for i, b in enumerate(blurbs)]
    scored.sort(reverse=True)
    return [i for _, _, i in scored]


def select_tools(tools: list, text: str, embed_fn, keep: int = 4,
                 always: set | None = None) -> tuple[list, list]:
    """Keep the tool schemas that matter for this request.

    Returns (kept, dropped_names). `always` holds names already used in the
    conversation: dropping a tool the loop is mid-way through breaks the
    history, and the model would then invent a call to a tool it cannot see.
    Measured on this board, 31 MCP schemas are 7 640 prompt tokens — two
    minutes of prefill before the first thought — and the literature on
    dynamic tool retrieval reports 23-104 % better call accuracy with a short
    relevant surface (arXiv 2512.17052).

    If the embedding call fails the ranking falls back to word overlap; the
    surface stays the same size, only the order can change. The question is
    clipped to `MAX_QUERY_CHARS` first: the score is against short schemas, and
    every character here is paid for in CPU prefill.
    """
    if not tools:
        return tools, []
    always = always or set()
    if len(tools) <= keep:
        return tools, []
    blurbs = [tool_blurb(t) for t in tools]
    try:
        vectors = embed_fn(blurbs)
        query = embed_fn([BUDGET.excerpt(text or "", MAX_QUERY_CHARS)])[0]
        scored = sorted(range(len(tools)), key=lambda i: _cosine(query, vectors[i]),
                        reverse=True)
    except Exception as exc:
        # This call measures, it does not answer, so its failure may cost the
        # ranking and must never cost the request: the exception used to escape
        # the handler thread and leave the client with a closed socket (board,
        # 2 Dec 2026, a long Open WebUI turn with 10 tool schemas). Overlap on
        # the words is the honest fallback — no model, no guess.
        scored = _lexical_rank(blurbs, text)
        _log("tool surface: embedding failed (%s: %s), ranked %d tool(s) lexically"
             % (type(exc).__name__, exc, len(blurbs)))
    chosen, used = [], set()
    for i, tool in enumerate(tools):
        name = (tool.get("function") or tool).get("name")
        if name in always:
            chosen.append(i)
            used.add(i)
    for i in scored:
        if len(chosen) >= keep:
            break
        if i not in used:
            chosen.append(i)
            used.add(i)
    chosen.sort()
    dropped = [(tools[i].get("function") or tools[i]).get("name")
               for i in range(len(tools)) if i not in used]
    return [tools[i] for i in chosen], dropped
