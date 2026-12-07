"""Intent policy for the router: does this turn need a tool at all?

The router used to answer "the client offered tools" with "this is a tool
turn". Open WebUI attaches its MCP surface to every request, so *every*
message — "cosa sai fare?", "grazie", a title-generation task — was sent to
the 1.2B tool model, which then called `web_search` with a made-up query
(measured: "cosa sai fare" -> a snippet about 26 things to do at home).

The decision belongs to intent, not to the presence of a schema. This module
is the deterministic half of that decision: task prompts, capability
questions, chit-chat and explanations never call a tool; actions and fresh
facts do. Nothing here uses a model, so it costs microseconds and cannot
drift.
"""

from __future__ import annotations

import re

# Open WebUI's background jobs (title, tags, follow-ups, image prompt) are not
# conversations: they open with a `### Task:` block over a `### Chat History:`
# transcript. The router answered them with its anti-hallucination refusal
# (measured 30 Nov 2026: HTTP 200 + X-Verify: refused on a title request),
# which broke titles and tags and burned a turn.
TASK_RE = re.compile(r"###\s*Task:|###\s*Chat History:|<chat_history>", re.I)

META_RE = re.compile(
    r"\b(cosa|che cosa|che|what)\s+(sai|puoi|sapresti|sai fare|puoi fare|can you|"
    r"are you able|do you)\b"
    r"|\b(quali|che|which|what)\s+(tool|strumenti|capacit[àa]|funzion[ei]|mcp|"
    r"abilit[àa]|capabilities)\b"
    # "come funziona X" is a question about X, not about this assistant: it used
    # to match here and "spiegami come funziona la fotosintesi" was answered with
    # the capability list.
    r"|\b(chi sei|cosa sei|come funzioni tu|come funziona il router|what are you|"
    r"who are you|your capabilities|help me)\b",
    re.I,
)

CHITCHAT_RE = re.compile(
    r"^\s*(ciao|hey|hi|hello|buongiorno|buonasera|buonanotte|salve|grazie|thanks|"
    r"thank you|ok|okay|va bene|perfetto|ottimo|bene|certo|s[iì]|no|nope|"
    r"come stai|how are you)\b",
    re.I,
)

EXPLAIN_RE = re.compile(
    r"\b(traduci|traduzione|translate|riassumi|riassunto|summar(y|ize|ise)|"
    r"spiega|spiegami|explain|correggi|rewrite|riscrivi|parafrasa|paraphrase|"
    r"migliora il testo|rendi pi[ùu] (chiaro|breve))\b",
    re.I,
)

# An action only a tool can perform.
ACTION_RE = re.compile(
    r"\b(cerca|cercami|cercalo|cerca sul|search|look up|google|trova|find|"
    r"prezz[oi]|prices?|quanto costa|how much|offert[ae]|deals?|"
    r"meteo|weather|previsioni|forecast|temperatura|"
    r"calcola|calculate|risolvi|solve|derivata|derivative|integrale|integral|"
    r"ricorda|ricordati|remember|memorizza|salva (?:pure |questo |che )?|"
    r"manda|mandami|invia|inviami|send|notifica|notify|"
    r"apri|open the (?:page|link)|leggi (?:la pagina|il link|questo url|il file)|"
    r"read (?:the )?(?:page|link|url|file)|scarica|download|"
    r"trascrivi|transcribe|screenshot|istantanea|"
    r"confronta|compare|migliori|best|top\s*\d+|classifica|ranking|"
    r"immagine|foto|photo|picture|"
    r"naviga|clicca|compila|browser)\b",
    re.I,
)

# A prompt answered from the text itself: counting a sequence, arithmetic whose
# operands are given, reformatting, repetition. No tool can add anything to it.
# Measured on the board, 6 Dec 2026: "Conta da 1 a 5 separati da virgola. Solo i
# numeri." reached the tool tier (Open WebUI attaches its MCP surface to every
# turn), the 1.7B called web_search for it, and the turn cost 30 s and a search
# for a string it already had.
LOCAL_RE = re.compile(
    r"\b(conta|contare|contali|enumera|elenca|ripeti|ricopia|inverti|"
    r"maiuscol[oi]|minuscol[oi]|"
    r"count|enumerate|list the numbers|repeat|reverse|uppercase|lowercase)\b"
    r"|\bordina (?:in ordine )?alfabetic\w*",
    re.I,
)

# Arithmetic whose operands are both in the prompt: the answer is computed, not
# looked up, so a search is pure loss.
ARITH_RE = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?\s*[-+*/x×]\s*\d+")

# Anything here means the answer is not in the text: it needs a source. Checked
# against LOCAL_RE so "elenca i file in /tmp" or "conta i passeggeri del volo
# AZ123?" still keep the tool surface.
LOOKUP_RE = re.compile(
    r"\b(cerca|cercami|search|google|look up|trova|find|leggi|read|apri|open|"
    r"file|cartella|directory|shell|comando|command|terminal|esegui|"
    r"meteo|weather|previsioni|forecast|prezz[oi]|prices?|quanto costa|how much|"
    r"chi|who|quando|when|dove|where|url|https?|sito|site|wiki|notizie|news|"
    r"oggi|today|ieri|domani|tomorrow)\b",
    re.I,
)

# A question that expects a verifiable fact (the anti-hallucination gate).
FACT_RE = re.compile(
    r"^\s*(chi|cosa|che cosa|quando|dove|quanto|quanti|quante|quale|quali|come si "
    r"chiama|who|what|when|where|how much|how many|which)\b",
    re.I,
)

# A request to *do* something is never refused for lack of evidence.
DO_RE = re.compile(
    r"\b(mandami|mandalo|inviami|invia|scrivimi|scrivi|genera|crea|fai|"
    r"traduci|riassumi|spiega|correggi|riscrivi|aiutami|mostrami|"
    r"send me|write|create|make|generate|translate|summarize|explain|"
    r"rewrite|help me|show me)\b",
    re.I,
)

ITALIAN_RE = re.compile(
    r"\b(il|lo|la|le|gli|che|quale|quanto|quanti|quanta|quante|come|dove|perch[ée]|"
    r"del|della|dei|degli|delle|di|sono|[èe]|non|con|per|una|un|uno|nel|nella|"
    r"mi|ti|ci|da|su|al|alla|puoi|vorrei|grazie|prego|anche|pi[ùu]|questo|questa|"
    r"quello|quella|questi|queste|quelli|quelle|senza|entro|massimo|migliori|"
    r"cosa|sai|sai fare|fare|dammi|dimmi|serve|posso|devo|usare|utilizzare|"
    r"funziona|hai|ho|avete|hanno|strumenti|disposizione|potrei|saprei|chi|sei|"
    r"siamo|siete|chiami|quando|adesso|dopo|prima|ancora|sempre|mai|molto|molta|"
    r"molti|molte|poco|poca|pochi|poche|troppo|quindi|allora|mentre|durante|ogni|"
    r"tutto|tutta|tutti|tutte|altro|altra|altri|altre|stesso|stessa|cos[ìi]|gi[àa]|"
    r"noi|voi|loro|lui|lei|mio|mia|tuo|tua|suo|sua|per[òo]|invece|giorno|giorni|"
    r"oggi|ieri|domani|settimana|settimane|mese|mesi|anno|anni|ora|ore|minuti|"
    r"minuto|manca|mancano)\b",
    re.I,
)

# What the stack can actually do, per tool suffix. Used to build the answer to
# "cosa sai fare?" from the surface the client really connected, so the list
# cannot claim a capability that is not there.
# What the stack can actually do, per tool suffix, built from the surface the
# client really connected so the list cannot claim a capability that is not there.
# English only: this is data handed to the synthesis model, which writes the
# answer in the language of the question.
CAPABILITIES = (
    ("web_search", "search the web"),
    ("search_and_read", "search and read a page in one call"),
    ("web_url_read", "read a web page"),
    ("searxng_web_search", "search the web (local engine)"),
    ("chroma_query_documents", "search the project memory"),
    ("read_image", "read an image from disk"),
    ("send_message", "send Telegram messages"),
    ("send_photo", "send Telegram images"),
    ("send_document", "send Telegram documents"),
    ("openterminal_run", "run shell commands"),
    ("openterminal_file", "read and write files"),
    ("math_eval", "compute exactly (SymPy)"),
    ("math_solve", "solve equations"),
    ("math_algebra", "symbolic algebra"),
    ("math_matrix", "matrices and linear algebra"),
    ("math_stats", "statistics"),
    ("browser_", "drive a browser (screenshots, clicks, forms)"),
    ("take_screenshot", "screenshot a page"),
    ("klaket_", "transcribe audio and video"),
    ("find_tool", "look up 100+ catalogue tools"),
    ("run_tool", "run any catalogue tool"),
)


def italian_score(text: str) -> int:
    """How many Italian function words `text` carries (the deterministic hint).

    2 is the bar for `language_guess` (the classifier is silent); 3 is the bar
    for overriding a classifier label that contradicts the text, which is a
    stronger claim and needs a stronger signal.
    """
    return len(ITALIAN_RE.findall(text or ""))


def language_guess(text: str) -> str:
    """'it' when the text is unmistakably Italian, '' when it is not.

    The deterministic answer to "which language is this question", for the
    sentences the pipeline writes itself. It is deliberately asymmetric: two
    Italian function words are the bar, and *not* Italian is left unknown
    instead of being guessed as English, because a French or German question is
    not an English one and the fixed-sentence tables only carry it/en.

    The classifier that normally names the language is a model call; when it is
    unavailable (ROUTER_CLASSIFIER=0, a timeout, or a cached failure) this is
    the fallback that keeps an Italian refusal Italian. Measured on the board,
    7 Dec 2026, with the classifier silent: `language_code` returned '' and an
    Italian factual question was refused with the English sentence.
    """
    return "it" if italian_score(text) >= 2 else ""


def language(text: str) -> str:
    return language_guess(text) or "en"


def is_task_prompt(text: str) -> bool:
    return bool(TASK_RE.search(text or ""))


def is_meta(text: str) -> bool:
    return bool(META_RE.search(text or ""))


# "chi sei" is a question about the assistant, not about the tools it has: it
# used to land on the capability ledger and answer a self-description with tool
# records (measured 7 Dec 2026: "cosa sei?" -> "capability: answer general
# questions with no external source"). Identity is answered like any other
# question, by the model.
IDENTITY_RE = re.compile(
    r"\b(chi sei|cosa sei|chi siete|what are you|who are you|what is this model|"
    r"come ti chiami|what is your name|your capabilities)\b",
    re.I,
)


def is_identity(text: str) -> bool:
    return bool(IDENTITY_RE.search(text or ""))


def is_action(text: str) -> bool:
    return bool(ACTION_RE.search(text or ""))


def is_fact(text: str) -> bool:
    return bool(FACT_RE.search(text or ""))


def listwise(tools: list) -> list[str]:
    names = []
    for entry in tools or []:
        fn = (entry or {}).get("function") or entry or {}
        name = fn.get("name")
        if isinstance(name, str):
            names.append(name)
    return names


def capability_items(tools: list) -> list[dict]:
    """The connected surface as ledger records, for the synthesis turn.

    Empty when nothing recognisable is connected: the ledger describes the
    client's tools, so with no tools there is nothing to describe and the
    question is answered like any other. It used to fall back to a record named
    "answer general questions with no external source", which the model then
    quoted back verbatim as the answer (measured 7 Dec 2026).
    """
    names = listwise(tools)
    short = [n.rsplit("_", 1)[-1] if "_" in n else n for n in names]
    labels = []
    for suffix, label in CAPABILITIES:
        if any(n == suffix or n.endswith("_" + suffix)
               or (suffix.endswith("_") and n.startswith(suffix))
               for n in names + short):
            if label not in labels:
                labels.append(label)
    if not labels:
        return []
    items = [{"id": "S%d" % (index + 1), "source": "",
              "text": "capability: %s" % label}
             for index, label in enumerate(labels[:10])]
    if any(n.endswith("run_tool") for n in names + short):
        items.append({"id": "S%d" % (len(items) + 1), "source": "",
                      "text": "capability: reach the rest of the MCP catalogue "
                              "(100+ tools) with find_tool + run_tool"})
    return items


def needs_tools(question: str, messages: list, body: dict) -> bool:
    """Does the newest user turn need a tool, even though one is offered?

    Conservative on purpose: only the cases that were visibly broken are
    excluded (meta, chit-chat, task prompts, pure rewriting). Everything else
    keeps the old behaviour, so a client that counts on the model choosing a
    tool still gets that chance.
    """
    text = (question or "").strip()
    if not text:
        return False
    if is_task_prompt(text) or is_meta(text):
        return False
    # A local job: the answer is in the prompt. Excluded only when nothing in
    # the text points outside it, and — for anything that reads as a question —
    # only when the operands are both given (see ARITH_RE).
    arithmetic = ARITH_RE.search(text)
    if (LOCAL_RE.search(text) or arithmetic) and not LOOKUP_RE.search(text) and (
            "?" not in text or arithmetic):
        return False
    if EXPLAIN_RE.search(text) and not is_action(text):
        return False
    if CHITCHAT_RE.search(text) and len(text.split()) <= 6 and not is_action(text):
        return False
    return True


def refusal_allowed(question: str) -> bool:
    """True only for a factual question about an entity with no evidence."""
    text = (question or "").strip()
    if not text or "?" not in text:
        return False
    if is_task_prompt(text) or is_meta(text) or DO_RE.search(text):
        return False
    if is_action(text):
        return False
    return is_fact(text)
