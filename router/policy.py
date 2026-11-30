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
    r"|\b(chi sei|cosa sei|come funzioni|come funziona|what are you|who are you|"
    r"your capabilities|help me|aiuto)\b",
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
    r"\b(il|lo|la|le|gli|che|quale|quanto|quanti|come|dove|perch[ée]|del|della|"
    r"dei|degli|delle|di|sono|[èe]|non|con|per|una|un|uno|nel|nella|mi|ti|ci|da|"
    r"su|al|alla|puoi|vorrei|grazie|prego|anche|pi[ùu]|questo|questa|quello|"
    r"quella|senza|entro|massimo|migliori|cosa|sai|sai fare|fare|dammi|dimmi|"
    r"serve|posso|devo|usare|utilizzare|funziona|hai|ho|avete|hanno|strumenti|"
    r"disposizione|potrei|saprei)\b",
    re.I,
)

# What the stack can actually do, per tool suffix. Used to build the answer to
# "cosa sai fare?" from the surface the client really connected, so the list
# cannot claim a capability that is not there.
CAPABILITIES = (
    ("web_search", "cercare sul web", "search the web"),
    ("search_and_read", "cercare e leggere una pagina in un colpo solo",
     "search and read a page in one call"),
    ("web_url_read", "leggere una pagina web", "read a web page"),
    ("searxng_web_search", "cercare sul web (motore locale)",
     "search the web (local engine)"),
    ("chroma_query_documents", "cercare nella memoria del progetto",
     "search the project memory"),
    ("read_image", "leggere un'immagine dal disco", "read an image from disk"),
    ("send_message", "mandare messaggi su Telegram", "send Telegram messages"),
    ("send_photo", "mandare immagini su Telegram", "send Telegram images"),
    ("send_document", "mandare documenti su Telegram", "send Telegram documents"),
    ("openterminal_run", "eseguire comandi nel terminale", "run shell commands"),
    ("openterminal_file", "leggere e scrivere file", "read and write files"),
    ("math_eval", "calcolare in modo esatto (SymPy)", "compute exactly (SymPy)"),
    ("math_solve", "risolvere equazioni", "solve equations"),
    ("math_algebra", "algebra simbolica", "symbolic algebra"),
    ("math_matrix", "matrici e algebra lineare", "matrices and linear algebra"),
    ("math_stats", "statistica", "statistics"),
    ("browser_", "pilotare un browser (screenshot, click, compilazione)",
     "drive a browser (screenshots, clicks, forms)"),
    ("take_screenshot", "fare screenshot di una pagina", "screenshot a page"),
    ("klaket_", "trascrivere audio e video", "transcribe audio and video"),
    ("find_tool", "cercare tra 100+ strumenti del catalogo",
     "look up 100+ catalogue tools"),
    ("run_tool", "eseguire qualsiasi strumento del catalogo",
     "run any catalogue tool"),
)


def language(text: str) -> str:
    return "it" if len(ITALIAN_RE.findall(text or "")) >= 2 else "en"


def is_task_prompt(text: str) -> bool:
    return bool(TASK_RE.search(text or ""))


def is_meta(text: str) -> bool:
    return bool(META_RE.search(text or ""))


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


def capability_text(tools: list, question: str = "") -> str:
    """A truthful answer to "what can you do?", built from the real surface."""
    names = listwise(tools)
    short = [n.rsplit("_", 1)[-1] if "_" in n else n for n in names]
    italian = language(question) == "it"
    lines = []
    for suffix, label_it, label_en in CAPABILITIES:
        if any(n == suffix or n.endswith("_" + suffix)
               or (suffix.endswith("_") and n.startswith(suffix))
               for n in names + short):
            label = label_it if italian else label_en
            if label not in lines:
                lines.append(label)
    if not lines:
        lines = ["rispondere a domande di cultura generale (senza fonti esterne)" if italian
                 else "answer general questions (with no external source)"]
    extra = ""
    if any(n.endswith("run_tool") for n in names + short):
        extra = (" Posso anche raggiungere il resto del catalogo MCP (oltre 100 "
                 "strumenti) con find_tool + run_tool." if italian else
                 " I can also reach the rest of the MCP catalogue (100+ tools) "
                 "with find_tool + run_tool.")
    body = "\n".join("- " + label for label in lines[:10])
    if italian:
        return "Posso:\n%s\n\nNon invento: se non ho una fonte te lo dico.%s" % (body, extra)
    return ("I can:\n%s\n\nI never invent facts: if there is no source, I say so.%s"
            % (body, extra))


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
