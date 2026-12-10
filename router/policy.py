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
# The definition spellings are here too: "Cos'è la Divina Commedia?" and "Che
# cosa è la Divina Commedia?" are one question, and only `is_concept` may exempt
# it — not the way it was typed. Measured 8 Dec 2026: the first was answered
# from memory, the second refused.
#
# It must not be a property of the *first word* either. Anchored at the start of
# the message, the same question was refused or answered depending on spelling:
# "Qual è il capoluogo della Sardegna?" was refused while "In che anno l'Italia è
# entrata nella Seconda guerra mondiale?" reached the chat tier and came back
# "7 settembre 1940 ... Pacto d'Alliance" (measured on the board, 9 Dec 2026),
# and a preamble ("Rispondi in tre righe: quando è nato ...") skipped the gate
# the same way. Both tiers get this class wrong when asked closed-book: the same
# four questions, no tools, temperature 0, answered 1941 / D'Annunzio /
# Courmayeur at 1 538 m on the chat tier and 1941 / Boccaccio / Courmayeur at
# 2 450 m in Switzerland on the reason tier. The question word is therefore
# recognised at the start of any clause (a greeting or a "Rispondi in ...:"
# preamble does not change the question), and the `in che <unit>` / `a che
# <measure>` spellings are the same question as `quando` / `quanto`.
FACT_RE = re.compile(
    r"(?:^|[.!?…:;\n])\s*(?:chi|cosa|che cosa|cos['’]?[eè]|che cos['’]?[eè]|quando|"
    r"dove|quanto|quanti|quante|qual|quale|quali|come si chiama|"
    r"in che (?:anno|mese|giorno|data|periodo|epoca|secolo|regione|provincia|"
    r"comune|citt[àa]|paese|nazione)|"
    r"a che (?:altitudine|altezza|distanza|profondit[àa]|latitudine|longitudine)|"
    r"who|what|when|where|how much|how many|which|in what year|what year)\b",
    re.I,
)

# A role, an office or a live datum: the answer changes with time and with the
# news, so it is a fact to verify, not general knowledge. "Chi è il ministro
# dell'economia italiano?" carries no capital letter to mark an entity, so it
# fell through every entity rule, reached the `trivial` shortcut and was answered
# by the chat model as **Giovanni Trebbiano** — a person who does not exist
# (measured on the board, 8 Dec 2026). The refusal gate now asks this too.
MUTABLE_RE = re.compile(
    r"\b(ministero|ministro|premier|presidente|capo dello stato|sindaco|"
    r"governatore|papa|pontefice|segretario|amministratore delegato|"
    r"ceo|cto|cfo|allenatore|commissario tecnico|nazionale|campione|vincitore|"
    r"classifica|prezzo|prezzi|costo|quotazione|versione attuale|"
    r"ultima versione|president|prime minister|mayor|governor|winner|"
    r"champion|coach|price|prices|current version|latest version)\b",
    re.I,
)

# A request for advice, a recommendation or an opinion. It is not verifiable and
# must not be refused: "Quanto dovrei spendere per un regalo?", "Dove mi conviene
# andare in vacanza con 500 euro?" and "Cosa le compro?" were answered with the
# anti-hallucination refusal — the exact sentence a missing source produces
# (measured on the board, 8 Dec 2026) — because each opens with a question word.
ADVICE_RE = re.compile(
    r"^\s*meglio\b"
    r"|\b(mi\s+consigli|consigliami|consiglieresti|che\s+consiglio|un\s+consiglio|"
    r"consigli\s+(?:su|per)|dovrei|devo\s+(?:fare|comprare|scegliere|prendere)|"
    r"mi\s+conviene|conviene|secondo\s+(?:te|voi)|vale\s+la\s+pena|"
    r"come\s+posso|come\s+faccio|idee\s+per|suggeriscimi|suggerimenti|"
    r"cosa\s+(?:le|gli|mi|ti)\s+(?:compro|regalo)|che\s+regalo|"
    r"should\s+i|should\s+we|what\s+do\s+you\s+(?:think|recommend|suggest)|"
    r"recommend|advice|worth\s+it|better\s+to|how\s+can\s+i|how\s+do\s+i|"
    r"suggest|any\s+ideas|your\s+opinion)\b",
    re.I,
)

# A question that asks what something *is*: an explanation, not a fact about a
# named entity. The factual gate below matched the spelling, not the intent —
# "Che cosa è il DNS?" was refused deterministically while "Cos'è il DNS?" (the
# same question, other spelling) was answered correctly, and "che cosa è un
# router LLM?" was refused while the model explains DNS, TCP/UDP, entropy and
# photosynthesis well without any evidence (measured on the board, 8 Dec 2026).
# A definition is exactly where a 1.7B is reliable; refusing it makes one model
# feel like two, so the gate has to tell a concept from an entity.
CONCEPT_RE = re.compile(
    r"\b(?:che\s+cos['’]?[eè]|cos['’]?[eè]"
    r"|che\s+cosa\s+(?:[eè]|sono|significa|vuol\s+dire|vuole\s+dire)"
    r"|cosa\s+(?:[eè]|sono|significa|vuol\s+dire|vuole\s+dire)"
    r"|che\s+(?:significa|vuol\s+dire|vuole\s+dire)"
    r"|significato\s+di|definizione\s+di|differenza\s+(?:tra|fra)"
    r"|come\s+(?:funziona|funzionano|si\s+usa|si\s+fa)\b"
    r"|what\s+(?:is|are)\s+(?:a|an|the)\b"
    r"|what\s+does\b.{0,60}?\bmean|what\s+do\s+you\s+mean"
    r"|meaning\s+of|definition\s+of|difference\s+between"
    r"|how\s+does\b.{0,60}?\bwork)", re.I)

# A quoted title, a quoted phrase or a straight quote pair: the question is about
# that object, and "Cos'è «Il fu Mattia Pascal»?" is a fact about a work, not a
# definition of a class.
QUOTED_RE = re.compile(r"[«»“”\"]|(?<![\w'’])['’][^'’]{2,}['’](?!\w)")

# Where a sentence starts, a capital is grammar and says nothing about a name.
_SENTENCE_START = ".!?…\n"
_CAPITAL_RE = re.compile(r"(?<![\w'’])[A-ZÀ-Þ][A-Za-zÀ-ÿ'’\-]+")
_YEAR_RE = re.compile(r"\b(?:1[5-9]|20)\d{2}\b")


def proper_names(text: str) -> list[str]:
    """Capitalised words that name something, not grammar.

    A capital at the start of a sentence is spelling; an all-caps token of 2-8
    letters is an acronym (DNS, HTTP, LLM). Everything else is a name — a
    person, a place, a work, a brand.
    """
    text = text or ""
    names = []
    for found in _CAPITAL_RE.finditer(text):
        word = found.group(0)
        if word.isupper() and 2 <= len(word) <= 8:
            continue
        before = text[:found.start()].rstrip()
        if not before or before[-1] in _SENTENCE_START:
            continue
        names.append(word)
    return names


def names_entity(text: str) -> bool:
    """True when the answer is a fact about a named or mutable entity.

    This is the *only* thing the refusal gate may refuse: a person, a place, a
    work, a role that changes with the news, a year. General knowledge with no
    entity in it ("quanti giorni ha una settimana?", "che cosa è il DNS?") has
    nothing to fabricate, so it is answered by the model it is routed to.
    """
    text = text or ""
    if proper_names(text):
        return True
    if MUTABLE_RE.search(text):
        return True
    return bool(_YEAR_RE.search(text))


def is_concept(text: str) -> bool:
    """True for a definition/explanation of a class, not a fact about an entity.

    Deterministic and conservative: it needs a definition pattern *and* no
    proper name outside the first word of a sentence. An all-caps token of 2-8
    letters is an acronym (DNS, HTTP, LLM), not a name. A quoted work, a
    capitalised mid-sentence word or a year is an entity, so the factual gate
    keeps it.
    """
    text = (text or "").strip()
    if not CONCEPT_RE.search(text):
        return False
    if QUOTED_RE.search(text):
        return False
    return not proper_names(text)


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
    # A short buying question carries almost no function words: "cerco un'asciugatrice
    # sotto i 55 cm" scored 1 and its fallback header came out in English (measured
    # 10 Dec 2026, the dryers-none research case).
    r"sotto|sopra|cerco|cerca|voglio|bisogno|meglio|buon[oa]|costa|prezzo|tra|fra|"
    r"cos[ìi]|pu[òo]|deve|essere|stato|anno|anni|oggi|ieri|domani|"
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


# Distinctive English function words only: "in", "on", "to", "of" are Italian
# words too, and counting them would let an Italian question look English. This
# is not a language detector — it is the "does the text carry any English at
# all" test that lets two Italian markers outrank a wrong model label.
ENGLISH_RE = re.compile(
    r"\b(the|what|who|whom|whose|which|when|where|why|how|is|are|was|were|"
    r"does|do|did|you|your|please|tell|about|can|could|would|should|this|"
    r"that|these|those|with|from|have|has|not|and|there|here|their|been)\b",
    re.I)


def english_score(text: str) -> int:
    """How many distinctively English function words `text` carries."""
    return len(ENGLISH_RE.findall(text or ""))


# An interrogative only Italian uses. Counted on its own because a question
# that is mostly a foreign name scores too low on function words: "Chi era
# Nikola Tesla?" has exactly one Italian marker ("chi"), the classifier labels
# it `en` because the name dominates, and the fixed refusal went out in
# English (measured on the board, 8 Dec 2026). A hyphen after the word keeps
# "chi-square" out of it.
ITALIAN_ASK_RE = re.compile(
    r"\b(chi|cosa|quale|quali|quanto|quanta|quanti|quante|dove|perch[ée]|"
    r"quando)\b(?!\s*-)",
    re.I,
)


def italian_ask(text: str) -> bool:
    """True when the question opens with an interrogative only Italian uses."""
    return bool(ITALIAN_ASK_RE.search(text or ""))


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


# "Che cosa sai di me?" is a question about the conversation, not about the
# assistant's capabilities: it matched META_RE ("che sai") and a user asking for
# a summary of what the model knows about them got the fixed self-description
# (measured on the board, 8 Dec 2026: five-turn thread, turn five -> "Sono auto,
# un assistente che gira interamente su un server locale..."). The thread itself
# is the assistant's own context, so it is answered from the history like any
# other turn, and no closed-book note belongs in front of it.
MEMORY_RE = re.compile(
    r"\b(?:di me|su di me|about me|what\s+(?:do|did)\s+you\s+know|ricord\w*|"
    r"sai\s+(?:di|del|della|dei|degli|delle|su|sul|sulla)\b|"
    r"conversazione|conversation|thread|chat history|cronologia|"
    r"ci siamo detti|detto prima|said before|told you|ho detto|i said|"
    r"riassumi\s+(?:la\s+|questa\s+)?(?:nostra\s+)?(?:chat|conversazione))\b",
    re.I)


def is_meta(text: str) -> bool:
    text = text or ""
    if MEMORY_RE.search(text):
        return False
    return bool(META_RE.search(text))


def is_about_memory(text: str) -> bool:
    """True for a question about the thread itself rather than the world.

    A *save* request is not a recall: "Ricordati che il mio provider preferito è
    X" matched `ricord\\w*` and left the tool route, so the save_memory call was
    never emitted and the tool battery dropped to 8/9 (measured on the board,
    8 Dec 2026). An action is never a question about the thread.
    """
    text = text or ""
    if ACTION_RE.search(text):
        return False
    return bool(MEMORY_RE.search(text))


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


# "A che altitudine si trova Courmayeur?" is a fact about a place, not an
# action: `trova` in ACTION_RE made the closed-book gate skip it and the chat
# tier answered 1 538 m (true 1 224 m, and the reason tier said 2 450 m in
# Switzerland — measured on the board, 9 Dec 2026). `si trova` is the locative,
# so it is removed before the action verbs are read; "cerca dove si trova X"
# keeps `cerca` and stays a tool turn.
LOCATIVE_RE = re.compile(r"\bsi\s+trova(?:no)?\b", re.I)


def is_action(text: str) -> bool:
    return bool(ACTION_RE.search(LOCATIVE_RE.sub(" ", text or "")))


def is_advice(text: str) -> bool:
    """True for a request for advice, a recommendation or an opinion."""
    return bool(ADVICE_RE.search(text or ""))


def is_fact(text: str) -> bool:
    return bool(FACT_RE.search(text or ""))


def is_followup(text: str, prior_turns: int) -> bool:
    """True for a short question in a conversation whose referent is above it.

    `prior_turns` is the number of earlier user turns. The turn must be short
    and carry no entity of its own ("a che piano lavora?", "e quanto costa?"):
    the answer lives in the thread, so the closed-book refusal would be wrong —
    the router refuses a fact it has no source for, but here the source is the
    conversation. A longer turn, or one that names something new, is a fresh
    question and keeps the normal rules.
    """
    text = (text or "").strip()
    if prior_turns < 1 or not text:
        return False
    if len(text.split()) > 12 or len(text) > 100:
        return False
    if "?" not in text:
        return False
    return not names_entity(text)


# A turn that leans on the thread instead of asking its own question. Short
# enough to be elliptical ("e quanto costa?", "come stai?", "perché?"), or
# opening with the conjunction, anaphor or imperative that only makes sense
# against what came before ("poi?", "approfondisci", "spiegami meglio il
# three-way handshake"). It is a *cheap* test used where re-deciding a turn
# costs a classifier call: `is_followup` answers a different question (does the
# turn have a referent above it?) and a standalone "Quali sono i tre fiumi più
# lunghi d'Europa?" passes it, because the refusal the frame avoids is not the
# same thing as the tier the turn deserves.
CONTINUATION_RE = re.compile(
    r"^(?:e|ed|and|ma|per[òo]|but|poi|anche|invece|quindi|allora|ok|okay|"
    r"approfondisci|continua|prosegui|spiegami|dimmi|fammi|mostrami|"
    r"perch[ée]|come mai|in che senso|tipo|ad esempio|esempio)\b",
    re.I,
)
CONTINUATION_WORDS = 6


def is_continuation(text: str) -> bool:
    """True for a short or elliptical turn that continues the thread."""
    text = (text or "").strip()
    if not text:
        return False
    if len(text.split()) <= CONTINUATION_WORDS:
        return True
    return bool(CONTINUATION_RE.match(text))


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
    """True only for a factual question about an entity with no evidence.

    A definition ("what is DNS", "what does HTTP mean", "difference between TCP
    and UDP") is an explanation, not a verifiable fact: it is answered, with the
    anti-invention note in front of the model, and never refused. Everything
    that names an entity keeps the refusal.
    """
    text = (question or "").strip()
    if not text or "?" not in text:
        return False
    if is_task_prompt(text) or is_meta(text) or DO_RE.search(text):
        return False
    if is_action(text):
        return False
    if is_advice(text):
        return False
    if is_concept(text):
        return False
    if not is_fact(text):
        return False
    return names_entity(text)


# ---------------------------------------------------------------- web expansion ---
# Questions that ask for a *choice* among products are the ones where the first
# result list is an affiliate guide and the real answer lives on an international
# site: "quale smartwatch misura la pressione" returned six no-name models in Italian
# and named Huawei only in the English variant of the same search (measured 10 Dec
# 2026). Only a selection question is worth an extra model call.
SELECTION_RE = re.compile(
    r"\b(quale|quali|miglior[ei]?|conviene|consigli[oi]?|consigliami|best|which|"
    r"top)\b", re.I)


def is_selection(text: str) -> bool:
    """Does this question ask to pick one, out of several?"""
    return bool(SELECTION_RE.search(text or ""))
