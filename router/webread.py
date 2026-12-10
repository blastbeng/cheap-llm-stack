"""A search snippet is a pointer, not an answer.

Measured on the board, 10 Dec 2026, from Open WebUI: "quale smartwatch nel 2026
misura anche la pressione del sangue?" produced a single `web_search`, whose
snippets announced a guide ("9 modelli di smartwatch per la pressione sanguigna,
pubblicata il 4 Dicembre 2026") without naming a single model. The synthesis turn
then did the honest thing and refused - twice, with the user asking again and
getting the same one-search-then-refuse.

The tool model does not take a second hop on its own: asked to, it answers in
prose (the same failure that made `find_tool`/`run_tool` router-driven, see
`metatools.py`). So the router takes it. After a search that returned links and no
page has been read in this request, the router emits one `web_url_read` on the
first real result and lets the synthesis turn read the article instead of the
pointer. One hop, once per request, and only when the surface it is talking to
actually has a reader.
"""

from __future__ import annotations

import json
import re

import policy as POLICY

URL_RE = re.compile(r"https?://[^\s\)\]\"'<>]+", re.I)

# Search engines answer with their own result pages; reading one gives the model
# the same snippet list it already has.
SEARCH_TOOLS = ("web_search", "search_web", "searxng_search", "searxng_web_search")
BORING = ("google.com/search", "google.it/search", "bing.com/search",
          "duckduckgo.com/?q", "duckduckgo.com/html", "search.html?", "/search?q=",
          "startpage.com", "qwant.com/?q", "searx.be")

# The reader answers 4000 characters unless told otherwise, and a 3908-char read of
# the smartwatch guide stopped exactly at the heading before the models: the hop
# happened, the names still were not in the prompt (measured 10 Dec 2026). Ask for
# the whole article and keep a bounded slice of it - 9000 chars is ~2200 tokens,
# which fits MAX_TOOL with the question and the ledger around it.
READ_CHARS = 40000

# What the router calls, in order of preference, and the argument shape.
READERS = (
    ("web_url_read", "url"),
    ("read_url", "url"),
    ("fetch_url", "url"),
    ("navigate_page", "url"),
    ("search_and_read", "query"),
)


def names_of(msg: dict) -> dict:
    """`{tool_call_id: function_name}` for one assistant message."""
    out = {}
    for call in (msg.get("tool_calls") or []):
        if not isinstance(call, dict):
            continue
        name = ((call.get("function") or {}).get("name") or "").strip()
        if name and call.get("id"):
            out[str(call["id"])] = name
    return out


def last_tool(msgs: list) -> tuple[int, str, str]:
    """(index, tool name, content) of the last tool reply, or (-1, '', '')."""
    ids: dict = {}
    for msg in msgs:
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            ids.update(names_of(msg))
    for i in range(len(msgs) - 1, -1, -1):
        msg = msgs[i]
        if isinstance(msg, dict) and msg.get("role") == "tool":
            name = ids.get(str(msg.get("tool_call_id") or ""), "")
            return i, name, str(msg.get("content") or "")
    return -1, "", ""


def already_read(msgs: list) -> bool:
    """Has this request already read a page? One hop, not a crawler."""
    for msg in msgs:
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            for name in names_of(msg).values():
                if any(name.endswith(r[0]) for r in READERS):
                    return True
    return False


def reader_in(tools: list) -> tuple[str, str, dict] | None:
    """The reader the client actually exposes: name, argument key, extra arguments.

    `extra` carries `maxLength` when the reader's own schema offers it, because the
    default 4000 characters is a teaser, not an article.
    """
    for wanted, arg in READERS:
        for tool in tools or []:
            fn = ((tool or {}).get("function") or {})
            name = fn.get("name") or ""
            if not name or not (name == wanted or name.endswith("_" + wanted)):
                continue
            props = ((fn.get("parameters") or {}).get("properties") or {})
            extra = {}
            if "maxLength" in props:
                extra["maxLength"] = READ_CHARS
            return name, arg, extra
    return None


NUM_LINE = re.compile(r"^\s*\d+[.)]\s+\S", re.M)
_WORD = re.compile(r"[a-zàèéìòù0-9]{4,}")


def _overlap(question: str, text: str) -> int:
    """Content words the question and this text have in common (no model)."""
    words = set(_WORD.findall((question or "").lower()))
    if not words:
        return 0
    return len(words & set(_WORD.findall((text or "")[:4000].lower())))

# The user telling the router that the evidence is incomplete. This outranks the
# evidence check: the page in hand can mention a brand in passing ("HarmonyOS di
# Huawei, usato su diversi smartwatch Huawei") without answering which model measures
# blood pressure, and that passing mention silenced the rule while the answer said
# the name was missing (measured 10 Dec 2026).
ASSERT_RE = re.compile(
    r"\b(so che (?:esiste|ci sono|si può|c'è)|esiste (?:anche )?(?:un[ao]?|il|la)\b|"
    r"c'è anche|sei sicuro|non è vero|ne sono sicuro|controlla (?:meglio|ancora|di nuovo)|"
    r"cerca (?:meglio|ancora|di nuovo|bene)|guarda (?:meglio|ancora))\b", re.I)


def looks_like_results(text: str) -> bool:
    """Is this a search result list, or a payload that happens to cite a link?

    The battery payloads are evidence blobs carrying a URL or two; reading them as a
    results list sent the router to `web_url_read` instead of answering (measured
    10 Dec 2026, seven factcheck cases). A result list is a numbered set of entries.
    """
    urls = URL_RE.findall(text or "")
    if len(urls) < 2 or len(text or "") > 6000:
        return False
    return len(NUM_LINE.findall(text or "")) >= 2


def first_url(text: str) -> str:
    for url in URL_RE.findall(text or ""):
        low = url.lower()
        if not any(mark in low for mark in BORING):
            return url.rstrip(".,;:")
    return ""


def topic_of(msgs: list) -> str:
    """The last open question, for a follow-up that only names a thing."""
    for msg in reversed(msgs):
        if isinstance(msg, dict) and msg.get("role") == "user":
            text = msg.get("content")
            if isinstance(text, str) and len(text.strip()) > 12:
                return text.strip()
    return ""


def after_an_answer(msgs: list) -> bool:
    """Is the last turn a fresh question after a completed answer?

    That is the shape the follow-up rule needs: a human turn that arrives *after* the
    router has already answered. A battery request ends on a tool reply, so nothing
    there is ever re-searched (and seven factcheck cases proved how expensive a wrong
    hop is).
    """
    if len(msgs) < 3:
        return False
    if not (isinstance(msgs[-1], dict) and msgs[-1].get("role") == "user"):
        return False
    for msg in reversed(msgs[:-1]):
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "assistant":
            return bool(str(msg.get("content") or "").strip())
        if msg.get("role") == "tool":
            return False
    return False


def followup_search(msgs: list, question: str, tools: list) -> dict | None:
    """A follow-up that introduces an entity the evidence never mentioned.

    Open WebUI, 10 Dec 2026: after an answer that listed six models, "So che esiste
    un Huawei che lo fa" was answered from the *same* ledger - "il contesto non
    menziona un Huawei" - which is true and useless: the user is telling the router
    that the evidence is incomplete, and the only correct move is another search.
    Mechanical rule: a proper name in this turn appears in none of the tool replies,
    so the ledger cannot answer it. The query joins the name to the open question.
    """
    if not msgs or not question or not after_an_answer(msgs):
        return None
    if not any(isinstance(m, dict) and m.get("role") == "tool" for m in msgs):
        return None
    names = [n for n in POLICY.proper_names(question)]
    if not names:
        return None
    # What counts as "the evidence already has it": a page the router read, not a
    # snippet that drops the name in passing. Measured 10 Dec 2026: "Huawei" appeared
    # once inside the search snippets of the Aranzulla guide, which silenced this rule
    # while no page, and therefore no answer, said anything about a Huawei watch.
    # Only the window the model actually reads counts (the router compacts a page to
    # ~2500 characters at admission).
    read_ids = set()
    for msg in msgs:
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            for cid, name in names_of(msg).items():
                if any(name.endswith(r[0]) for r in READERS):
                    read_ids.add(cid)
    tool_msgs = [m for m in msgs if isinstance(m, dict) and m.get("role") == "tool"]
    pages = [m for m in tool_msgs if str(m.get("tool_call_id")) in read_ids]
    seen = " ".join(str(m.get("content") or "")[:4000]
                    for m in (pages or tool_msgs)).lower()
    fresh = [n for n in names if n.lower() not in seen]
    if not fresh and not ASSERT_RE.search(question or ""):
        return None
    fresh = fresh or names
    if not fresh:
        return None
    target = None
    for tool in tools or []:
        name = ((tool or {}).get("function") or {}).get("name") or ""
        if any(name.endswith(s) for s in SEARCH_TOOLS):
            target = name
            break
    if not target:
        return None
    topic = topic_of([m for m in msgs if isinstance(m, dict) and m.get("role") == "user"
                      and str(m.get("content") or "").strip() != question.strip()])
    query = ("%s %s" % (fresh[0], topic)).strip()[:200] or fresh[0]
    return {"name": target, "args": {"query": query}, "why": "web-followup",
            "url": ""}


def read_urls(msgs: list) -> list[str]:
    """The pages this request has already read, from the calls it made."""
    out = []
    for msg in msgs:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        for call in (msg.get("tool_calls") or []):
            fn = ((call or {}).get("function") or {})
            name = fn.get("name") or ""
            if not any(name.endswith(r[0]) for r in READERS):
                continue
            try:
                url = (json.loads(fn.get("arguments") or "{}") or {}).get("url") or ""
            except Exception:
                url = ""
            if url:
                out.append(str(url))
    return out


# Words a result list capitalises that are not products: a heading, a price, a month.
GENERIC = {"guida", "migliori", "migliore", "prezzo", "prezzi", "offerte", "offerta",
           "recensione", "recensioni", "confronto", "classifica", "acquisto",
           "dicembre", "gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno",
           "luglio", "agosto", "settembre", "ottobre", "novembre", "indice",
           "introduzione", "conclusione", "domande", "risposte", "italia", "online"}


def snippet_names(msgs: list) -> set:
    """The brands the search itself mentioned: the vocabulary the page should share."""
    names = set()
    for msg in msgs:
        if not isinstance(msg, dict) or msg.get("role") != "tool":
            continue
        text = str(msg.get("content") or "")
        if not looks_like_results(text):
            continue
        urls = " ".join(URL_RE.findall(text)).lower()
        for found in POLICY.proper_names(text):
            low = found.lower().strip(".,;:!?\"'")
            if len(low) < 3 or low in GENERIC or low == "smartwatch":
                continue
            if low in urls:
                continue
            names.add(low)
    return names


def candidate_urls(msgs: list, question: str = "") -> list[str]:
    """Every result entry of every search reply, the one closest to the question first.

    Ordering by the number of capitalised words was tried and dropped: a product title
    from Amazon ("Nuovo Smartwatch Uomo Salute, ECG/HRV/BMI, AMOLED") counts as five
    names and beat the review that actually lists the watches.
    """
    ranked = []
    for msg in msgs:
        if not isinstance(msg, dict) or msg.get("role") != "tool":
            continue
        text = str(msg.get("content") or "")
        if not looks_like_results(text):
            continue
        for entry in re.split(r"(?m)^\s*\d+[.)]\s+", text):
            url = first_url(entry)
            if not url:
                continue
            ranked.append((_overlap(question, entry), len(entry), url))
    ranked.sort(key=lambda row: (-row[0], -row[1]))
    return [url for _o, _l, url in ranked]


def best_url(msgs: list, taken: list | None = None, question: str = "") -> str:
    """The first candidate that has not been read yet."""
    taken = [t for t in (taken or []) if t]
    for url in candidate_urls(msgs, question):
        if url in taken:
            continue
        return url
    return ""


def state(msgs: list, question: str, tools: list) -> dict | None:
    """The next hop, or None when the request is done with the web.

    Returns ``{"name", "args", "why"}``; the caller emits it as a tool call. The
    decision is deliberately mechanical: a search answered with links, no page
    read yet, and a reader on the surface.
    """
    index, name, content = last_tool(msgs)
    if index < 0:
        return None
    # A reader reply is asked the second-page question first: the once-per-request
    # rule below would otherwise end the turn on the wrong page.
    if any(name.endswith(r[0]) for r in READERS):
        # "Does this page speak the search's vocabulary?" is the signal that works:
        # counting capital letters counted "Guida" and "Indice" as products.
        names = snippet_names(msgs)
        low = str(content or "").lower()
        if not names or any(n in low for n in names):
            return None
        done = read_urls(msgs)
        if len(done) >= 2:
            return None
        target = reader_in(tools)
        next_url = best_url(msgs, taken=done, question=question)
        if not target or not next_url:
            return None
        return {"name": target[0], "args": {"url": next_url, **target[2]},
                "why": "web-read-again", "url": next_url}
    if already_read(msgs):
        return None
    if not any(name.endswith(s) for s in SEARCH_TOOLS):
        return None
    if not looks_like_results(content):
        return None
    url = best_url(msgs, question=question) or first_url(content)
    if not url:
        return None
    target = reader_in(tools)
    if target is None:
        return None
    tool, arg, extra = target
    args = {"url": url} if arg == "url" else {"query": (question or "")[:300]}
    args.update(extra)
    return {"name": tool, "args": args, "why": "web-read", "url": url}
