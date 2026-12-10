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

import re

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


def state(msgs: list, question: str, tools: list) -> dict | None:
    """The next hop, or None when the request is done with the web.

    Returns ``{"name", "args", "why"}``; the caller emits it as a tool call. The
    decision is deliberately mechanical: a search answered with links, no page
    read yet, and a reader on the surface.
    """
    if already_read(msgs):
        return None
    index, name, content = last_tool(msgs)
    if index < 0:
        return None
    if not any(name.endswith(s) for s in SEARCH_TOOLS):
        return None
    if not looks_like_results(content):
        return None
    url = first_url(content)
    if not url:
        return None
    target = reader_in(tools)
    if target is None:
        return None
    tool, arg, extra = target
    args = {"url": url} if arg == "url" else {"query": (question or "")[:300]}
    args.update(extra)
    return {"name": tool, "args": args, "why": "web-read", "url": url}
