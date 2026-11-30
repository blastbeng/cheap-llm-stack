"""Deterministic research and image plans: the agent loop the small models cannot run.

On this board the 1.2B tool model answers a deep instruction with one search and
then the synthesis turn writes the answer from a 1.5 kB snippet. Measured on the
dryers automation (30 Nov 2026): one `search_and_read`, a comparator page that
answered 403, and a final answer that copied the example line out of the prompt
("Bosch WQG233D40 — €649 — [Unieuro](https://...)").

A 1.2B cannot be taught to plan a multi-source comparison, but it does not have
to: the plan is a function of the instruction (category, constraints, shops,
brands, how many results), the extraction is a regex over the pages, and the
answer is a formatting step. The router therefore emits the tool calls itself —
the same mechanism already used for `find_tool`/`run_tool` — and the models are
left with formatting and with the tools nobody wrote a plan for.

State is reconstructed from the conversation on every hop (which queries ran,
which pages were read, what was extracted), so a restart loses nothing and the
whole loop is testable offline with fixtures.

Nothing here invents a field: a candidate without a readable price or depth is
reported as incomplete, not completed.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from urllib.parse import quote_plus

import extract as X
import metatools as MT
import policy as P

# A hop costs one tool result that the client resends forever: ~4-6 kB, i.e.
# ~1.5 k tokens, plus the tool schemas (~2.4 k once). 11 hops is ~18 k of raw
# history, which the proxy in front can fit; 14 was the run that hit the wall.
# It is a cap, not a target: the plan stops as soon as it has enough products.
MAX_HOPS = int(os.environ.get("ROUTER_RESEARCH_MAX_HOPS", "11"))
MAX_READS = int(os.environ.get("ROUTER_RESEARCH_MAX_READS", "7"))
MAX_BROWSER = int(os.environ.get("ROUTER_RESEARCH_BROWSER_PAGES", "6"))
PAGE_CHARS = int(os.environ.get("ROUTER_RESEARCH_PAGE_CHARS", "6000"))

# Canonical plural used in the queries -> the words that identify it in a prompt.
CATEGORIES = {
    "asciugatrici": ("asciugatrice", "asciugatrici", "tumble dryer", "dryer"),
    "lavatrici": ("lavatrice", "lavatrici", "washing machine"),
    "lavastoviglie": ("lavastoviglie", "dishwasher"),
    "frigoriferi": ("frigorifero", "frigoriferi", "fridge", "refrigerator"),
    "condizionatori": ("condizionatore", "condizionatori", "air conditioner"),
    "forni": ("forno", "forni", "oven"),
    "cuffie": ("cuffie", "cuffia", "headphones"),
    "smartphone": ("smartphone", "telefono", "phone"),
    "televisori": ("televisore", "televisori", "tv"),
}

SHOP_NAMES = {
    "amazon": "amazon.it",
    "unieuro": "unieuro.it",
    "mediaworld": "mediaworld.it",
    "media world": "mediaworld.it",
    "euronics": "euronics.it",
    "trony": "trony.it",
    "expert": "expert.it",
    "eprice": "eprice.it",
    "yeppon": "yeppon.it",
    "idealo": "idealo.it",
    "trovaprezzi": "trovaprezzi.it",
}

# Comparator pages are useful to discover a model, not to certify a price.
COMPARATORS = ("idealo.it", "trovaprezzi.it")
# Retailers whose product pages are server-rendered (a plain read gets the spec
# table) come before the ones that need Chromium. Measured on this stack:
# eprice and yeppon answer with a full product page, Amazon with 5 953 chars of
# menus and no price.
SHOP_PRIORITY = ("eprice.it", "yeppon.it", "unieuro.it", "trony.it", "expert.it",
                 "monclick.it", "comet.it", "mediaworld.it", "euronics.it",
                 "amazon.it")

JS_SHOPS = ("amazon.it", "amazon.de", "mediaworld.it")

# A search engine is not always available (measured on this network: DuckDuckGo
# serves a bot challenge, Bing a shell, and the keyless SearXNG engines return
# MDN/Notepad++ pages for a dryer query). The shops' own search page is the
# fallback: one navigation returns product links, and the product page is then
# read like any other.
SHOP_SEARCH = {
    "amazon.it": "https://www.amazon.it/s?k={q}",
    "amazon.de": "https://www.amazon.de/s?k={q}",
    "mediaworld.it": "https://www.mediaworld.it/it/search?q={q}",
    "unieuro.it": "https://www.unieuro.it/online/search?text={q}",
    "euronics.it": "https://www.euronics.it/ricerca/?q={q}",
    "trony.it": "https://www.trony.it/ricerca?q={q}",
}

# `text` is capped at 4000 chars on purpose (measured 30 Nov 2026). Every tool
# result stays in the CLIENT's history and is resent on every hop, so this
# payload is what made a 14-hop run reach 27 k tokens and die with HTTP 413 at
# the proxy in front of the board. The price block of a JS shop sits above the
# fold; the spec table is read with web_url_read or by this same evaluate on
# the shop's own product page, never from the tail of innerText. 9000 chars of
# menus cost 2 600 tokens per product and bought nothing.
LINKS_JS = (
    "() => JSON.stringify({url: location.href,"
    " links: [...new Set([...document.querySelectorAll('a')].map(a => a.href)"
    " .filter(h => ['/dp/', '/d-', '/p/', '/product', '/-p-'].some(k => h.includes(k))))]"
    ".slice(0, 24),"
    " text: (document.body ? document.body.innerText : '').slice(0, 4000)})"
)
# The readable text of these is menus only, so the price needs the browser.
PAGE_MIN_CHARS = int(os.environ.get("ROUTER_RESEARCH_PAGE_MIN", "80"))
IMAGE_NOUN = re.compile(r"\b(immagine|foto|picture|photo|image|screenshot)\b", re.I)
GIVE_RE = re.compile(
    r"\b(mandami|mandarmi|mandamene|mandarmelo|inviami|inviarmi|inviarmela|"
    r"inviarmelo|mostrami|mostrarmi|fammi vedere|send me|show me|mi mandi|"
    r"mi invii|mi mostri|voglio|vorrei|you send)\b",
    re.I,
)
IMAGE_RE = re.compile(
    r"\b(immagine|foto|picture|photo|image|screenshot)\b[^.!?]{0,50}?"
    r"\b(?:di|del|dello|della|dei|degli|delle|of|about|su)\s+([^.!?,;]+)",
    re.I,
)


class Plan:
    def __init__(self, mode, question, category="", brands=None, shops=None,
                 constraints=None, want=3, notify=False, subject=""):
        self.mode = mode
        self.question = question
        self.category = category
        self.brands = brands or []
        self.shops = shops or []
        self.constraints = constraints or {}
        self.want = want
        self.notify = notify
        self.subject = subject

    def __repr__(self):  # logs only
        return "Plan(%s %s brands=%s shops=%s want=%s c=%s)" % (
            self.mode, self.category, self.brands[:3], self.shops[:3], self.want,
            self.constraints)


# --------------------------------------------------------------------- helpers
def _text_of(content):
    return MT._text_of(content)


KNOWN = ("web_search", "web_url_read", "search_and_read", "send_message",
         "send_photo", "send_document", "openterminal_run", "openterminal_file",
         "browser_navigate", "browser_evaluate", "run_tool", "find_tool",
         "read_image", "chroma_query_documents")


def _base(name: str) -> str:
    """`mcp-tools-lite_web_search` -> `web_search` (the prefix has underscores too)."""
    name = name or ""
    for known in KNOWN:
        if name == known or name.endswith("_" + known):
            return known
    head, _, tail = name.rpartition("_")
    return tail if head else name


def tool_name(tools: list, suffix: str):
    """The client's spelling of a flat tool, or None."""
    return MT.suffix_name(tools, suffix)


def _names(tools: list) -> list[str]:
    return [_base(n) for n in MT._names(tools)]


def call_names(tools: list, inner: str, args: dict):
    """(name, arguments) for `inner`, either flat or through run_tool."""
    flat = tool_name(tools, inner)
    if flat:
        return [(flat, args)]
    run = tool_name(tools, "run_tool")
    if run:
        return [(run, {"name": inner, "arguments": args})]
    return []


def _json_part(text: str):
    """The JSON payload of a `browser_evaluate` reply.

    The tool answers `### Result\n"<escaped json>"\n\n### Ran Playwright code`,
    so the value has to be decoded from its position and the trailer ignored:
    `json.loads` on the rest of the message fails.
    """
    start = text.find("### Result")
    chunk = text[start + 10:] if start >= 0 else text
    decoder = json.JSONDecoder()
    for opener in ('"', "{", "["):
        index = chunk.find(opener)
        if index < 0:
            continue
        try:
            value, _ = decoder.raw_decode(chunk, index)
            if isinstance(value, str):
                value, _ = decoder.raw_decode(value, 0)
            return value
        except Exception:
            continue
    return None


def _calls(messages: list) -> list[dict]:
    out = []
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            fn = call.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except Exception:
                args = {}
            out.append({"id": str(call.get("id")), "name": fn.get("name") or "",
                        "args": args if isinstance(args, dict) else {}})
    return out


def _results(messages: list) -> list[dict]:
    by_id = {call["id"]: call for call in _calls(messages)}
    out = []
    for message in messages or []:
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        call = by_id.get(str(message.get("tool_call_id"))) or {}
        out.append({"id": str(message.get("tool_call_id")),
                    "name": call.get("name") or "", "args": call.get("args") or {},
                    "text": _text_of(message.get("content"))})
    return out


# ------------------------------------------------------------------------ plan
def _category(text: str) -> str:
    low = (text or "").lower()
    for canonical, words in CATEGORIES.items():
        for word in words:
            if re.search(r"\b%s(?:s|es)?\b" % re.escape(word), low):
                return canonical
    return ""


def _brands(text: str) -> list[str]:
    found = []
    low = (text or "").lower()
    for brand in X.BRANDS:
        index = low.find(brand.lower())
        if index >= 0:
            found.append((index, brand))
    return [brand for _, brand in sorted(found)]


def _shops(text: str) -> list[str]:
    low = (text or "").lower()
    out = []
    for name, domain in SHOP_NAMES.items():
        index = low.find(name)
        if index >= 0:
            out.append((index, domain))
    for domain in X.SHOPS:
        index = low.find(domain)
        if index >= 0:
            out.append((index, domain))
    seen, ordered = set(), []
    for _, domain in sorted(out):
        if domain not in seen:
            seen.add(domain)
            ordered.append(domain)
    return ordered


def _constraints(text: str) -> dict:
    low = (text or "").lower()
    out = {}
    depth = (re.search(r"(?:profondit[àa]|depth|spessore)\D{0,24}(\d{2,3})\s*cm", low)
             or re.search(r"(?:max|massimo|entro|non oltre|≤|<=)\D{0,12}(\d{2,3})\s*cm", low)
             or re.search(r"(\d{2,3})\s*cm\D{0,16}(?:profondit|depth)", low))
    if depth:
        try:
            out["depth_max"] = int(depth.group(1))
        except Exception:
            pass
    capacity = re.search(r"(\d{1,2})\s*[-–]\s*(\d{1,2})\s*kg", low)
    if capacity:
        out["capacity_min"] = float(capacity.group(1))
        out["capacity_max"] = float(capacity.group(2))
    else:
        single = re.search(r"(\d{1,2}(?:[.,]\d)?)\s*kg", low)
        if single:
            out["capacity_min"] = float(single.group(1).replace(",", "."))
    classes = set()
    for found in re.finditer(
            r"\bclass(?:e|i)?\s+(?:energetica\s+|energy\s+)?"
            r"([a-g](?:\s*(?:[-–/,]|\bor\b|\bo\b|\be\b)\s*[a-g])*)", low):
        classes |= {m.group(1).upper()
                    for m in re.finditer(r"\b([a-g])\b", found.group(1))}
    if classes:
        out["classes"] = classes
    if re.search(r"pompa di calore|heat\s?pump", low):
        out["heat_pump"] = True
    return out


def _want(text: str) -> int:
    found = (re.search(r"(\d+)\s*[-–]\s*(\d+)\s+(?:modelli|models|prodotti|candidati)", text, re.I)
             or re.search(r"top\s*(\d+)", text, re.I)
             or re.search(r"(\d+)\s+(?:modelli|models|prodotti|candidati)", text, re.I))
    if not found:
        return 3
    try:
        value = int(found.group(1))
    except Exception:
        return 3
    return max(1, min(value, 6))


def _mode(text: str, category: str, plan: Plan) -> str:
    if not category:
        return ""
    words = len((text or "").split())
    strong = (words >= 40 or "RESEARCH" in (text or "").upper()
              or len(plan.shops) >= 2 or len(plan.constraints) >= 2
              or len(plan.brands) >= 2)
    if strong:
        return "research"
    if re.search(r"\b(cerca|cercami|migliori|best|prezz[oi]|prices?|confronta|"
                 r"compare|top|quanto costa|offerte?)\b", text or "", re.I):
        return "shopping"
    return ""


def image_subject(text: str):
    text = text or ""
    if not IMAGE_NOUN.search(text) or not GIVE_RE.search(text):
        return None
    found = IMAGE_RE.search(text)
    if not found:
        return None
    subject = (found.group(2) or "").strip(" .,:;!?\"'")
    if not subject:
        return None
    # "un'immagine di una asciugatrice": drop the leading article
    subject = re.sub(r"^(?:un[oa]?|il|lo|la|i|gli|le|the|a|an)\s+", "", subject, flags=re.I)
    subject = re.sub(r"^(?:sig\.?|signor[e]?)\s+", "", subject, flags=re.I)
    subject = subject[:80].strip()
    # "della pagina", "di questo": a pointer, not a subject to look up.
    if subject.lower() in ("pagina", "questa", "questo", "quello", "quella", "esso",
                           "essa", "lui", "lei", "it", "this", "that"):
        return None
    return subject


def plan_for(messages: list):
    """The plan this conversation is following, or None."""
    question = ""
    for message in reversed(messages or []):
        if isinstance(message, dict) and message.get("role") == "user":
            question = _text_of(message.get("content"))
            break
    question = (question or "").strip()
    if not question or P.is_task_prompt(question) or P.is_meta(question):
        return None

    subject = image_subject(question)
    if subject:
        return Plan("image", question, subject=subject)

    category = _category(question)
    if not category:
        return None
    plan = Plan("", question, category=category, brands=_brands(question),
                shops=_shops(question), constraints=_constraints(question),
                want=_want(question),
                notify=bool(re.search(r"telegram", question, re.I)))
    plan.mode = _mode(question, category, plan)
    return plan if plan.mode else None


# ------------------------------------------------------------------ extraction
def _collect(messages: list) -> dict:
    hops = sum(1 for m in messages or []
               if isinstance(m, dict) and m.get("tool_calls"))
    data = {"searches": [], "pages": {}, "thin": {}, "ld": {}, "shell": [],
            "sent": [], "browser": {}, "discovered": [], "shopsearch": [],
            "browser_hops": 0, "pending_browser": "", "hops": hops,
            "calls": len(_calls(messages))}
    for result in _results(messages):
        name, args = _base(result["name"]), result["args"] or {}
        if name == "run_tool":
            inner = str(args.get("name") or "")
            inner_args = args.get("arguments") or {}
            name, args = _base(inner), inner_args if isinstance(inner_args, dict) else {}
        text = result["text"]
        if name == "web_search":
            data["searches"].append((str(args.get("query") or ""), X.parse_search(text)))
        elif name == "search_and_read":
            url = str(args.get("url") or "")
            if url:
                data["pages"][url] = text
            data["searches"].append((str(args.get("query") or ""),
                                     X.parse_search(text) + X.parse_other(text)))
        elif name == "web_url_read":
            url = str(args.get("url") or "")
            if url:
                url = X.canonical(url)
                if len(text.strip()) >= PAGE_MIN_CHARS:
                    data["pages"][url] = text
                else:
                    # 44 chars is a bot wall, not a spec sheet: remember that it
                    # was tried (so it is not re-read) and leave it to the browser.
                    data["thin"][url] = text
        elif name == "browser_navigate":
            url = X.canonical(str(args.get("url") or ""))
            if url:
                data["browser"].setdefault(url, "")
                data["browser_hops"] += 1
                data["pending_browser"] = url
        elif name == "browser_evaluate":
            # Whatever came back, the navigation it belonged to is consumed: a
            # pending flag that only clears on a parseable payload loops the
            # same evaluate until the hop budget dies (measured live).
            payload = _json_part(text)
            url = X.canonical(str((payload or {}).get("url")
                                  or data["pending_browser"] or ""))
            data["pending_browser"] = ""
            if isinstance(payload, dict) and url:
                body = str(payload.get("text") or "")
                if len(body.strip()) >= PAGE_MIN_CHARS:
                    data["browser"][url] = body
                if payload.get("ld"):
                    data["ld"][url] = payload["ld"]
                for link in payload.get("links") or []:
                    link = X.canonical(str(link))
                    if link.startswith("http") and link not in data["discovered"]:
                        data["discovered"].append(link)
        elif name == "openterminal_run":
            data["shell"].append(text)
        elif name == "send_message":
            data["sent"].append("message")
        elif name == "send_photo":
            data["sent"].append("photo")
    return data


def _records(data: dict, plan: Plan) -> list[dict]:
    candidates = {}
    for _, rows in data["searches"]:
        for row in rows:
            url = X.canonical(row.get("url") or "")
            if not url:
                continue
            entry = candidates.setdefault(url, {"title": "", "snippet": ""})
            entry["title"] = entry["title"] or row.get("title") or ""
            entry["snippet"] = entry["snippet"] or row.get("snippet") or ""
    for url in data.get("discovered") or []:
        slug = url.rstrip("/").rsplit("/", 1)[-1].replace("-", " ")
        candidates.setdefault(url, {"title": slug[:120], "snippet": ""})
    records = []
    for url, entry in candidates.items():
        read = data["pages"].get(url) or data["browser"].get(url)
        if read:
            record = X.product(url, entry["title"], read, data["ld"].get(url))
        else:
            record = {"url": url, "shop": X.shop_of(url), "title": entry["title"],
                      "name": entry["title"], "brand": X.brand_of(entry["title"], url),
                      "price": None, "depth_cm": None, "capacity_kg": None,
                      "energy_class": None, "heat_pump": False, "text": ""}
        record["snippet"] = entry["snippet"]
        record["read"] = bool(read)
        if record.get("price") is not None:
            record["price_source"] = "page"
        elif (entry.get("snippet") and _trusted(url, plan)
              and _product_url(url) and not _host_in(url, COMPARATORS)):
            # The shop's own search snippet quotes a price the page hides behind
            # JavaScript ("Scheda informativa € 674,99 -4% € 649,99"). It is the
            # shop's number, but it is not read from the page: the report says so.
            price = X.snippet_price(entry["snippet"])
            if price is not None:
                record["price"] = price
                record["price_source"] = "snippet"
        records.append(record)
    return records


def _eligible(record: dict, plan: Plan) -> bool:
    # A record nobody can name is not a product ("? — €399 — [Trovaprezzi]").
    if not (record.get("brand") or (record.get("name")
                                    and record["name"].strip() not in ("", "?"))):
        return False
    constraints = plan.constraints
    energy = X.normalise_class(record.get("energy_class"))
    if constraints.get("classes") and energy and energy not in constraints["classes"]:
        return False
    depth = record.get("depth_cm")
    if constraints.get("depth_max") and depth and depth > constraints["depth_max"] + 0.6:
        return False
    capacity = record.get("capacity_kg")
    if constraints.get("capacity_min") and capacity and capacity < constraints["capacity_min"] - 0.1:
        return False
    if constraints.get("capacity_max") and capacity and capacity > constraints["capacity_max"] + 0.1:
        return False
    if constraints.get("heat_pump") and record.get("read") and not record.get("heat_pump"):
        return False
    return True


def _select(records: list[dict], plan: Plan) -> list[dict]:
    eligible = [r for r in records if _eligible(r, plan)]
    complete = [r for r in eligible if X.complete(r, need_depth=bool(plan.constraints.get("depth_max")))]
    partial = [r for r in eligible if r.get("price") and r not in complete]
    complete.sort(key=lambda r: (r.get("price") or 9e9))
    partial.sort(key=lambda r: (r.get("price") or 9e9))
    return complete + partial


def _host_in(url: str, domains) -> bool:
    host = X.host_of(url)
    return bool(host) and any(host == d or host.endswith("." + d) for d in domains)


def _trusted(url: str, plan: Plan) -> bool:
    """A page worth reading: a shop, a known retailer or a comparator."""
    return _host_in(url, list(plan.shops) + list(X.SHOPS))


PRODUCT_MARKS = ("/dp/", "/d-", "/p/", "/product", "/-p-", "/it/it/", ".html")


def _product_url(url: str) -> bool:
    """A detail page: the only page whose text carries price and spec table.

    A shop detail URL always carries a model code: `/dp/B0FG…`, `/d-65310909`,
    `/online/…/RC80V9AV2W-pidGOP…`. A category URL does not.
    """
    if _category_url(url):
        return False
    if any(mark in url for mark in PRODUCT_MARKS):
        return True
    last = url.rstrip("/").rsplit("/", 1)[-1]
    return len(last) >= 8 and sum(ch.isdigit() for ch in last) >= 4


def _category_url(url: str) -> bool:
    return any(x in url for x in ("/s?k=", "/search", "bestseller", "?q=", "/c/",
                                  "/categoria", "/brand/", "mkt-category", "/list"))


def _rank_urls(records: list[dict], plan: Plan) -> list[str]:
    """Product pages first: shops before comparators, detail URLs before SERPs.

    Only pages on a shop domain are read when there are enough of them. Measured
    live: an unfiltered read list spent the whole budget on brand category pages
    and on `amazon.mycareerhs.com` (a lookalike domain a SERP returned), and the
    answer had no product at all.
    """

    def score(record):
        url = record["url"]
        value = 0
        if _host_in(url, plan.shops):
            value -= 30
        if _host_in(url, COMPARATORS):
            value += 30
        if any(x in url for x in ("/dp/", "/p/", "-p-", "/product", "/it/it/",
                                 "scheda", ".html")):
            value -= 15
        if _category_url(url):
            value += 40
        if record.get("read"):
            value += 10
        return value

    trusted = [r for r in records if _trusted(r["url"], plan)]
    rest = [r for r in records if not _trusted(r["url"], plan)]
    pool = trusted if len(trusted) >= 2 else trusted + rest
    return [r["url"] for r in sorted(pool, key=score)]


def _queries(plan: Plan) -> list[str]:
    # Short queries. A nine-word constraint tail is what returned YouTube for a
    # `site:unieuro.it` search on this proxy; four to six tokens are handled.
    constraints = []
    low = plan.constraints.get("capacity_min")
    high = plan.constraints.get("capacity_max")
    if low and high and low != high:
        constraints.append("%g kg" % round((low + high) / 2.0))
    elif low:
        constraints.append("%g kg" % low)
    classes = plan.constraints.get("classes") or set()
    if classes:
        constraints.append("classe %s" % ("A" if "A" in classes else sorted(classes)[0]))
    tail = " ".join(constraints)
    # No `site:` operator: on this search stack it is treated as the word
    # "site" (measured: `site:eprice.it asciugatrice` returned the MDN "Site"
    # glossary page). Queries are product + constraints; the shops are reached
    # through their own search page when a SERP gives none.
    queries = [("%s %s" % (plan.category, tail)).strip(),
               ("%s migliori %d" % (plan.category, time.gmtime().tm_year)).strip()]
    for brand in plan.brands[:3]:
        queries.append(" ".join(x for x in (plan.category, brand, tail) if x))
    if plan.shops:
        # two shops whose product pages are readable, as a last-resort query
        for shop in [s for s in plan.shops if s not in COMPARATORS][:2]:
            queries.append((" ".join(x for x in (plan.category, X.SHOPS.get(shop, ""),
                                                 tail) if x)).strip())
    seen, out = set(), []
    for query in queries:
        query = " ".join(query.split())
        if query and query.lower() not in seen:
            seen.add(query.lower())
            out.append(query)
    return out


# ------------------------------------------------------------------- the loops
def _batch(calls: list[tuple]) -> dict:
    return {"action": "calls",
            "calls": [{"name": name, "args": args} for name, args in calls if name]}


def _shop_search_step(tools: list, plan: Plan, data: dict):
    """Ask a shop's own search page when the SERP gave no shop at all."""
    for shop in [s for s in sorted(plan.shops,
                                   key=lambda s: (SHOP_PRIORITY.index(s)
                                                  if s in SHOP_PRIORITY else 99))
                 if s in SHOP_SEARCH]:
        if shop in data["shopsearch"]:
            continue
        parts = [plan.category]
        low = plan.constraints.get("capacity_min")
        if low:
            parts.append("%g kg" % low)
        classes = plan.constraints.get("classes") or set()
        if classes:
            parts.append("classe %s" % ("A" if "A" in classes else sorted(classes)[0]))
        url = SHOP_SEARCH[shop].format(q=quote_plus(" ".join(parts)))
        calls = call_names(tools, "browser_navigate", {"url": url})
        if calls:
            data["shopsearch"].append(shop)
            return _batch(calls)
    return None


def _browser_step(tools: list, plan: Plan, data: dict, records: list[dict]):
    """Read a JS-only shop: navigate, then evaluate on the page it opened."""
    if data["browser_hops"] >= MAX_BROWSER:
        return None
    if data["pending_browser"]:
        calls = call_names(tools, "browser_evaluate", {"function": LINKS_JS})
        return _batch(calls) if calls else None
    target = next((r["url"] for r in records
                   if _host_in(r["url"], JS_SHOPS) and _product_url(r["url"])
                   and r["url"] not in data["browser"]
                   and r.get("price") is None
                   and (r["url"] in data["thin"] or not r.get("read"))), "")
    if not target:
        return None
    calls = call_names(tools, "browser_navigate", {"url": target})
    return _batch(calls) if calls else None


def _research_state(tools: list, plan: Plan, data: dict):
    names = _names(tools)
    has_web = any(name in names for name in ("web_search", "search_and_read"))
    has_browser = any(name in names for name in ("browser_navigate", "browser_evaluate"))
    if not has_web and not has_browser:
        return None
    hops = data["hops"]
    records = _records(data, plan)
    selected = _select(records, plan)
    want = min(plan.want, 3)
    reads = len(data["pages"])

    if hops >= MAX_HOPS:
        return {"action": "final", "text": _compose(plan, records, selected, data),
                "why": "research-budget"}

    def finished():
        report = _compose(plan, records, selected, data)
        if plan.notify and "message" not in data["sent"]:
            calls = call_names(tools, "send_message", {"text": report[:4000]})
            if calls:
                return _batch(calls)
        return {"action": "final", "text": report, "why": "research-done"}

    enough = len([r for r in selected if X.complete(
        r, need_depth=bool(plan.constraints.get("depth_max")))]) >= want
    trusted = [r for r in records if _trusted(r["url"], plan)]

    if not data["searches"] and not data["discovered"]:
        calls = []
        for query in _queries(plan)[:3]:
            calls += call_names(tools, "web_search", {"query": query, "count": 8})
        return _batch(calls) if calls else None

    # The SERP gave nothing on a shop domain (or nothing at all): go straight to
    # the shops instead of spending the budget on more junk queries.
    if not enough and not trusted:
        step = _shop_search_step(tools, plan, data)
        if step:
            return step

    def unread(limit):
        urls = [url for url in _rank_urls(records, plan)
                if url not in data["pages"] and url not in data["thin"]
                and url not in data["browser"] and _product_url(url)
                and not _host_in(url, JS_SHOPS)]
        calls = []
        for url in urls[:limit]:
            if tool_name(tools, "web_url_read"):
                calls += call_names(tools, "web_url_read",
                                    {"url": url, "maxLength": PAGE_CHARS})
            else:
                calls += call_names(tools, "search_and_read",
                                    {"query": X.shop_of(url), "url": url,
                                     "maxLength": PAGE_CHARS})
        return calls

    if not enough and reads < 3:
        calls = unread(3)
        if calls:
            return _batch(calls)

    if not enough:
        step = _browser_step(tools, plan, data, records)
        if step:
            return step

    if not enough and reads < MAX_READS:
        calls = unread(min(3, MAX_READS - reads))
        if calls:
            return _batch(calls)

    done = {query.lower() for query, _ in data["searches"]}
    remaining = [q for q in _queries(plan) if q.lower() not in done]
    if not enough and remaining and hops < MAX_HOPS - 2:
        calls = []
        for query in remaining[:3]:
            calls += call_names(tools, "web_search", {"query": query, "count": 8})
        if calls:
            return _batch(calls)

    return finished()


def _caption(subject: str) -> str:
    return " ".join(word[:1].upper() + word[1:] for word in (subject or "").split())


def _image_state(tools: list, plan: Plan, data: dict):
    caption = _caption(plan.subject)
    if not data["shell"]:
        calls = call_names(tools, "openterminal_run",
                           {"command": _image_command(plan.subject), "wait": 60})
        return _batch(calls) if calls else None
    found = re.search(r"OK\s+(/tmp/\S+)", data["shell"][-1] or "")
    if not found:
        return {"action": "final", "why": "image-missing",
                "text": ("Non ho trovato un'immagine libera di %s. Prova a "
                         "precisare il soggetto." % plan.subject
                         if P.language(plan.question) == "it" else
                         "I could not find a free image for %s." % plan.subject)}
    path = found.group(1)
    if "photo" not in data["sent"]:
        calls = call_names(tools, "send_photo", {"filePath": path, "caption": caption})
        if calls:
            return _batch(calls)
        return {"action": "final", "why": "image-nosend",
                "text": "Ho l'immagine in %s ma nessun tool per inviarla." % path}
    return {"action": "final", "why": "image-sent",
            "text": ("Fatto: ti ho inviato su Telegram un'immagine di %s." % caption
                     if P.language(plan.question) == "it" else
                     "Done: I sent a picture of %s to Telegram." % caption)}


def state(messages: list, tools: list, plan):
    data = _collect(messages)
    if plan.mode == "image":
        return _image_state(tools, plan, data)
    return _research_state(tools, plan, data)


# -------------------------------------------------------------------- composer
def _date(lang: str) -> str:
    now = time.localtime()
    if lang == "it":
        return time.strftime("%d/%m/%Y", now)
    return time.strftime("%Y-%m-%d", now)


def _compose(plan: Plan, records: list[dict], selected: list[dict], data: dict) -> str:
    lang = P.language(plan.question)
    need_depth = bool(plan.constraints.get("depth_max"))
    complete = [r for r in selected if X.complete(r, need_depth=need_depth)]
    partial = [r for r in selected if not X.complete(r, need_depth=need_depth)]
    shops = []
    for record in complete + partial:
        if record.get("shop") and record["shop"] not in shops:
            shops.append(record["shop"])
    lines = ["**%s — %s**" % (plan.category.capitalize(), _date(lang)), ""]

    if not complete and not partial:
        none_trusted = not any(_trusted(r["url"], plan) for r in records)
        if lang == "it":
            lines.append(
                ("Il motore di ricerca non ha restituito pagine di negozi per questa "
                 "ricerca (solo risultati fuori dominio): non ho potuto verificare "
                 "modelli né prezzi." if none_trusted else
                 "Nessun modello con scheda tecnica leggibile e prezzo verificato "
                 "è stato trovato oggi. Non invento modelli né prezzi: riprovo "
                 "alla prossima esecuzione."))
        else:
            lines.append(
                ("The search engine returned no shop pages for this query (only "
                 "off-domain results): no model or price could be verified."
                 if none_trusted else
                 "No model with a readable spec sheet and a verified price was "
                 "found today. I do not invent models or prices."))
        return "\n".join(lines)

    groups = {}
    for record in complete[:max(plan.want, 3)]:
        groups.setdefault(record.get("brand") or "", []).append(record)
    used = []
    for brand in list(plan.brands):
        if brand in groups:
            used.append(brand)
    for brand in groups:
        if brand and brand not in used:
            used.append(brand)
    if "" in groups:
        used.append("")
    for brand in used:
        if brand:
            lines.append("**%s**" % brand)
        for record in groups[brand]:
            lines.append(X.line(record, lang))
        lines.append("")

    if complete:
        best = min(complete, key=lambda r: r.get("price") or 9e9)
        compact = min((r for r in complete if r.get("depth_cm")),
                      key=lambda r: r["depth_cm"], default=None)
        if lang == "it":
            lines.append("Il più economico: %s (€%.0f)." % (
                X.label(best), best.get("price") or 0))
            if compact and compact is not best:
                lines.append("Il più compatto: %s (%g cm)." % (
                    X.label(compact), compact["depth_cm"]))
        else:
            lines.append("Cheapest: %s (€%.0f)." % (X.label(best), best.get("price") or 0))
            if compact and compact is not best:
                lines.append("Most compact: %s (%g cm)." % (
                    X.label(compact), compact["depth_cm"]))
        lines.append("")

    # A price without a readable depth is not "compact" and not a 60 cm model
    # either: it is an open question. Listed apart, never in the main ranking.
    if partial:
        head = ("**Profondità non dichiarata**" if lang == "it"
                else "**Depth not stated**")
        lines.append(head)
        for record in partial[:2]:
            lines.append(X.line(record, lang))
        lines.append("")
        if lang == "it":
            lines.append("Questi ultimi hanno prezzo e dati parziali ma la scheda non "
                         "dichiara la profondità: non li conto fra i modelli compatti.")
        else:
            lines.append("The last ones have a price and partial data, but the page does "
                         "not state the depth: not counted as compact.")

    missing = [r for r in records if r.get("read")
               and r.get("price") is None]
    if missing and not complete:
        if lang == "it":
            lines.append("%d pagine lette non dichiarano un prezzo: non le propongo."
                         % len(missing))
        else:
            lines.append("%d pages do not state a price: not listed." % len(missing))
    if any(r.get("price_source") == "snippet" for r in complete + partial):
        if lang == "it":
            lines.append("(*) prezzo indicato dal negozio nel risultato di ricerca, "
                         "non riletto sulla pagina.")
        else:
            lines.append("(*) price quoted by the shop in its search result, not "
                         "re-read on the page.")
    if shops:
        lines.append(("Fonti: %s. " % ", ".join(shops[:6])) +
                     ("Prezzi letti oggi sulle pagine linkate." if lang == "it"
                      else "Prices read today on the linked pages."))
    return "\n".join(lines)


# ------------------------------------------------------------------ image plan
def _slug(subject: str) -> str:
    return quote_plus(re.sub(r"\s+", " ", subject).strip())


def _image_command(subject: str) -> str:
    digest = hashlib.sha1(subject.encode()).hexdigest()[:8]
    out = "/tmp/llm-img-%s.jpg" % digest
    slug = _slug(subject)
    query = _slug(subject)
    return (
        "set -e\n"
        "u=$(curl -s --max-time 15 \"https://it.wikipedia.org/api/rest_v1/page/summary/%s\""
        " | jq -r '.originalimage.source // empty')\n"
        "if [ -z \"$u\" ]; then u=$(curl -s --max-time 15 "
        "\"https://commons.wikimedia.org/w/api.php?action=query&generator=search"
        "&gsrsearch=filetype%%3Abitmap%%20%s&gsrlimit=1&prop=imageinfo&iiprop=url"
        "&iiurlwidth=1200&format=json\" | jq -r '.query.pages[]?.imageinfo[0].thumburl "
        "// empty'); fi\n"
        "if [ -z \"$u\" ]; then echo NO-SOURCE; exit 3; fi\n"
        "curl -sL --max-time 30 -o %s \"$u\"\n"
        "echo \"OK %s $(stat -c%%s %s)\"\n" % (slug, query, out, out, out)
    )
