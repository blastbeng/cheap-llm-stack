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
from urllib.parse import quote, quote_plus

import extract as X
import metatools as MT
import policy as P
import tables as T

# A hop costs one tool result that the client resends forever: ~4-6 kB, i.e.
# ~1.5 k tokens, plus the tool schemas (~2.4 k once). 11 hops is ~18 k of raw
# history, which the proxy in front can fit; 14 was the run that hit the wall.
# It is a cap, not a target: the plan stops as soon as it has enough products.
MAX_HOPS = int(os.environ.get("ROUTER_RESEARCH_MAX_HOPS", "11"))
MAX_READS = int(os.environ.get("ROUTER_RESEARCH_MAX_READS", "7"))
MAX_BROWSER = int(os.environ.get("ROUTER_RESEARCH_BROWSER_PAGES", "6"))
PAGE_CHARS = int(os.environ.get("ROUTER_RESEARCH_PAGE_CHARS", "6000"))

# Every table below is data, not logic: shops, their own search-page templates,
# brands and category vocabulary live in router/tables.json (ROUTER_TABLES
# overrides the path). A new shop is a JSON edit, not a code change.
CATEGORIES = T.CATEGORIES
SHOP_NAMES = T.SHOP_NAMES
COMPARATORS = T.COMPARATORS
SHOP_PRIORITY = T.SHOP_PRIORITY
JS_SHOPS = T.JS_SHOPS
SHOP_SEARCH = T.SHOP_SEARCH
# Shops whose search page is worth opening when the prompt names none. Measured:
# a MediaWorld result card carries "9 kg ... profondità 63 cm ... Classe A ...
# 599,49 €" in one element, i.e. a complete record from two hops.
BROWSER_SHOPS = T.BROWSER_SHOPS

# `text` is capped on purpose (measured 30 Nov 2026). Every tool result stays in
# the CLIENT's history and is resent on every hop, so this payload is what made
# a 14-hop run reach 27 k tokens and die with HTTP 413 at the proxy in front of
# the board. 9000 chars of menus cost 2 600 tokens per product and bought
# nothing, so the browser evaluates ask for structured fields, not for innerText.
#
# SEARCH_JS runs on a shop's own search page. Measured on MediaWorld
# (1 Dec 2026): the result grid is rendered as `article[data-test=
# "mms-cofr-product-card"]`, each card carrying name, capacity, depth, energy
# class, the RRP and the price *in the card text*, and the product URL in the
# card's first detail anchor. One navigation + one evaluate therefore yields
# twelve candidates with prices — no product page has to be opened.
_SEARCH_JS = """
() => {
  const clean = s => (s || '').replace(/\\s+/g, ' ').trim();
  const detail = h => ['/product/', '/dp/', '/p/', '/-p-', '/d-', '/online/']
    .some(k => h.indexOf(k) >= 0);
  const seen = new Set(); const cards = [];
  const priceOf = box => {
    const el = box.querySelector('[data-test*=\"price\"], [itemprop=\"price\"]');
    return el ? clean(el.getAttribute('content') || el.innerText).slice(0, 400) : '';
  };
  const add = (href, node) => {
    const url = (href || '').split('#')[0].split('?')[0];
    if (!url || seen.has(url)) return;
    const text = clean(node && node.innerText);
    if (text.length < 20) return;
    seen.add(url);
    cards.push({url: url, text: text.slice(0, 600), price: priceOf(node) || ''});
  };
  const boxes = [...document.querySelectorAll(
    '[data-test*="product-card"], article, li[class*="product"], li[data-test]')];
  boxes.forEach(box => {
    const a = [...box.querySelectorAll('a')].find(x => detail(x.href || ''));
    if (a) add(a.href, box);
  });
  if (cards.length < 4) {
    [...document.querySelectorAll('a')].forEach(a => {
      if (!detail(a.href || '')) return;
      add(a.href, a.closest('article, li, div[data-test], div') || a);
    });
  }
  return JSON.stringify({url: location.href, cards: cards.slice(0, 12),
    text: (document.body ? document.body.innerText : '').slice(0, 1000)});
}
"""
# PRODUCT_JS runs on one product page. The price is taken from the elements the
# shop itself marks as a price (schema.org `itemprop`, `data-test*="price"`,
# `[class*="price"]` leaves) and never from the page prose: on MediaWorld the
# buy box renders "599," + "49" + " €" as three nodes, and the "Consigliato"
# line above it is the list price. JSON-LD is returned as-is because a shop that
# publishes Product/Offer should be believed, and the parser already reads it.
_PRODUCT_JS = """
() => {
  const clean = s => (s || '').replace(/\\s+/g, ' ').trim();
  const rrp = [];
  document.querySelectorAll('[data-test*="strike-price"], [class*="rrp"], [class*="strike"]')
    .forEach(e => { const t = clean(e.innerText); if (t) rrp.push(t); });
  const prices = []; const seen = new Set();
  const push = t => {
    t = clean(t);
    if (!t || t.length > 120 || seen.has(t)) return;
    if (rrp.some(r => r && t.indexOf(r) === 0)) return;
    seen.add(t); prices.push(t);
  };
  document.querySelectorAll('meta[property="product:price:amount"], meta[itemprop="price"]')
    .forEach(e => push(e.getAttribute('content') || ''));
  document.querySelectorAll('[itemprop="price"], [data-test*="price"], [class*="price"]')
    .forEach(e => push(e.getAttribute('content') || e.innerText));
  const ld = [...document.querySelectorAll('script[type="application/ld+json"]')]
    .slice(0, 8).map(s => s.textContent.slice(0, 12000));
  const h1 = document.querySelector('h1');
  return JSON.stringify({url: location.href,
    title: clean(h1 ? h1.innerText : document.title).slice(0, 200),
    prices: prices.slice(0, 8), rrp: rrp.slice(0, 3), ld: ld,
    text: (document.body ? document.body.innerText : '').slice(0, 4000)});
}
"""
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
            "cards": {}, "prices": {}, "browser_hops": 0, "pending_browser": "",
            "pending_kind": "", "hops": hops, "calls": len(_calls(messages))}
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
            # `canonical` drops the query string (`/s?k=…` -> `/s`), which is
            # exactly what says "this is a result page", so the kind is judged
            # on the URL as it was sent.
            raw = str(args.get("url") or "")
            url = X.canonical(raw)
            if url:
                data["browser"].setdefault(url, "")
                data["browser_hops"] += 1
                data["pending_browser"] = url
                data["pending_kind"] = "search" if _search_url(raw) else "product"
                if data["pending_kind"] == "search":
                    # Rebuilt from the history on every hop: a shop is "already
                    # asked" because its search page is in the conversation, not
                    # because a previous call mutated a dict that is gone. The
                    # host decides, since `canonical` drops the query string the
                    # template starts with.
                    host = X.host_of(url)
                    shop = next((s for s in SHOP_SEARCH
                                 if host == s or host.endswith("." + s)), "")
                    if shop and shop not in data["shopsearch"]:
                        data["shopsearch"].append(shop)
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
                if payload.get("prices"):
                    data["prices"].setdefault(url, []).extend(
                        str(p) for p in payload["prices"] if p)
                # A search page answers with cards: each one is a candidate with
                # the shop's own specs and price, so no product page is needed.
                for card in payload.get("cards") or []:
                    if not isinstance(card, dict):
                        continue
                    link = X.canonical(str(card.get("url") or ""))
                    text_of_card = str(card.get("text") or "")
                    if link.startswith("http") and text_of_card:
                        data["cards"][link] = text_of_card
                        # The card's price block, kept apart from the card text
                        # because the text is cut at 600 chars and the price sits
                        # below the delivery line on a real MediaWorld card.
                        if card.get("price"):
                            data["prices"].setdefault(link, []).append(
                                str(card["price"]))
                        if link not in data["discovered"]:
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
    # A discovered URL has no title of its own. The card text or the page text is
    # the name; the last path segment ("_candy-gd9n5bx-9-kg-63-cm-classe-c-444444")
    # is a slug and using it as a product name is what made the report read
    # "Samsung _samsung dv80ta020".
    for url in data.get("discovered") or []:
        candidates.setdefault(url, {"title": "", "snippet": ""})
    for url in data.get("cards") or {}:
        candidates.setdefault(url, {"title": "", "snippet": ""})
    records = []
    for url, entry in candidates.items():
        read = data["pages"].get(url) or data["browser"].get(url)
        card = data.get("cards", {}).get(url) or ""
        # The DOM price list of a product page, or the shop card's own text: both
        # are the shop's number, not a regex over menus.
        hint = " ".join(data.get("prices", {}).get(url) or []) or card
        if read or card:
            record = X.product(url, entry["title"], read or card,
                               data["ld"].get(url), price_hint=hint,
                               allow_bare=bool(read))
        else:
            slug = url.rstrip("/").rsplit("/", 1)[-1].replace("-", " ")
            title = entry["title"] or slug[:120]
            record = {"url": url, "shop": X.shop_of(url), "title": title,
                      "name": title, "brand": X.brand_of(entry["title"], url),
                      "price": None, "depth_cm": None, "capacity_kg": None,
                      "energy_class": None, "heat_pump": False, "text": ""}
        record["snippet"] = entry["snippet"]
        record["read"] = bool(read)
        record["card"] = bool(card)
        if record.get("price") is not None:
            record["price_source"] = "page" if read else "card"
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


def _search_url(url: str) -> bool:
    """A shop's own result page (the thing SEARCH_JS is evaluated on)."""
    if not url:
        return False
    host = X.host_of(url)
    for template in SHOP_SEARCH.values():
        head = template.split("{")[0]
        if url.startswith(head):
            return True
    return any(x in url for x in ("/search", "/ricerca", "/s?k=", "?query=")) \
        and any(host.endswith(d) for d in set(SHOP_SEARCH) | set(BROWSER_SHOPS))


def _category_url(url: str) -> bool:
    return any(x in url for x in ("/s?k=", "/search", "bestseller", "?q=", "/c/",
                                  "/categoria", "/brand/", "mkt-category", "/list",
                                  "/promo-list/", "/service/", "/assistenza",
                                  "/customer-service", "/help/", "/spedizioni",
                                  "/category/", "/catalog/", "/campaign/", "/store/"))


def _snippet_fits(text: str, plan: Plan) -> int:
    """+1 the snippet declares a compatible model, -1 an incompatible one, 0 unknown.

    A shop card or a rich snippet states capacity, depth and class, so the
    planner can drop a 66 cm dryer before spending a hop on it.
    """
    declared = X.fields(text)
    constraints = plan.constraints
    verdict = 0
    depth = declared.get("depth_cm")
    if constraints.get("depth_max") and depth:
        verdict = -1 if depth > constraints["depth_max"] + 0.6 else 1
    energy = X.normalise_class(declared.get("energy_class"))
    classes = constraints.get("classes")
    if classes and energy:
        if energy not in classes:
            return -1
        verdict = 1
    capacity = declared.get("capacity_kg")
    if constraints.get("capacity_min") and capacity \
            and capacity < constraints["capacity_min"] - 0.1:
        return -1
    if constraints.get("capacity_max") and capacity \
            and capacity > constraints["capacity_max"] + 0.1:
        return -1
    return verdict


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
        # What the snippet already says about the constraints: a result that
        # declares 66 cm on a 55 cm request is not worth a hop, and one that
        # declares the right depth is worth one even if it ranks lower.
        declared = X.fields(record.get("snippet") or record.get("text") or "")
        if declared.get("depth_cm") or declared.get("energy_class"):
            fits = _snippet_fits(record.get("snippet") or "", plan)
            value -= 25 * fits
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


def _shop_query(plan: Plan) -> str:
    parts = [plan.category]
    low = plan.constraints.get("capacity_min")
    if low:
        parts.append("%g kg" % low)
    classes = plan.constraints.get("classes") or set()
    if classes:
        parts.append("classe %s" % ("A" if "A" in classes else sorted(classes)[0]))
    return " ".join(parts)


def _shop_search_step(tools: list, plan: Plan, data: dict):
    """Open a shop's own search page: one grid, one card per candidate.

    Measured on the dryers automation (1 Dec 2026): the SERP returned
    trovaprezzi/lg.com guide pages, no shop page was ever read, and the answer
    was "no model found". A MediaWorld result card carries name, capacity,
    depth, class and price in the card text — two hops answer the question.
    The shops named in the prompt come first, then the default browser shop.
    """
    if not tool_name(tools, "browser_navigate"):
        return None
    shops = [s for s in plan.shops if s in SHOP_SEARCH]
    shops += [s for s in BROWSER_SHOPS if s not in shops]
    shops = sorted(set(shops), key=lambda s: (SHOP_PRIORITY.index(s)
                                              if s in SHOP_PRIORITY else 99))
    for shop in shops:
        if shop in data["shopsearch"] or shop not in SHOP_SEARCH:
            continue
        # Each search page costs two hops (navigate + evaluate).
        if data["browser_hops"] >= MAX_BROWSER - 1:
            return None
        url = SHOP_SEARCH[shop].format(q=quote_plus(_shop_query(plan)))
        calls = call_names(tools, "browser_navigate", {"url": url})
        if calls:
            data["shopsearch"].append(shop)
            return _batch(calls)
    return None


def _browser_step(tools: list, plan: Plan, data: dict, records: list[dict]):
    """Drive the browser: finish an open page, then open the next one.

    A pending navigation always gets its evaluate first (the pair is the unit of
    work), and the script depends on what the page is: a result grid answers
    with cards, a product page answers with its price block.
    """
    if data["browser_hops"] >= MAX_BROWSER:
        return None
    if data["pending_browser"]:
        # The kind is set when the navigation is read back; a page whose kind was
        # lost still answers with cards or with a price block, and the parser
        # accepts either. This only picks which script to send.
        script = _SEARCH_JS if data["pending_kind"] == "search" else _PRODUCT_JS
        calls = call_names(tools, "browser_evaluate", {"function": script})
        return _batch(calls) if calls else None
    target = next((r["url"] for r in records
                   if _host_in(r["url"], JS_SHOPS) and _product_url(r["url"])
                   and r["url"] not in data["browser"]
                   and not r.get("card")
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
        return {"action": "final", "why": "research-budget",
                "items": _ledger(plan, records, selected, data)}

    def finished():
        items = _ledger(plan, records, selected, data)
        if plan.notify and "message" not in data["sent"]:
            # Telegram gets the data lines: the plan knows the numbers, the model
            # is what turns them into prose, and this hop runs before the model.
            calls = call_names(tools, "send_message",
                               {"text": _ledger_text(items)[:4000]})
            if calls:
                return _batch(calls)
        return {"action": "final", "items": items, "why": "research-done"}

    enough = len([r for r in selected if X.complete(
        r, need_depth=bool(plan.constraints.get("depth_max")))]) >= want
    trusted = [r for r in records if _trusted(r["url"], plan)]

    if not data["searches"] and not data["discovered"]:
        calls = []
        for query in _queries(plan)[:3]:
            calls += call_names(tools, "web_search", {"query": query, "count": 8})
        return _batch(calls) if calls else None

    # An open browser page is always finished first: the pair is the unit of work.
    if data["pending_browser"]:
        step = _browser_step(tools, plan, data, records)
        if step:
            return step

    # The shop's own search page beats more SERP queries: one grid returns
    # candidates that already carry name, capacity, depth, class and price
    # (measured on MediaWorld). Tried whenever nothing is complete yet, whether
    # or not the SERP happened to return a shop.
    if not enough:
        step = _shop_search_step(tools, plan, data)
        if step:
            return step

    def unread(limit):
        urls = [url for url in _rank_urls(records, plan)
                if url not in data["pages"] and url not in data["thin"]
                and url not in data["browser"] and url not in data["cards"]
                and _product_url(url) and not _host_in(url, JS_SHOPS)
                and _snippet_fits(
                    (next((r.get("snippet") for r in records if r["url"] == url), "")
                     or ""), plan) >= 0]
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

    # Two verified models are an answer; chasing the requested three with four
    # more SERP queries costs 4 tool results (~6 kB) that the client resends on
    # every later turn, and the measured grid already had what the question
    # asked for.
    complete_now = len([r for r in selected if X.complete(
        r, need_depth=bool(plan.constraints.get("depth_max")))])
    if complete_now >= min(want, 2) and hops >= 4:
        return finished()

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
    variants = _image_variants(plan.subject)
    attempts = len(data["shell"])
    if attempts < len(variants):
        found = re.search(r"OK\s+(/tmp/\S+)", data["shell"][-1] or "") if data["shell"] else None
        if not found:
            calls = call_names(tools, "openterminal_run",
                               {"command": _image_command(variants[attempts]),
                                "wait": 60})
            if calls:
                return _batch(calls)
    found = re.search(r"OK\s+(/tmp/\S+)", (data["shell"] or [""])[-1])
    if not found:
        # The facts of the failure, not a sentence: the model writes the reply.
        return {"action": "final", "why": "image-missing", "shape": "image",
                "items": [{"id": "S1", "source": "",
                           "text": ("image lookup failed for subject=%r: searched the "
                                    "Italian Wikipedia article image, the pageimages API "
                                    "and Wikimedia Commons (file namespace 6); no file "
                                    "passed the mime/size check, nothing was sent"
                                    % plan.subject)}]}
    path = found.group(1)
    if "photo" not in data["sent"]:
        calls = call_names(tools, "send_photo", {"filePath": path, "caption": caption})
        if calls:
            return _batch(calls)
        return {"action": "final", "why": "image-nosend", "shape": "image",
                "items": [{"id": "S1", "source": "",
                           "text": ("image downloaded to %s but the client offered no "
                                    "send_photo tool, so nothing was sent" % path)}]}
    return {"action": "final", "why": "image-sent", "shape": "image",
            "items": [{"id": "S1", "source": path,
                       "text": ("photo sent to Telegram, caption=%r, subject=%r"
                                % (caption, plan.subject))}]}


def state(messages: list, tools: list, plan):
    data = _collect(messages)
    if plan.mode == "image":
        return _image_state(tools, plan, data)
    return _research_state(tools, plan, data)


# -------------------------------------------------------------------- the ledger
# The plan no longer writes prose. It produces a compact ENGLISH ledger of what it
# actually saw — one line per candidate, with the fields, the source and why a
# candidate does not qualify — and the synthesis model turns it into the answer,
# in the language of the question. Coding the answer in Python was emulating the
# AI (and hardcoding Italian); the model is better at wording, the plan is better
# at counting.
def _present(value, unit: str = "") -> str:
    if value in (None, ""):
        return "-"
    if isinstance(value, float) and value.is_integer():
        return "%d%s" % (int(value), unit)
    return "%s%s" % (value, unit)


def _reason(record: dict, plan: Plan) -> list[str]:
    """Constraint violations of one record, as bare data (no sentences)."""
    constraints = plan.constraints
    facts = X.fields("%s %s" % (record.get("text") or "",
                                record.get("snippet") or ""))
    depth = record.get("depth_cm") or facts.get("depth_cm")
    energy = X.normalise_class(record.get("energy_class") or facts.get("energy_class"))
    capacity = record.get("capacity_kg") or facts.get("capacity_kg")
    out = []
    if constraints.get("depth_max") and depth \
            and depth > constraints["depth_max"] + 0.6:
        out.append("depth %g cm > limit %g cm" % (depth, constraints["depth_max"]))
    if constraints.get("classes") and energy and energy not in constraints["classes"]:
        out.append("energy class %s outside %s"
                   % (energy, "/".join(sorted(constraints["classes"]))))
    if constraints.get("capacity_min") and capacity \
            and capacity < constraints["capacity_min"] - 0.1:
        out.append("capacity %g kg < min %g kg" % (capacity, constraints["capacity_min"]))
    if constraints.get("capacity_max") and capacity \
            and capacity > constraints["capacity_max"] + 0.1:
        out.append("capacity %g kg > max %g kg" % (capacity, constraints["capacity_max"]))
    return out


def _line(record: dict, plan: Plan) -> str:
    """One candidate in readable English: the model may translate, not recompute.

    A record whose page was not read still carries the specs the shop's own
    snippet states, and `_reason` already reads them from there. The line has to
    agree with the reason: listing "no class, no depth" next to "depth 66 cm >
    limit 55 cm" is what let a synthesizer fill the gap from the URL slug and
    report class A at 55.7 cm for a class-C, 66 cm dryer (measured 7 Dec 2026).
    """
    facts = X.fields("%s %s" % (record.get("text") or "", record.get("snippet") or ""))
    capacity = record.get("capacity_kg") or facts.get("capacity_kg")
    energy = X.normalise_class(record.get("energy_class") or facts.get("energy_class"))
    depth = record.get("depth_cm") or facts.get("depth_cm")
    bits = [X.label(record)]
    if capacity:
        bits.append("%g kg" % capacity)
    if energy:
        bits.append("class %s" % energy)
    if depth:
        bits.append("depth %g cm" % depth)
    price = record.get("price")
    bits.append("EUR %.2f" % price if price is not None else "no price")
    where = "%s, %s" % (record.get("shop") or X.shop_of(record.get("url")),
                        {"card": "price from the result card",
                         "snippet": "price from the shop snippet",
                         "page": "price from the product page"}.get(
                             record.get("price_source") or "", "price source unstated"))
    return "%s (%s) %s" % (", ".join(bits), where, record.get("url"))


def _ledger(plan: Plan, records: list[dict], selected: list[dict],
            data: dict) -> list[dict]:
    """Evidence items for the synthesis turn: data only, English only."""
    constraints = plan.constraints
    want = []
    if constraints.get("depth_max"):
        want.append("depth <= %g cm" % constraints["depth_max"])
    if constraints.get("classes"):
        want.append("energy class in %s" % "/".join(sorted(constraints["classes"])))
    if constraints.get("capacity_min"):
        want.append("capacity >= %g kg" % constraints["capacity_min"])
    if constraints.get("capacity_max"):
        want.append("capacity <= %g kg" % constraints["capacity_max"])
    if constraints.get("heat_pump"):
        want.append("heat pump")
    items = [{"id": "S1", "source": "",
              "text": ("request: category=%s; constraints=%s; requested models=%d; "
                       "shops named in the question=%s; price date=%s"
                       % (plan.category or "-", "; ".join(want) or "none", plan.want,
                          ", ".join(plan.shops) or "none",
                          time.strftime("%Y-%m-%d", time.localtime())))}]

    complete = [r for r in selected if X.complete(
        r, need_depth=bool(constraints.get("depth_max")))]
    partial = [r for r in selected if r not in complete]
    for record in complete:
        items.append({"id": "S%d" % (len(items) + 1), "source": record.get("url") or "",
                      "text": "fits: " + _line(record, plan)})
    for record in partial:
        why = _reason(record, plan)
        note = ("missing depth" if record.get("depth_cm") is None else
                ("missing price" if record.get("price") is None else "partial data"))
        items.append({"id": "S%d" % (len(items) + 1), "source": record.get("url") or "",
                      "text": "partial (%s): %s" % (note, _line(record, plan))})
    if not complete:
        # No model fits, so the rejected records ARE the answer: their real specs
        # and the exact constraint each one breaks. This used to run only when
        # nothing at all was selected, so one partial record (a page with no depth)
        # hid every rejected candidate — the synthesizer then kept only that
        # partial and had no data for the others, which is how the dryer answer
        # reported class A at 55.7 cm for a class-C 66 cm model (7 Dec 2026).
        seen, labels = 0, set()
        listed = {r.get("url") for r in selected}
        for record in records:
            url = record.get("url") or ""
            if url in listed:
                continue
            # Only a shop detail page is a candidate. A comparator ("prezzo_…")
            # and a brand category mix models and specs and would put a made-up
            # "class A, 55.7 cm" line in front of the real product (measured).
            if not _product_url(url) or _host_in(url, COMPARATORS):
                continue
            why = _reason(record, plan)
            label = X.label(record)
            if not why or label in labels or label == "?":
                continue
            labels.add(label)
            items.append({"id": "S%d" % (len(items) + 1),
                          "source": record.get("url") or "",
                          "text": "rejected (%s): %s" % ("; ".join(why),
                                                         _line(record, plan))})
            seen += 1
            if seen >= 6:
                break
        if not seen and not selected:
            untrusted = not any(_trusted(r["url"], plan) for r in records)
            items.append({"id": "S%d" % (len(items) + 1), "source": "",
                          "text": ("no shop page was returned at all: only off-domain "
                                   "results" if untrusted else
                                   "no readable spec sheet with a price was found")})
    return items


def _ledger_text(items: list[dict]) -> str:
    """Data rendering for a tool call (the Telegram message): no ids, no request line."""
    return "\n".join("- %s" % item["text"] for item in items
                     if not item["text"].startswith("request:"))


# ------------------------------------------------------------------ image plan
# ------------------------------------------------------------------ image plan
# A MediaWiki *path* is not a query string: `+` is a literal plus there, so
# `gerry+scotti` answered 404 and the plan reported "no free image" for a
# subject Wikipedia has an article and a portrait of. Underscores, no `+`.
def _slug(subject: str) -> str:
    title = re.sub(r"\s+", "_", (subject or "").strip())
    return quote(title, safe=":_-(),'")


def _image_variants(subject: str) -> list[str]:
    """The subject, then the same name without a role or a parenthetical.

    "Gerry Scotti conduttore" -> "Gerry Scotti": the second attempt only runs
    when the first found nothing, so it costs nothing in the normal case.
    """
    out = [(subject or "").strip()]
    simple = re.sub(r"\s*\([^)]*\)", "", subject or "")
    simple = re.split(r"\s+(?:conduttore|conduttrice|attore|attrice|presentatore|"
                      r"cantante|politico|scrittore|calciatore|singer|actor)\b",
                      simple, flags=re.I)[0]
    simple = simple.strip(" ,.-")
    if simple and simple.lower() != out[0].lower():
        out.append(simple)
    return out


def _image_command(subject: str) -> str:
    """Three free sources, one shell hop: article pageimage, query pageimages, Commons.

    The old command tried the REST summary with a `+` slug (404, always) and then
    Commons without `gsrnamespace=6`, i.e. it searched files *and* articles and
    then read `imageinfo` of an article. Measured 1 Dec 2026:
      * summary/Gerry_Scotti -> 372 kB JPEG
      * action=query&prop=pageimages&redirects=1 -> thumbnail of the same article
      * Commons generator=search with gsrnamespace=6 -> 3 free JPEGs
    The download is validated (mime image/*, > 8 kB) before it is reported: a
    bot wall or an HTML error page must not be sent as a photo.
    """
    digest = hashlib.sha1(subject.encode()).hexdigest()[:8]
    out = "/tmp/llm-img-%s" % digest
    slug = _slug(subject)
    query = quote_plus(subject)
    summary = ("https://it.wikipedia.org/api/rest_v1/page/summary/" + slug)
    pageimages = (
        "https://it.wikipedia.org/w/api.php?action=query&format=json&redirects=1"
        "&prop=pageimages&piprop=original%7Cthumbnail&pithumbsize=1200&titles=" + slug)
    commons = (
        "https://commons.wikimedia.org/w/api.php?action=query&format=json"
        "&generator=search&gsrnamespace=6&gsrlimit=5&gsrsearch=" + query +
        "&prop=imageinfo&iiprop=url%7Cmime&iiurlwidth=1200")
    return (
        "set -u\n"
        "a=\"%s\"\nb=\"%s\"\nc=\"%s\"\nout=\"%s\"\n"
        "u=$(curl -s --max-time 15 \"$a\" | jq -r "
        "'(.originalimage.source // .thumbnail.source // empty)' 2>/dev/null)\n"
        "[ -n \"$u\" ] || u=$(curl -s --max-time 15 \"$b\" | jq -r "
        "'[.query.pages[]? | (.original.source // .thumbnail.source // empty)]"
        " | map(select(. != \"\")) | first // empty' 2>/dev/null)\n"
        "[ -n \"$u\" ] || u=$(curl -s --max-time 20 \"$c\" | jq -r "
        "'[.query.pages[]? | .imageinfo[0].thumburl // empty]"
        " | map(select(. != \"\")) | first // empty' 2>/dev/null)\n"
        "if [ -z \"$u\" ]; then echo NO-SOURCE; exit 3; fi\n"
        "curl -sL --max-time 30 -o \"$out\" \"$u\" || { echo NO-SOURCE; exit 3; }\n"
        "size=$(stat -c%%s \"$out\" 2>/dev/null || echo 0)\n"
        # `file` is not installed on the board: the magic bytes are the check,
        # and they also name the extension (a PNG saved as .jpg is rejected by
        # Telegram, an HTML error page is not an image at all).
        "magic=$(head -c 4 \"$out\" | od -An -tx1 | tr -d ' \\n')\n"
        "case \"$magic\" in\n"
        "  ffd8ff*) ext=jpg ;;\n"
        "  89504e47) ext=png ;;\n"
        "  474946*) ext=gif ;;\n"
        "  52494646) ext=webp ;;\n"
        "  *) rm -f \"$out\"; echo NO-SOURCE; exit 3 ;;\n"
        "esac\n"
        "if [ \"$size\" -lt 8000 ]; then rm -f \"$out\"; echo NO-SOURCE; exit 3; fi\n"
        "mv \"$out\" \"$out.$ext\"; out=\"$out.$ext\"\n"
        "echo \"OK $out $size $ext\"\n"
        % (summary, pageimages, commons, out)
    )
