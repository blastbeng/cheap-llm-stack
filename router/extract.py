"""Deterministic extraction of product records from search results and pages.

The synthesis turn used to receive raw page text cut at 1500 characters, so the
only way a 1.7B could produce a price was to copy the example that the prompt
itself contained ("Bosch WQG233D40 — €649 — [Unieuro](https://...)", measured on
the dryers automation, 30 Nov 2026).

A price, a depth and an energy class are structured data, not prose: they can be
read with a regex (or from schema.org JSON-LD when a page exposes it) and put in
a record. Once the record exists the answer is a formatting problem, and a
formatting problem has an exact answer.
"""

from __future__ import annotations

import json
import re

import tables as T

BRANDS = T.BRANDS
SHOPS = T.SHOPS

SEARCH_HEAD_RE = re.compile(r"^(\d{1,2})\.\s+(.*\S)\s*$")
SEARCH_URL_RE = re.compile(r"^\s+(https?://\S+)\s*$")
OTHER_LINE_RE = re.compile(r"^\-\s+(.*?)\s+\-\s+(https?://\S+)\s*$")
SOURCE_RE = re.compile(r"^Source:\s*(https?://\S+)", re.M)

NUMBER_RE = r"\d{1,5}(?:[.,]\d{3})*(?:[.,]\d{1,2})?"
PRICE_RE = re.compile(
    r"(?:€|EUR)\s?(%s)" % NUMBER_RE +
    r"|(%s)\s?(?:€|EUR)(?![A-Za-z])" % NUMBER_RE,
    re.I,
)
# "Prezzo 649,00 €" carries the number *before* the symbol, so the contextual
# pattern looks at the label only and takes the first number after it.
PRICE_CTX_RE = re.compile(
    r"(?:prezzo|price|offerta|costa|adesso|now|oggi)[^\d]{0,16}(%s)" % NUMBER_RE, re.I)
DEPTH_RE = re.compile(
    r"(?:profondit[àa]|depth|\bP(?:rof)?\.?)\D{0,24}?(\d{2,4}(?:[.,]\d)?)\s?(cm|mm)", re.I)
DIMS_RE = re.compile(
    r"(?:dimensioni|dimensions|misure|ingombro)\D{0,20}?"
    r"(\d{2,3})\s?[x×]\s?(\d{2,3})\s?[x×]\s?(\d{2,3})", re.I)
CAPACITY_RE = re.compile(r"(\d{1,2}(?:[.,]\d)?)\s?kg\b", re.I)
# `(?![A-Za-z])` is not cosmetic: without it "classe energetica | ASCIUGATRICE"
# matched the "E" at the end of ASCIUGATRICE and a class C dryer was filed as E.
# `\b...\b` around the word: without it "classe, consumi" matched `class` and
# then read the "e" of "classe" as the energy class.
CLASS_RE = re.compile(
    r"\bclass(?:e|i)?\b\s*(?:di\s+)?(?:efficienza\s+)?(?:energetica\s*)?[:\-]?\s*"
    r"([A-G]\+*)(?![A-Za-z])",
    re.I)
CLASS_EN_RE = re.compile(r"energy\s+(?:class|efficiency\s+class)\s*:?\s*([A-G]\+*)", re.I)
HEATPUMP_RE = re.compile(r"pompa di calore|heat\s?pump", re.I)

# A price *block* (a product card, a DOM node the shop marks as the price) is
# different from a page: it contains the list price, the current price and the
# instalment plan in that order. MediaWorld renders
#   "Consigliato 699,– € | 699,00€ | 599, 49 € | 599,49€ | ... | 24 rate da 28,70 €"
# and Amazon sells the same dryer at "599,49 €" in one element. Cutting at the
# call-to-action/financing marker and dropping the RRP label leaves the amount
# the shop is asking now, which on both shops is the last one.
RRP_RE = re.compile(
    r"(?:prezzo\s+consigliato|consigliato|rrp|listino|invece\s+di)[^€\d]{0,14}\d[\d.,]*\s*€?",
    re.I)
CTA_CUT_RE = re.compile(
    r"(?:aggiungi al carrello|al carrello|compra ora|buy now|add to cart|acquista|"
    r"consegna|spedizione|iva inclusa|rate mensili|finanziamento|pagamento a rate)",
    re.I)
# Shop search cards carry a facet label ("Scheda classe energetica") right before
# the product name, which is what made the class regex read a letter out of it.
CARD_NOISE_RE = re.compile(
    r"scheda\s+classe\s+energetica|mediaworld\s+consiglia|mms-[a-z-]+", re.I)

SHOP_HOST_RE = re.compile(r"^https?://(?:www\.)?([^/]+)", re.I)


AMZ_ASIN_RE = re.compile(r"/(?:dp|gp/product)/([A-Z0-9]{10})")


def canonical(url: str) -> str:
    """The stable form of a product URL: no query, no fragment, no tracking.

    A SERP returns the same product as `/dp/B0FG…/ref=sr_1_1?dib=…` and
    `/dp/B0FG…#customerReviews`; both are the same page and must dedupe to one
    candidate (measured: two of the first four Amazon hits were the same model).
    """
    url = (url or "").strip().split("#")[0].split("?")[0]
    host = host_of(url)
    if "amazon." in host:
        found = AMZ_ASIN_RE.search(url)
        if found:
            return "https://%s/dp/%s" % (host, found.group(1))
    return url.rstrip("/")


def host_of(url: str) -> str:
    found = SHOP_HOST_RE.search(url or "")
    return (found.group(1) or "").lower() if found else ""


def shop_of(url: str) -> str:
    host = host_of(url)
    for domain, label in SHOPS.items():
        if host == domain or host.endswith("." + domain):
            return label
    return host or "web"


def parse_search(text: str) -> list[dict]:
    """`web_search` renders numbered blocks: title / url / snippet."""
    rows, current = [], None
    for raw in (text or "").splitlines():
        line = raw.rstrip()
        head = SEARCH_HEAD_RE.match(line.strip())
        if head and not line.startswith(" "):
            if current:
                rows.append(current)
            current = {"title": head.group(2).strip(), "url": "", "snippet": ""}
            continue
        if current is None:
            continue
        url = SEARCH_URL_RE.match(line)
        if url and not current["url"]:
            current["url"] = url.group(1).rstrip(".,);")
            continue
        if line.startswith("   ") and line.strip():
            if not current["url"]:
                continue
            snippet = line.strip()
            if snippet.startswith("(") and snippet.endswith(")"):
                continue
            current["snippet"] = (current["snippet"] + " " + snippet).strip()[:600]
    if current:
        rows.append(current)
    return [row for row in rows if row.get("url")]


def parse_other(text: str) -> list[dict]:
    """`search_and_read` appends `- Title - URL` lines after the article."""
    rows = []
    for line in (text or "").splitlines():
        found = OTHER_LINE_RE.match(line.strip())
        if found:
            rows.append({"title": found.group(1).strip(),
                         "url": found.group(2).rstrip(".,);"), "snippet": ""})
    return rows


def parse_ld(blobs) -> dict:
    """The Product/Offer fields out of schema.org JSON-LD blocks."""
    out = {}
    if isinstance(blobs, str):
        try:
            blobs = [json.loads(blobs)]
        except Exception:
            return out
    for blob in blobs or []:
        items = blob if isinstance(blob, list) else [blob]
        for item in items:
            if not isinstance(item, dict):
                continue
            graph = item.get("@graph")
            if isinstance(graph, list):
                items.extend(graph)
            name = item.get("name")
            if isinstance(name, str) and name and not out.get("name"):
                out["name"] = name.strip()[:120]
            offers = item.get("offers")
            if isinstance(offers, list):
                offers = offers[0] if offers else None
            if isinstance(offers, dict):
                price = offers.get("price") or offers.get("lowPrice")
                if price is not None and not out.get("price"):
                    try:
                        out["price"] = float(str(price).replace(",", "."))
                    except Exception:
                        pass
                if offers.get("priceCurrency") and not out.get("currency"):
                    out["currency"] = str(offers["priceCurrency"])
    return out


def _price(text: str):
    """The price *stated* by a page: a labelled amount, never the first euro.

    A product page is full of euro amounts (accessories, instalments, shipping,
    "prezzo consigliato" notes). Measured on a Unieuro page: the first euro in
    the text was 199 while the product cost a different amount, so an unlabelled
    fallback is worse than a missing price.
    """
    text = text or ""
    candidates = [found.group(1) for found in PRICE_CTX_RE.finditer(text)]
    for value in candidates:
        clean = value.replace(".", "").replace(",", ".")
        try:
            price = float(clean)
        except Exception:
            continue
        # A price outside this range on a household appliance is a monthly rate,
        # an accessory or a delivery fee, not the product.
        if 80 <= price <= 9000:
            return price
    return None


def _depth(text: str):
    found = DEPTH_RE.search(text or "")
    if found:
        try:
            value = float(found.group(1).replace(",", "."))
            unit = (found.group(2) or "cm").lower()
            if unit == "mm":
                value = value / 10.0
            return round(value, 1)
        except Exception:
            return None
    dims = DIMS_RE.search(text or "")
    if dims:
        # L x P x H: the depth is the middle measure on Italian spec sheets.
        try:
            return float(dims.group(2))
        except Exception:
            return None
    return None


def card_text(text: str) -> str:
    """A search card / product block without the shop's facet labels."""
    text = CARD_NOISE_RE.sub(" ", text or "")
    # "... energetica | ASCIUGATRICE LG ..." leaves a leading separator once the
    # label is gone, and it ended up inside the product name ("LG | LG RC80").
    return re.sub(r"\s+", " ", text).strip(" |,;:·-–")


# MediaWorld prints a whole-euro price as "499,– €" (comma + en dash for the
# zero decimals). Neither half of PRICE_RE can match it, so the product page's
# own DOM price was lost and the ledger said "no price" for a Bosch dryer whose
# buy box clearly showed 499 (measured 7 Dec 2026). Turn the dash into the zero
# it stands for before any price regex runs.
DASH_ZERO_RE = re.compile(r"(\d)\s*([.,])\s*[–—‒-]\s*(?=\s*(?:€|EUR|eur|euro|\b))")


def _dash_zero(text: str) -> str:
    return DASH_ZERO_RE.sub(lambda m: m.group(1) + m.group(2) + "00", text or "")


def _amounts(text: str) -> list[float]:
    # "599, 49 €" is how a split whole/decimal price renders once the newline
    # between the two halves is collapsed: glue it back before matching.
    text = _dash_zero(text)
    text = re.sub(r"(\d)\s*([.,])\s+(\d{1,2})(?=\s*(?:€|EUR|\b))", r"\1\2\3", text or "")
    out = []
    for found in PRICE_RE.finditer(text):
        value = found.group(1) or found.group(2)
        try:
            amount = float(value.replace(".", "").replace(",", "."))
        except Exception:
            continue
        if 80 <= amount <= 9000:
            out.append(amount)
    return out


def block_price(text: str):
    """The price a shop is *asking now*, read from a card or a price block.

    Same numbers a person reads off the card: the RRP says 699, the price next
    to the cart button says 599,49. The instalment plan is cut, not parsed.
    """
    text = " ".join((text or "").split())
    if not text:
        return None
    cut = CTA_CUT_RE.search(text)
    if cut:
        text = text[:cut.start()]
    text = RRP_RE.sub(" ", text)
    amounts = _amounts(text)
    if not amounts:
        return None
    # The shop repeats the price it is asking (whole+decimal, then the same
    # number again) and mentions the RRP once: the most frequent amount wins,
    # the later one on a tie. Delivery fees and instalments are below the range.
    counts: dict[float, list[int]] = {}
    for index, amount in enumerate(amounts):
        counts.setdefault(amount, [0, index])[0] += 1
    return max(counts.items(), key=lambda kv: (kv[1][0], kv[1][1]))[0]


def single_price(text: str):
    """The only price in the window, or None when the window is ambiguous.

    The fallback for a server-rendered page whose amount carries no label at
    all ("649,00 €" alone in the buy box). Used only when exactly one distinct
    amount is present: a page with an accessory price keeps a missing price.
    """
    amounts = sorted(set(_amounts(text)))
    return amounts[0] if len(amounts) == 1 else None


def snippet_price(text: str):
    """The current price quoted by a shop's own search snippet.

    ePrice answers a search with "€ 674,99 -4% € 649,99": the last amount is
    the price now. Only used for a trusted shop host, and tagged in the report.
    """
    amounts = []
    for found in PRICE_RE.finditer(_dash_zero(text)):
        value = found.group(1) or found.group(2)
        try:
            amount = float(value.replace(".", "").replace(",", "."))
        except Exception:
            continue
        if 80 <= amount <= 9000:
            amounts.append(amount)
    return amounts[-1] if amounts else None


def _capacity(text: str):
    for found in CAPACITY_RE.finditer(text or ""):
        try:
            value = float(found.group(1).replace(",", "."))
        except Exception:
            continue
        if 4 <= value <= 12:
            return value
    return None


def _energy_class(text: str):
    for pattern in (CLASS_RE, CLASS_EN_RE):
        found = pattern.search(text or "")
        if found:
            return found.group(1).upper()
    return None


def brand_of(*texts) -> str:
    for text in texts:
        low = (" " + (text or "") + " ").lower()
        for brand in BRANDS:
            if re.search(r"\b%s\b" % re.escape(brand.lower()), low):
                return brand
    return ""


def product(url: str, title: str = "", text: str = "", ld=None,
            price_hint: str = "", allow_bare: bool = False) -> dict:
    """One candidate record. Missing fields stay None: never guessed.

    `price_hint` is the shop's own price block (a card, or the DOM nodes the
    shop marks as the price). It is preferred over the page prose because on a
    JavaScript shop the prose is menus and the price is in an element.
    """
    structured = parse_ld(ld or [])
    body = " ".join((card_text(text) or "").split())
    name = structured.get("name") or title or body[:90]
    name = re.split(r"\s+[|\-–]\s+", name)[0].strip()[:90]
    # A shop card puts the specs in its first line and a SERP title carries them
    # too ("Asciugatrice LG RC80 8 kg pompa di calore"): both are page text.
    scope = ("%s %s" % (title or "", body)).strip()
    price = structured.get("price") or block_price(price_hint) or _price(body[:4000])
    if price is None and allow_bare:
        price = single_price(body[:1500])
    record = {
        "url": url,
        "shop": shop_of(url),
        "title": (title or name)[:120],
        "name": name,
        "brand": brand_of(name, title, body[:300], url),
        "price": price,
        "depth_cm": _depth(scope),
        "capacity_kg": _capacity(scope),
        "energy_class": _energy_class(scope),
        "heat_pump": bool(HEATPUMP_RE.search(scope)),
        "text": body[:1200],
    }
    return record


def merge(base: dict, extra: dict) -> dict:
    out = dict(base or {})
    for key, value in (extra or {}).items():
        if value not in (None, "", [], {}) and out.get(key) in (None, "", [], {}):
            out[key] = value
    return out


def fields(text: str) -> dict:
    """The spec fields of any text block (a SERP snippet, a shop card)."""
    scope = " ".join((card_text(text) or "").split())
    return {"depth_cm": _depth(scope), "capacity_kg": _capacity(scope),
            "energy_class": _energy_class(scope),
            "heat_pump": bool(HEATPUMP_RE.search(scope))}


def normalise_class(value: str):
    """Reg. 2023/2534: a label with '+' is the old scale; the new one is A-G."""
    if not value:
        return None
    if "+" in value:
        return "C"
    return value


def complete(record: dict, need_depth: bool = True) -> bool:
    if not record:
        return False
    if record.get("price") is None:
        return False
    if record.get("capacity_kg") is None:
        return False
    if not record.get("energy_class"):
        return False
    if need_depth and record.get("depth_cm") is None:
        return False
    return True


def label(record: dict) -> str:
    """`LG RC80V9AV2W`: brand plus model, without the category word."""
    brand = record.get("brand") or ""
    name = record.get("name") or record.get("title") or ""
    name = re.sub(r"\b(asciugatric[ei]|lavatric[ei]|lavastoviglie|frigorifer[oi]|"
                  r"condizionator[ei]|forno|forni|tumble dryers?|washing machines?)\b",
                  " ", name, flags=re.I)
    # A shop title repeats the specs the line already carries ("LG RC80 8 kg
    # pompa di calore"): cut the name at the first spec fragment.
    name = re.split(r"\s+(?:\d{1,2}\s?kg\b|pompa di calore|classe\s+[a-g]\b|"
                    r"heat pump|energy class)", name, maxsplit=1, flags=re.I)[0]
    # "... GD 9N5BX-S A pompa di calore" splits at pompa di calore and leaves a
    # dangling article ("GD 9N5BX-S A").
    name = re.sub(r"\s+[aA]$", "", name)
    name = re.sub(r"\s+", " ", name).strip(" -–:,") or "?"
    if brand:
        # A promo banner in front of the product ("ELCTROLUX CELEBRA 35 ANNI CON
        # NOI ELECTROLUX EW6HZ1CH8C"): the second occurrence of the brand is
        # where the model name starts.
        hits = list(re.finditer(r"\b%s\b" % re.escape(brand), name, re.I))
        if len(hits) > 1:
            name = name[hits[1].start():]
    if brand and name.lower().startswith(brand.lower()):
        value = name
    elif brand:
        value = ("%s %s" % (brand, name)).strip()
    else:
        value = name
    return re.sub(r"\s+", " ", value)[:70]
