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

BRANDS = ("LG", "Samsung", "Bosch", "Siemens", "Miele", "AEG", "Whirlpool", "Beko",
          "Hisense", "Haier", "Candy", "Electrolux", "Indesit", "Hotpoint",
          "Ariston", "Panasonic", "Sharp", "Teka", "Smeg", "Bertazzoni", "Ikea")

SHOPS = {
    "amazon.it": "Amazon.it",
    "unieuro.it": "Unieuro",
    "mediaworld.it": "MediaWorld",
    "euronics.it": "Euronics",
    "trony.it": "Trony",
    "expert.it": "Expert",
    "eprice.it": "ePrice",
    "yeppon.it": "Yeppon",
    "idealo.it": "idealo",
    "trovaprezzi.it": "Trovaprezzi",
    "monclick.it": "Monclick",
    "comet.it": "Comet",
    "decathlon.it": "Decathlon",
    "leroymerlin.it": "Leroy Merlin",
}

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
CLASS_RE = re.compile(
    r"class(?:e|i)?\s*(?:di\s+)?(?:efficienza\s+)?(?:energetica\s*)?[:\-]?\s*([A-G]\+*)",
    re.I)
CLASS_EN_RE = re.compile(r"energy\s+(?:class|efficiency\s+class)\s*:?\s*([A-G]\+*)", re.I)
HEATPUMP_RE = re.compile(r"pompa di calore|heat\s?pump", re.I)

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


def snippet_price(text: str):
    """The current price quoted by a shop's own search snippet.

    ePrice answers a search with "€ 674,99 -4% € 649,99": the last amount is
    the price now. Only used for a trusted shop host, and tagged in the report.
    """
    amounts = []
    for found in PRICE_RE.finditer(text or ""):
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


def product(url: str, title: str = "", text: str = "", ld=None) -> dict:
    """One candidate record. Missing fields stay None: never guessed."""
    structured = parse_ld(ld or [])
    body = " ".join((text or "").split())
    name = structured.get("name") or title or ""
    name = re.split(r"\s+[|\-–]\s+", name)[0].strip()[:90]
    record = {
        "url": url,
        "shop": shop_of(url),
        "title": (title or name)[:120],
        "name": name,
        "brand": brand_of(name, title, body[:300], url),
        "price": structured.get("price") or _price(body[:4000]),
        "depth_cm": _depth(body),
        "capacity_kg": _capacity(body),
        "energy_class": _energy_class(body),
        "heat_pump": bool(HEATPUMP_RE.search(body)),
        "text": body[:1200],
    }
    return record


def merge(base: dict, extra: dict) -> dict:
    out = dict(base or {})
    for key, value in (extra or {}).items():
        if value not in (None, "", [], {}) and out.get(key) in (None, "", [], {}):
            out[key] = value
    return out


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
    name = re.sub(r"\s+", " ", name).strip(" -–:,") or "?"
    if brand and name.lower().startswith(brand.lower()):
        value = name
    elif brand:
        value = ("%s %s" % (brand, name)).strip()
    else:
        value = name
    return re.sub(r"\s+", " ", value)[:70]


def line(record: dict, lang: str = "it") -> str:
    parts = []
    if record.get("capacity_kg"):
        parts.append("%g kg" % record["capacity_kg"])
    energy = normalise_class(record.get("energy_class"))
    if energy:
        parts.append(energy)
    if record.get("depth_cm"):
        parts.append(("%g cm" if lang == "en" else "%g cm di profondità")
                     % record["depth_cm"])
    if record.get("price"):
        price = ("€%.0f" % record["price"]) if float(record["price"]).is_integer() \
            else ("€%.2f" % record["price"])
        parts.append(price + (" (*)" if record.get("price_source") == "snippet" else ""))
    return "• %s — %s — [%s](%s)" % (label(record), ", ".join(parts) or "dati parziali",
                                     record.get("shop") or shop_of(record.get("url")),
                                     record.get("url"))
