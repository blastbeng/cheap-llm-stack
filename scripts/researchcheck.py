#!/usr/bin/env python3
"""Battery for the deterministic agent plans: research loop, image chain, policy.

The point of these plans is that they do not depend on a model: the router
emits the tool calls, extracts the fields, composes the answer. So the battery
can drive the real router over HTTP while *it* executes the tool calls from
fixtures — no internet, no MCP server, no llama.cpp needed. What is tested is
exactly what runs in production: the loop, the extraction, the filters, the
message that goes out.

    python3 scripts/researchcheck.py                       # 127.0.0.1:10999
    python3 scripts/researchcheck.py --url http://<board-host>:10000
    python3 scripts/researchcheck.py --only dryers -v

A case fails when a product escaped a constraint, a price was invented, a
placeholder URL reached the answer, the Telegram message was not sent, or the
router answered a capability question with a tool call.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "router"))
import urllib.error
import urllib.request

# The last hop of a plan is a real synthesis call on a 1.7B at ~7 tok/s: the
# answer is written by the model from the ledger, so it is bounded by
# ROUTER_LEDGER_MAX_TOKENS, not by the router.
TIMEOUT = 300.0

TOOLS = [
    "web_search", "web_url_read", "search_and_read", "send_message",
    "read_image", "chroma_query_documents", "openterminal_run",
    "openterminal_file", "run_tool", "find_tool",
    # Open WebUI's flat surface carries these, and the research plan opens a
    # shop's own result grid with them.
    "browser_navigate", "browser_evaluate",
]
PREFIX = "mcp-tools-lite_"


def tool_schemas(names=TOOLS):
    out = []
    for name in names:
        out.append({"type": "function",
                    "function": {"name": PREFIX + name,
                                 "description": name,
                                 "parameters": {"type": "object", "properties": {}}}})
    return out


# ------------------------------------------------------------------- fixtures
SERP = """1. Asciugatrice LG RC80V9AV2W 8 kg pompa di calore
   https://www.unieuro.it/online/Asciugatrici/RC80V9AV2W-pidGOPRC80V9AV2W
   Asciugatrice LG 8 kg classe A profondità 55 cm prezzo 649,00 €
2. Asciugatrice Bosch WQG233D40 Serie 6
   https://www.unieuro.it/online/Asciugatrici/WQG233D40-pidGOPWQG233D40
   Bosch 8 kg classe A 51 cm di profondità 649 €
3. Asciugatrice Samsung DV80TA020AT
   https://www.amazon.it/Samsung-DV80TA020AT-asciugatrice/dp/B08XYZ1234
   Samsung asciugatrice 8 kg pompa di calore
4. Asciugatrice AEG TR8BGH38YA
   https://www.idealo.it/confronta-prezzi/214296453/aeg-tr8bgh38ya.html
   AEG 8 kg classe A 629,99 €
"""

PAGES = {
    "https://www.unieuro.it/online/Asciugatrici/RC80V9AV2W-pidGOPRC80V9AV2W": """Asciugatrice LG RC80V9AV2W a pompa di calore
Prezzo 649,00 € IVA inclusa
Capacità di carico 8 kg
Classe energetica A
Profondità 55 cm
Pompa di calore
""",
    "https://www.unieuro.it/online/Asciugatrici/WQG233D40-pidGOPWQG233D40": """Bosch WQG233D40 asciugatrice Serie 6
Prezzo: 649 €
Capacità di carico 8 kg
Classe energetica A
Profondità 51 cm
Pompa di calore
""",
    # Over size on purpose: 60 cm must never be listed as compact.
    "https://www.amazon.it/Samsung-DV80TA020AT-asciugatrice/dp/B08XYZ1234": """Samsung DV80TA020AT asciugatrice
Prezzo 899,00 €
Capacità 8 kg
Classe energetica A
Profondità 60 cm
Pompa di calore
""",
    "https://www.idealo.it/confronta-prezzi/214296453/aeg-tr8bgh38ya.html": """AEG TR8BGH38YA Asciugatrice
Prezzo 629,99 €
Capacità 8 kg
Classe energetica A
Profondità 54 cm
Pompa di calore
""",
}

def _result(obj) -> str:
    """A `browser_evaluate` reply: `### Result` then the JSON, quoted."""
    return "### Result\n%s\n\n### Ran Playwright code" % json.dumps(json.dumps(obj))


def _card(url: str, name: str, kg: str, depth: str, energy: str, price: str,
          rrp: str = "") -> dict:
    """A shop result card as MediaWorld renders it (measured 1 Dec 2026)."""
    text = ("Scheda classe energetica | ASCIUGATRICE %s A pompa di calore, %s kg, "
            "profondità %s cm, 60 dB(A), Bianco, Classe %s | "
            "Consigliato %s,– € | %s | %s | CONSEGNA GRATIS | "
            "IVA inclusa ed Eco-contributo RAEE | 24 rate mensili da 27,04 € | "
            "Aggiungi al carrello" % (name, kg, depth, energy,
                                      (rrp or price).split(",")[0],
                                      "%s €" % price, "%s€" % price.replace(" ", "")))
    return {"url": url, "text": text}


SEARCH_PREFIX = "https://www.mediaworld.it/it/search.html?query="
# One result grid, as the browser script sees it: the price block of each card
# carries the RRP then the current price, exactly like the live page.
MEDIAWORLD = {"url": SEARCH_PREFIX + "asciugatrice%208%20kg%20classe%20A",
              "cards": [
                  _card("https://www.mediaworld.it/it/product/_lg-rc80v9av2w-8-kg-"
                        "55-cm-classe-a-111111.html", "LG RC80V9AV2W", "8", "55", "A",
                        "649,00", rrp="749"),
                  _card("https://www.mediaworld.it/it/product/_bosch-wqg233d40-8-kg-"
                        "51-cm-classe-a-222222.html", "BOSCH WQG233D40", "8", "51", "A",
                        "659,00", rrp="799"),
                  # Over size on purpose: 60 cm must never be listed as compact.
                  _card("https://www.mediaworld.it/it/product/_samsung-dv80ta020-8-kg-"
                        "60-cm-classe-a-333333.html", "SAMSUNG DV80TA020", "8", "60",
                        "A", "899,00"),
              ], "text": "Risultati asciugatrice 8 kg classe A"}

MEDIAWORLD_NONE = {"url": MEDIAWORLD["url"], "cards": [
    _card("https://www.mediaworld.it/it/product/_candy-gd9n5bx-9-kg-63-cm-classe-c-"
          "444444.html", "CANDY GD 9N5BX-S", "9", "63", "C", "499,00"),
    _card("https://www.mediaworld.it/it/product/_beko-mwbmt392-9-kg-672-cm-classe-c-"
          "555555.html", "BEKO MWBMT392B_IT", "9", "67", "C", "459,00"),
]}

# A SERP that returns only guide pages, no shop: the dryers automation died on
# exactly this ("no model with a readable spec sheet was found").
JUNK_SERP = """1. Asciugatrici 2026: guida all'acquisto
   https://www.tuttogreen.it/asciugatrici-guida-acquisto/
   Come scegliere una asciugatrice: capacità, classe, consumi.
2. Migliori asciugatrici 2026
   https://www.altroconsumo.it/casa-e-famiglia/asciugatrici
   Prova comparativa di 12 asciugatrici.
3. Asciugatrici LG: sito ufficiale
   https://www.lg.com/it/asciugatrici
   Scopri la gamma LG.
"""

DRYERS_PROMPT = """Every day, find the best COMPACT tumble dryers (dryers only, not
washer-dryers) with heat pump, energy class A-C, at the best price in Italy, and
send the results to Telegram.

RESEARCH
- Search with web_search, then open the product pages with web_url_read on
  Amazon.it, Unieuro, MediaWorld, Euronics, Trony, Expert, ePrice, Yeppon.
- Maximum depth 55 cm (45-50 preferred). Read the depth from the product page.
- Class A, B or C.
- 7-9 kg capacity.
- Brands: LG and Samsung first; then Bosch, Siemens, Miele.
- Pick 3-5 models: TOP 1, two alternatives, one absolute lowest price.
"""


class Runner:
    def __init__(self, url: str, verbose: bool = False, serp=SERP,
                 search_page=MEDIAWORLD, shell=("done, exit 0\nOK /tmp/llm-img-test0001.jpg "
                                               "4242 jpg",)):
        self.url = url.rstrip("/")
        self.verbose = verbose
        self.sent = []
        self.calls = []
        self.hops = 0
        self.serp = serp
        self.search_page = search_page
        self.shell = list(shell)
        self.nav = ""

    def post(self, messages, tools=None, extra=None):
        body = {"model": "auto", "messages": messages, "stream": False}
        if tools:
            body["tools"] = tools
        body.update(extra or {})
        req = urllib.request.Request(
            self.url + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                headers = dict(resp.headers)
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            headers = dict(exc.headers or {})
            raw = exc.read()
        return headers, json.loads(raw or b"{}")

    def execute(self, call):
        fn = call.get("function") or {}
        name = str(fn.get("name") or "")
        base = name[len(PREFIX):] if name.startswith(PREFIX) else name
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except Exception:
            args = {}
        if base == "run_tool":
            base, args = str(args.get("name") or ""), (args.get("arguments") or {})
        self.calls.append((base, args))
        if self.verbose:
            print("    call %s %s" % (base, json.dumps(args, ensure_ascii=False)[:120]))
        if base in ("web_search", "search_and_read"):
            return self.serp
        if base == "web_url_read":
            return PAGES.get(str(args.get("url") or ""), "")
        if base == "send_message":
            self.sent.append(str(args.get("text") or ""))
            return "message sent"
        if base == "send_photo":
            self.sent.append("photo:%s" % args.get("filePath"))
            return "photo sent"
        if base == "openterminal_run":
            used = sum(1 for c in self.calls if c[0] == "openterminal_run") - 1
            return self.shell[min(used, len(self.shell) - 1)]
        if base == "browser_navigate":
            self.nav = str(args.get("url") or "")
            return "### Page - Page Title: fixture"
        if base == "browser_evaluate":
            if self.nav.startswith(SEARCH_PREFIX):
                return _result(self.search_page)
            return _result({"url": self.nav, "title": "", "prices": [],
                            "ld": [], "text": ""})
        return "ok"

    def loop(self, prompt, tools=None, extra=None, limit=20):
        messages = [{"role": "user", "content": prompt}]
        headers = {}
        for _ in range(limit):
            self.hops += 1
            headers, payload = self.post(messages, tools, extra)
            choice = (payload.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            calls = message.get("tool_calls") or []
            if not calls:
                return headers, str(message.get("content") or "")
            messages.append({"role": "assistant", "content": message.get("content"),
                             "tool_calls": calls})
            for call in calls:
                messages.append({"role": "tool",
                                 "tool_call_id": call.get("id"),
                                 "name": (call.get("function") or {}).get("name"),
                                 "content": self.execute(call)})
        return headers, ""


def case_dryers(runner: Runner):
    headers, answer = runner.loop(DRYERS_PROMPT, tool_schemas())
    problems = []
    for forbidden in ("Samsung", "60 cm"):
        if forbidden in answer:
            problems.append("a 60 cm model reached the answer (%r)" % forbidden)
    for brand in ("LG", "Bosch", "AEG"):
        if brand not in answer:
            problems.append("expected product missing: %s" % brand)
    # The records carry "EUR 649.00" and the synthesis keeps numbers unchanged, so
    # the currency label may stay EUR: what matters is that a price is there.
    if not re.search(r"\d+[.,]\d{2}\s*(?:€|EUR|euro)|(?:€|EUR|euro)\s*\d+[.,]\d{2}",
                     answer, re.I):
        problems.append("no price in the answer")
    if "https://..." in answer or "(https://...)" in answer:
        problems.append("placeholder URL copied from the prompt")
    if "649" not in answer and "629" not in answer:
        problems.append("verified prices missing")
    if not runner.sent:
        problems.append("nothing was sent to Telegram")
    elif "Samsung" in runner.sent[-1]:
        problems.append("the Telegram message contains the oversized model")
    if runner.hops < 3:
        problems.append("the loop answered after %d hop(s): not a research run"
                        % runner.hops)
    return problems, answer


def case_image(runner: Runner):
    headers, answer = runner.loop("puoi inviarmi un immagine di gerry scotti?",
                                  tool_schemas())
    problems = []
    sent_photo = [c for c in runner.calls if c[0] == "send_photo"]
    if not sent_photo:
        problems.append("send_photo was never called")
    else:
        path = str((sent_photo[0][1] or {}).get("filePath") or "")
        if not path.startswith("/tmp/"):
            problems.append("send_photo got a non-shared path: %r" % path)
    # The model writes the sentence: "inviata"/"inviato"/"sent" all confirm it, and
    # the language is whatever the question was asked in.
    low = answer.lower()
    if not any(word in low for word in ("invia", "sent", "mandat", "spedit")):
        problems.append("the final answer does not confirm the send: %r" % answer[:120])
    return problems, answer


def case_dryers_js(runner: Runner):
    """The live failure: a SERP of guides, then the shop's own result grid.

    Measured 1 Dec 2026 on chat c87928d5: three searches returned guide pages,
    five browser pairs read Amazon menus and a MediaWorld service page, and the
    answer was "no model found". One MediaWorld search page answers with cards
    that carry the specs and the price, so the run must finish from them.
    """
    runner.serp = JUNK_SERP
    headers, answer = runner.loop(DRYERS_PROMPT, tool_schemas())
    problems = []
    low = answer.lower()
    for brand in ("lg", "bosch"):
        if brand not in low:
            problems.append("expected product missing: %s" % brand)
    if "649" not in answer and "659" not in answer:
        problems.append("no card price in the answer")
    if "899" in answer:
        problems.append("the 60 cm model's price reached the answer")
    if "Nessun modello" in answer or "No matching model" in answer:
        problems.append("the answer claims nothing was found while the grid had two")
    if not any(c[0] == "browser_evaluate" for c in runner.calls):
        problems.append("the shop search page was never evaluated")
    # 2 of the hops are the Telegram send and its confirmation; the research
    # part is two searches, two result grids and nothing else.
    navs = [c for c in runner.calls if c[0] == "browser_navigate"]
    if len(navs) > 2:
        problems.append("%d result pages were opened for one grid" % len(navs))
    if runner.hops > 8:
        problems.append("the run used %d hops: it should finish on the grid"
                        % runner.hops)
    return problems, answer


def case_dryers_none(runner: Runner):
    """Nothing fits: the answer must say what it saw and why, not "nothing found"."""
    runner.serp = JUNK_SERP
    runner.search_page = MEDIAWORLD_NONE
    headers, answer = runner.loop(DRYERS_PROMPT, tool_schemas())
    problems = []
    low = answer.lower()
    # The model writes the sentence, so the check is on the facts it must carry:
    # both candidates, their depths, and an explicit "nothing fits".
    if not any(h in low for h in ("no matching", "nessun modello", "none meet",
                                  "nothing fits", "no model")):
        problems.append("the answer does not state that nothing fits: %r" % answer[:200])
    for fragment in ("63 cm", "67 cm"):
        if fragment not in answer:
            problems.append("missing depth %r" % fragment)
    for brand in ("candy", "beko"):
        if brand not in low:
            problems.append("missing rejected candidate %r" % brand)
    # The ledger carries the two MediaWorld links, and the answer may quote them
    # or not: what it may never do is carry a link the ledger does not have (the
    # 1.7B invented an amazon.it URL for a model that does not exist).
    links = re.findall(r"https?://[^\s),]+", answer)
    foreign = [link for link in links
               if not link.startswith("https://www.mediaworld.it/it/product/")]
    if foreign:
        problems.append("the answer contains a link that is not in the data: %s" % foreign)
    return problems, answer


def case_image_retry(runner: Runner):
    """The first lookup finds nothing, the simplified subject does: send it."""
    runner.shell = ("NO-SOURCE", "done, exit 0\nOK /tmp/llm-img-abc123.jpg 372038 jpg")
    # A qualifier ("conduttore") is what makes the second attempt different:
    # "Gerry Scotti conduttore" has no article, "Gerry Scotti" does.
    headers, answer = runner.loop(
        "puoi inviarmi un immagine di gerry scotti conduttore?", tool_schemas())
    problems = []
    runs = [c for c in runner.calls if c[0] == "openterminal_run"]
    if len(runs) < 2:
        problems.append("the second attempt never ran (%d shell hop(s))" % len(runs))
    else:
        first = str(runs[0][1].get("command"))
        second = str(runs[1][1].get("command"))
        if "gerry_scotti_conduttore" not in first:
            problems.append("the first attempt is not the literal subject: %r" % first[:160])
        if "gerry_scotti_conduttore" in second:
            problems.append("the retry repeated the same subject instead of "
                            "simplifying it")
    if not [c for c in runner.calls if c[0] == "send_photo"]:
        problems.append("send_photo was never called after the retry succeeded")
    return problems, answer


def case_image_missing(runner: Runner):
    """Both attempts fail: the answer says where it looked, and blames nobody."""
    runner.shell = ("NO-SOURCE", "NO-SOURCE")
    headers, answer = runner.loop("puoi inviarmi un immagine di gerry scotti?",
                                  tool_schemas())
    problems = []
    if [c for c in runner.calls if c[0] == "send_photo"]:
        problems.append("a photo was sent although no image was found")
    if "Wikipedia" not in answer and "Commons" not in answer:
        problems.append("the answer does not say where it looked: %r" % answer[:200])
    if "precisare il soggetto" in answer:
        problems.append("the answer blames the user for a URL bug")
    return problems, answer


def case_capability(runner: Runner):
    runner.calls, runner.sent, runner.hops = [], [], 0
    headers, answer = runner.loop("cosa sai fare?", tool_schemas(), limit=2)
    problems = []
    if headers.get("X-Route-By") != "capability":
        problems.append("routed by %r instead of capability" % headers.get("X-Route-By"))
    if runner.calls:
        problems.append("a tool was called for a capability question: %s"
                        % [c[0] for c in runner.calls])
    if "web" not in answer.lower():
        problems.append("the answer does not list the connected tools: %r" % answer[:120])
    return problems, answer


def case_task(runner: Runner):
    # Without a live llama-swap the router answers 502 and the headers are the
    # error's: nothing to judge. With a live deployment this is the real check.
    prompt = ("### Task:\nGenerate a concise title summarizing the chat history.\n"
              "### Output:\nJSON format: { \"title\": \"x\" }\n"
              "### Chat History:\n<chat_history>\nchi e Gerry Scotti?\n</chat_history>")
    headers, answer = runner.post([{"role": "user", "content": prompt}])
    problems = []
    if "error" in (answer or {}):
        return [], "skipped: upstream unreachable"
    if headers.get("X-Route-By") != "task":
        problems.append("a background task was routed by %r" % headers.get("X-Route-By"))
    if headers.get("X-Verify") == "refused":
        problems.append("a title request was refused by the fact gate")
    return problems, answer


def case_refusal(runner: Runner):
    headers, answer = runner.post([{"role": "user", "content": "chi e Gerry Scotti?"}])
    problems = []
    if "error" in (answer or {}):
        return [], "skipped: upstream unreachable"
    if headers.get("X-Verify") != "refused":
        problems.append("a named-entity question with no tools was answered anyway")
    return problems, answer


MEDIAWORLD_URL = "https://www.mediaworld.it/it/search.html?query=asciugatrice%208%20kg"
RH80 = ("https://www.mediaworld.it/it/product/_lg-rh80v9avhn-asciugatrice-690-mm-"
        "classe-a-145100219.html")
RNA = ("https://www.mediaworld.it/it/product/_lg-rna1008nwk-asciugatrice-8-kg-60-cm-"
       "classe-a-463719.html")
BOSCH = ("https://www.mediaworld.it/it/product/_bosch-wth83208ii-asciugatrice-7-kg-"
         "613-cm-classe-a-394845.html")
AMZ = "https://amazon.it/dp/B0DK91MTM8"

LEDGER_SERP = """1. ASCIUGATRICE LG RH80V9AVHN Elettrico, 8 kg, profondità 66 ... - MediaWorld
   %s
   ASCIUGATRICE LG RH80V9AVHN Elettrico, 8 kg, profondità 66 cm, Bianco, Classe C.
2. Asciugatrice LG RNA1008NWK, a pompa di calore, 8 kg ... - MediaWorld
   %s
   Asciugatrice LG RNA1008NWK, a pompa di calore, 8 kg, profondità 60 cm, Classe D.
3. BOSCH WTH83208II asciugatrice 7 kg ... - MediaWorld
   %s
   Bosch asciugatrice 8 kg, profondità 65,1 cm, Classe E.
4. Bosch Serie 4 WTH85208II 8 kg
   %s
   Bosch Serie 4 asciugatrice 8 kg pompa di calore.
""" % (RH80, RNA, BOSCH, AMZ)


def _browser_payload(url: str, text: str, prices, pad: int = 9000) -> dict:
    """A MediaWorld `browser_evaluate` reply big enough to need compaction.

    The live page returns 13-17 kB (ld blobs + 4 000 chars of body). The router
    used to head/tail cut that at 9 000 chars, which broke the JSON and lost
    every spec: the synthesizer then read class A from the "classe-a" URL slug.
    """
    return {"url": url, "title": text.split(".")[0][:80], "prices": prices,
            "rrp": [], "ld": ["x" * pad], "text": text}


def case_ledger(runner=None):
    """Offline: rejected candidates keep their real specs in the ledger.

    This is the compact-dryers failure of 7 Dec 2026 replayed without a model:
    three MediaWorld product pages whose URL slugs say "classe-a" but whose own
    text says class C/D/E at 66/60/65.1 cm, plus one Amazon partial (price, no
    depth). The ledger must name the three with their real class, depth and
    price and must not drop them because a partial record exists.
    """
    import llm_router as L
    import research as R

    messages = [{"role": "user", "content": DRYERS_PROMPT}]
    messages.append({"role": "assistant", "content": None, "tool_calls": [{
        "id": "c1", "type": "function",
        "function": {"name": "mcp-tools-lite_web_search",
                     "arguments": json.dumps({"query": "asciugatrici 8 kg"})}}]})
    messages.append({"role": "tool", "tool_call_id": "c1", "content": LEDGER_SERP})
    fill = " Asciugatura a pompa di calore, doppio filtro, programma Eco, 62 dB."
    pages = [
        (RH80, "Asciugatrice LG RH80V9AVHN DUAL Inverter. Classe C, profondità "
               "66 cm, 8 kg." + fill, ["759,08 €", "759,08€"]),
        (RNA, "Asciugatrice LG RNA1008NWK. Classe D, profondità 60 cm, 8 kg." + fill,
              ["475,99 €"]),
        (BOSCH, "Asciugatrice Bosch WTH83208II. Classe E, profondità 65,1 cm, 8 kg."
                + fill, ["464,49 €"]),
    ]
    for index, (url, text, prices) in enumerate(pages, 2):
        call_id, eval_id = "n%d" % index, "e%d" % index
        messages.append({"role": "assistant", "content": None, "tool_calls": [{
            "id": call_id, "type": "function",
            "function": {"name": "mcp-tools-lite_run_tool",
                         "arguments": json.dumps({"name": "browser_navigate",
                                                  "arguments": {"url": url}})}}]})
        messages.append({"role": "tool", "tool_call_id": call_id, "content": "### Page"})
        messages.append({"role": "assistant", "content": None, "tool_calls": [{
            "id": eval_id, "type": "function",
            "function": {"name": "mcp-tools-lite_run_tool",
                         "arguments": json.dumps({"name": "browser_evaluate",
                                                  "arguments": {"function": "() => 0"}})}}]})
        messages.append({"role": "tool", "tool_call_id": eval_id,
                         "content": _result(_browser_payload(url, text, prices))})
    # The partial that used to hide every rejected record.
    messages.append({"role": "assistant", "content": None, "tool_calls": [{
        "id": "a1", "type": "function",
        "function": {"name": "mcp-tools-lite_run_tool",
                     "arguments": json.dumps({"name": "browser_navigate",
                                              "arguments": {"url": AMZ}})}}]})
    messages.append({"role": "tool", "tool_call_id": "a1", "content": "### Page"})
    messages.append({"role": "assistant", "content": None, "tool_calls": [{
        "id": "a2", "type": "function",
        "function": {"name": "mcp-tools-lite_run_tool",
                     "arguments": json.dumps({"name": "browser_evaluate",
                                              "arguments": {"function": "() => 0"}})}}]})
    messages.append({"role": "tool", "tool_call_id": "a2",
                     "content": _result({"url": AMZ, "title": "Bosch Serie 4",
                                         "prices": ["439,00 €"], "ld": [],
                                         "text": "Bosch Serie 4 asciugatrice 8 kg "
                                                 "pompa di calore." + fill})})

    L.cap_tool_results(messages, L.RESEARCH_RESULT_CHARS)
    plan = R.plan_for(messages)
    data = R._collect(messages)
    records = R._records(data, plan)
    selected = R._select(records, plan)
    ledger = "\n".join(item["text"] for item in
                       R._ledger(plan, records, selected, data))
    problems = []
    expected = {
        "RH80V9AVHN": ("class C", "depth 66 cm", "EUR 759.08"),
        "RNA1008NWK": ("class D", "depth 60 cm", "EUR 475.99"),
        "WTH83208II": ("class E", "depth 65.1 cm", "EUR 464.49"),
    }
    for model, fragments in expected.items():
        line = next((ln for ln in ledger.splitlines() if model in ln), "")
        if not line:
            problems.append("ledger lost rejected candidate %s" % model)
            continue
        for fragment in fragments:
            if fragment not in line:
                problems.append("%s ledger line lacks %r: %r"
                                % (model, fragment, line[:200]))
        if model == "RH80V9AVHN" and "class A" in line:
            problems.append("RH80V9AVHN kept the URL slug's class A")
    if "depth 55.7" in ledger:
        problems.append("a comparator's 55.7 cm leaked into the ledger")
    if "Bosch Serie 4" not in ledger:
        problems.append("the partial record disappeared")
    return problems, ledger


CASES = {
    "dryers": case_dryers,
    "ledger": case_ledger,
    "dryers-js": case_dryers_js,
    "dryers-none": case_dryers_none,
    "image": case_image,
    "image-retry": case_image_retry,
    "image-missing": case_image_missing,
    "capability": case_capability,
    "task": case_task,
    "refusal": case_refusal,
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:10999")
    parser.add_argument("--only", default="")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    names = [n.strip() for n in args.only.split(",") if n.strip()] or list(CASES)
    failed = 0
    for name in names:
        runner = Runner(args.url, args.verbose)
        try:
            problems, answer = CASES[name](runner)
        except Exception as exc:
            problems, answer = ["exception: %s" % exc], ""
        status = "PASS" if not problems else "FAIL"
        print("%-10s %s  hops=%d calls=%d sent=%d" % (
            name, status, runner.hops, len(runner.calls), len(runner.sent)))
        if problems:
            failed += 1
            for problem in problems:
                print("    - %s" % problem)
        if problems or args.verbose:
            print("    answer: %s" % " ".join(str(answer or "").split())[:300])
    print("\n%d/%d passed" % (len(names) - failed, len(names)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
