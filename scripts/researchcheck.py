#!/usr/bin/env python3
"""Battery for the deterministic agent plans: research loop, image chain, policy.

The point of these plans is that they do not depend on a model: the router
emits the tool calls, extracts the fields, composes the answer. So the battery
can drive the real router over HTTP while *it* executes the tool calls from
fixtures — no internet, no MCP server, no llama.cpp needed. What is tested is
exactly what runs in production: the loop, the extraction, the filters, the
message that goes out.

    python3 scripts/researchcheck.py                       # 127.0.0.1:10999
    python3 scripts/researchcheck.py --url http://192.168.1.142:10000
    python3 scripts/researchcheck.py --only dryers -v

A case fails when a product escaped a constraint, a price was invented, a
placeholder URL reached the answer, the Telegram message was not sent, or the
router answered a capability question with a tool call.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request

TIMEOUT = 120.0

TOOLS = [
    "web_search", "web_url_read", "search_and_read", "send_message",
    "read_image", "chroma_query_documents", "openterminal_run",
    "openterminal_file", "run_tool", "find_tool",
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
    def __init__(self, url: str, verbose: bool = False):
        self.url = url.rstrip("/")
        self.verbose = verbose
        self.sent = []
        self.calls = []
        self.hops = 0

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
        if base == "web_search":
            return SERP
        if base == "search_and_read":
            return SERP
        if base == "web_url_read":
            return PAGES.get(str(args.get("url") or ""), "")
        if base == "send_message":
            self.sent.append(str(args.get("text") or ""))
            return "message sent"
        if base == "send_photo":
            self.sent.append("photo:%s" % args.get("filePath"))
            return "photo sent"
        if base == "openterminal_run":
            return "done, exit 0\nOK /tmp/llm-img-test0001.jpg 4242"
        if base == "browser_navigate":
            return "### Page - Page Title: fixture"
        if base == "browser_evaluate":
            return '### Result\n"{\\"url\\": \\"\\", \\"title\\": \\"\\", \\"text\\": \\"\\"}"'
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
    if "€" not in answer:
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
    if "inviato" not in answer.lower() and "sent" not in answer.lower():
        problems.append("the final answer does not confirm the send: %r" % answer[:120])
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


CASES = {
    "dryers": case_dryers,
    "image": case_image,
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
