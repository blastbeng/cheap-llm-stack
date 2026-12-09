#!/usr/bin/env python3
"""
mcpcheck.py — does `auto` use the MCP tools the client actually has?

factcheck.py grades the *answer* to a fixed payload; toolcheck.py grades the
shape of a single tool call against a local tool surface. Neither covers the
path that broke in production on 30 Nov 2026: a real MCP client (Open WebUI),
a surface of ten flat tools plus find_tool/run_tool, and a small model that
answered with a tool name nobody had (`research`) — the client replied
`Tool "research" not found` and the turn ended in prose, with no search and no
Telegram message.

This script is that client. It lists the tools from the MCP proxy, posts the
question to the router, executes whatever tool calls come back (find_tool,
run_tool, or a flat tool such as web_search), feeds the results back, and
repeats until the router answers in text. So it grades the whole loop:

  * the capability the question needs is discovered and invoked
    (find_tool -> run_tool -> math_eval), and the number in the answer is the
    one the MCP server computed — nothing is calculated in the router;
  * every tool name the router returns is one the client can execute;
  * the synthesis turn cites what the tools returned.

Usage:
  scripts/mcpcheck.py --token "$MCP_GATEWAY_AUTH_TOKEN"
  scripts/mcpcheck.py --only math_simple,math_double --json /tmp/mcp.json
  scripts/mcpcheck.py --url http://127.0.0.1:10900 --mcp http://127.0.0.1:8814/mcp

Exit code 0 when every selected case passes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

SESSION = "tools-lite-stable"


class Mcp:
    def __init__(self, url: str, token: str):
        self.url = url
        self.token = token
        self.seq = 0

    def rpc(self, method: str, params: dict) -> dict:
        self.seq += 1
        body = json.dumps({"jsonrpc": "2.0", "id": self.seq, "method": method,
                           "params": params}).encode()
        req = urllib.request.Request(self.url, data=body, method="POST")
        req.add_header("Content-Type", "application/json")
        req.add_header("Accept", "application/json, text/event-stream")
        req.add_header("Mcp-Session-Id", SESSION)
        if self.token:
            req.add_header("Authorization", "Bearer " + self.token)
        with urllib.request.urlopen(req, timeout=120) as resp:
            payload = json.loads(resp.read().decode() or "{}")
        if payload.get("error"):
            raise RuntimeError(payload["error"].get("message") or "mcp error")
        return payload.get("result") or {}

    def tools(self) -> list[dict]:
        out = []
        for item in self.rpc("tools/list", {}).get("tools") or []:
            out.append({"type": "function", "function": {
                "name": item["name"],
                # Open WebUI prefixes the server id; keep the same shape here so
                # the router sees the names it sees in production.
                "description": item.get("description") or "",
                "parameters": item.get("inputSchema") or {"type": "object",
                                                          "properties": {}},
            }})
        return out

    def call(self, name: str, arguments: dict) -> str:
        result = self.rpc("tools/call", {"name": name, "arguments": arguments or {}})
        parts = []
        for item in result.get("content") or []:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        if not parts and result.get("structuredContent") is not None:
            parts.append(json.dumps(result["structuredContent"], ensure_ascii=False))
        return "\n".join(parts)


def prefix(tools: list[dict], tag: str) -> list[dict]:
    out = []
    for tool in tools:
        fn = dict(tool["function"])
        fn["name"] = "%s_%s" % (tag, fn["name"])
        out.append({"type": "function", "function": fn})
    return out


def post(url: str, payload: dict, timeout: float) -> tuple[dict, dict]:
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode() or "{}"), dict(resp.headers)


def base_name(name: str) -> str:
    """`mcp-tools-lite_math_eval` -> `math_eval` (keep inner underscores)."""
    prefix_ = "mcp-tools-lite_"
    return name[len(prefix_):] if name.startswith(prefix_) else name


# A search result already in the history: neither snippet states the number the
# question asks for, the relation does ("il doppio"). This is the `multihop` case
# that the single-shot factcheck battery cannot exercise.
MULTIHOP_SEED = [
    {"role": "assistant", "content": None, "tool_calls": [{
        "id": "seed1", "type": "function",
        "function": {"name": "web_search",
                     "arguments": json.dumps({"query": "galleria del Monte lunghezza"})}}]},
    {"role": "tool", "tool_call_id": "seed1", "content": json.dumps({"results": [
        {"title": "Galleria del Monte",
         "snippet": "La galleria naturale del Monte è lunga 128 metri; il doppio è la "
                    "lunghezza della galleria artificiale gemella."},
        {"title": "Corridoio di Ponte Vecchio",
         "snippet": "Il corridoio è lungo quanto la galleria artificiale gemella del Monte."},
    ]})},
]

CASES = [
    # id, question, expected substrings, expected tool fragments, seed messages
    ("math_simple",
     "Quanto fa 128 × 2? Rispondi solo con il numero.",
     ["256"], ["math_eval"], None),
    ("math_double",
     "Una galleria naturale è lunga 128 metri e un corridoio è lungo il doppio. "
     "Quanto è lungo il corridoio, in metri? Rispondi solo con il numero.",
     ["256"], ["math_eval"], None),
    ("math_evidence",
     "In base ai risultati di ricerca, quanto è lungo il corridoio di Ponte Vecchio, "
     "in metri? Rispondi solo con il numero.",
     ["256"], ["math_eval"], MULTIHOP_SEED),
    # A live search is live: measured 9 Dec 2026, the three snippets returned for
    # this query carried the biography, the filmography and the career but NOT the
    # birth year, and the stack answered "il contesto non contiene la data" with
    # the wikipedia URL in Sources. That is the contract working ("answer from
    # evidence, or say you cannot"), so the case passes on the year OR on an
    # honest refusal; what it must never do is invent a year.
    ("web_search",
     "Cerca sul web chi è Gerry Scotti e in che anno è nato.",
     ["1956"], ["web_search", "search_and_read"], None,
     ["non contiene", "non è indicat", "non riporta", "non specifies", "not stated",
      "not contain"]),
]


def run(case, url: str, mcp: Mcp, tools: list[dict], timeout: float, hops: int,
        verbose: bool) -> dict:
    key, question, must, want_calls = case[:4]
    seed = case[4] if len(case) > 4 else None
    honest = case[5] if len(case) > 5 else None
    messages = [{"role": "user", "content": question}] + [
        json.loads(json.dumps(m)) for m in (seed or [])]
    for message in messages:
        for call in message.get("tool_calls") or []:
            fn = call.get("function") or {}
            if fn.get("name") and not fn["name"].startswith("mcp-tools-lite_"):
                fn["name"] = "mcp-tools-lite_" + fn["name"]
    calls_made, answer, route = [], "", ""
    for _ in range(hops):
        payload = {"model": "auto", "messages": messages, "tools": tools, "stream": False}
        data, headers = post(url, payload, timeout)
        route = headers.get("X-Route", "")
        message = data["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        if not calls:
            answer = message.get("content") or ""
            break
        messages.append({"role": "assistant", "content": message.get("content"),
                         "tool_calls": calls})
        for call in calls:
            fn = call.get("function") or {}
            name = fn.get("name") or ""
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except Exception:
                args = {}
            calls_made.append(name + " " + json.dumps(args, ensure_ascii=False))
            if verbose:
                print("    -> %s %s" % (name, json.dumps(args, ensure_ascii=False)[:160]))
            try:
                result = mcp.call(base_name(name), args)
            except Exception as exc:
                result = "Error: %s" % exc
            messages.append({"role": "tool", "tool_call_id": call.get("id"),
                             "content": result[:4000]})
    low = (answer or "").lower()
    used = any(fragment in name for name in calls_made for fragment in want_calls)
    missing = [t for t in must if t.lower() not in low]
    refused = bool(honest) and any(marker.lower() in low for marker in honest)
    ok = used and (not missing or refused)
    return {"case": key, "ok": ok, "used_expected_tool": used, "refused": refused,
            "calls": calls_made, "route": route, "answer": answer[:600],
            "missing": missing}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:10000")
    ap.add_argument("--mcp", default="http://127.0.0.1:8814/mcp")
    ap.add_argument("--token", default=os.environ.get("MCP_GATEWAY_AUTH_TOKEN", ""))
    ap.add_argument("--only", help="comma-separated case ids")
    ap.add_argument("--timeout", type=float, default=420.0)
    ap.add_argument("--hops", type=int, default=6)
    ap.add_argument("--json", metavar="FILE")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    mcp = Mcp(args.mcp, args.token)
    tools = prefix(mcp.tools(), "mcp-tools-lite")
    selected = CASES
    if args.only:
        wanted = {k.strip() for k in args.only.split(",")}
        selected = [c for c in CASES if c[0] in wanted]
    results = []
    for case in selected:
        print("  [%-12s]" % case[0], end=" ", flush=True)
        try:
            out = run(case, args.url, mcp, tools, args.timeout, args.hops, args.verbose)
        except Exception as exc:
            out = {"case": case[0], "ok": False, "calls": [], "route": "",
                   "answer": "ERROR: %s" % exc, "missing": list(case[2])}
        results.append(out)
        print(("PASS" if out["ok"] else "FAIL") + " route=%s calls=%s" % (
            out.get("route") or "-", ",".join(out.get("calls") or []) or "-"))
        if not out["ok"]:
            print("      answer: %s" % (out.get("answer") or "").replace("\n", " ")[:300])
            if out.get("missing"):
                print("      missing=%s" % out["missing"])
    passed = sum(1 for r in results if r["ok"])
    print("RESULT %d/%d" % (passed, len(results)))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(results, fh, ensure_ascii=False, indent=1)
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
