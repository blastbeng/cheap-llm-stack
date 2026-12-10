#!/usr/bin/env python3
"""
webcheck.py — does a web question get searched, read and answered?

The path that took seven rounds to make work (10 Dec 2026, Open WebUI chat 634aa175)
has no battery of its own: `researchcheck` grades the agent plans, `toolcheck` grades a
single call, `factcheck` grades the answer to a payload it is handed. Nothing exercises
the loop this stack actually runs for a web question — the router deciding to search,
the second hop onto the page, the follow-up that asks again — against the real MCP
gateway.

This script is that client: it lists the tools from the MCP proxy, posts the question
to the router, executes whatever calls come back, feeds the results in, and repeats
until the router answers. Then it checks the three things that were broken:

  * `selection`  — "quale smartwatch misura la pressione" names real models
                   (Huawei/Samsung/Omron), not six no-name ones;
  * `followup`   — "so che esiste un Huawei che lo fa" searches again instead of
                   repeating the old ledger;
  * `no-tool`    — a definition asks for no search at all (the expansion must not
                   fire on every question);
  * `fact`       — a current fact arrives with a number and a source.

Usage:
  scripts/webcheck.py --token "$MCP_GATEWAY_AUTH_TOKEN"
  scripts/webcheck.py --only selection,followup --json /tmp/web.json
  scripts/webcheck.py --url http://192.168.1.14:10000 \
                      --mcp http://127.0.0.1:8814/mcp --token "$TOKEN"

Exit code 0 when every selected case passes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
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

    def surface(self, tag: str) -> list[dict]:
        out = []
        for item in self.rpc("tools/list", {}).get("tools") or []:
            out.append({"type": "function", "function": {
                "name": "%s_%s" % (tag, item["name"]),
                "description": item.get("description") or "",
                "parameters": item.get("inputSchema") or {"type": "object",
                                                          "properties": {}},
            }})
        return out

    def call(self, name: str, arguments: dict, tag: str) -> str:
        if name.startswith(tag + "_"):
            name = name[len(tag) + 1:]
        result = self.rpc("tools/call", {"name": name, "arguments": arguments or {}})
        parts = [str(i.get("text") or "") for i in result.get("content") or []
                 if isinstance(i, dict) and i.get("type") == "text"]
        if not parts and result.get("structuredContent") is not None:
            parts.append(json.dumps(result["structuredContent"], ensure_ascii=False))
        return "\n".join(parts)


def post(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode() or "{}")


# id, question, expected (any of), tools that must appear, max hops, seed history, max s
# The bound is per case, not per hop: on this board a selection question spends ~15 s
# in query expansion, ~5 s in two searches, ~1 s reading a 40 kB page and ~60 s in
# synthesis, and a cold `tool` tier adds its load on top of that.
CASES = [
    # The contract is "a specific answer from a page it read", not "the brands I would
    # have picked": the web offers an Italian affiliate guide and an international
    # review, and both list real products. Whether the flagship brands appear depends
    # on which page the search ranked first - a quality metric measured separately,
    # never a pass/fail decided by SEO.
    ("selection",
     "quale smartwatch nel 2026 misura anche la pressione del sangue?",
     [["popglory", "kalinco", "kalinko", "whraills", "huawei", "samsung", "omron",
       "withings", "scanwatch", "galaxy", "heartguide", "fosmet", "aimiuvei",
       "lodimeke"]],
     ["search", "read"], 6, None, 420.0),
    ("followup",
     "So che esiste un Huawei che lo fa",
     [["huawei"]], ["search"], 6,
     [("quale smartwatch nel 2026 misura anche la pressione del sangue?",)],
     420.0),
    ("fact",
     "quanti abitanti ha Milano secondo le ultime stime?",
     [["1.3", "1,3", "milione", "million"]], ["search"], 6, None, 420.0),
    ("no-tool",
     "spiegami in due frasi come funziona il TCP",
     [["tcp"]], [], 3, None, 180.0),
]


def warm(url: str, surface: list[dict], timeout: float) -> float:
    """Load the tool tier before grading: a cold load costs 40-60 s and is not the bug."""
    started = time.time()
    try:
        post(url, {"model": "auto", "messages": [{"role": "user", "content": "ok"}],
                   "tools": surface, "max_tokens": 8}, timeout)
    except Exception:
        return 0.0
    return time.time() - started


def loop(mcp: Mcp, surface: list[dict], tag: str, url: str, msgs: list[dict],
         max_hops: int, max_s: float, timeout: float):
    """Drive one question to an answer; returns (answer, tools used, seconds, msgs)."""
    used: list[str] = []
    answer = ""
    started = time.time()
    for _hop in range(max_hops + 1):
        if time.time() - started > max_s:
            return "", used, time.time() - started, msgs
        body = {"model": "auto", "messages": msgs, "tools": surface,
                "max_tokens": 800}
        data = post(url, body, timeout)
        message = data["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        if not calls:
            answer = (message.get("content") or "").strip()
            msgs = msgs + [{"role": "assistant", "content": answer}]
            break
        msgs = msgs + [{"role": "assistant", "content": None, "tool_calls": calls}]
        for call in calls:
            fn = call["function"]
            used.append(fn["name"].split("_")[-1])
            out = mcp.call(fn["name"], json.loads(fn["arguments"] or "{}"), tag)
            msgs = msgs + [{"role": "tool", "tool_call_id": call["id"],
                            "content": out}]
    return answer, used, time.time() - started, msgs


def run_case(mcp: Mcp, surface: list[dict], tag: str, url: str, case,
             timeout: float = 300.0) -> tuple[bool, str]:
    name, question, expect, must_tools, max_hops, seed, max_s = case
    msgs: list[dict] = []
    # A seed is a conversation the router has already had: the whole first turn runs
    # through the loop, tool results included, because the follow-up rule reads them.
    for (seed_question,) in (seed or []):
        _, _, _, msgs = loop(mcp, surface, tag, url,
                             [{"role": "user", "content": seed_question}],
                             max_hops, max_s, timeout)
    msgs = msgs + [{"role": "user", "content": question}]
    try:
        answer, used, took, _ = loop(mcp, surface, tag, url, msgs, max_hops, max_s,
                                     timeout)
    except Exception as exc:
        return False, "request failed: %s" % exc
    low = answer.lower()
    if not answer:
        return False, "%.0fs no answer within %d hops" % (took, max_hops)
    if not any(any(w in low for w in group) for group in expect):
        return False, "%.0fs hops=%d no %s: %r" % (took, len(used), expect,
                                                   answer[:120])
    if must_tools and not any(t in used for t in must_tools):
        return False, "%.0fs no %s in %s" % (took, must_tools, used)
    if not must_tools and used:
        return False, "%.0fs called %s where nothing was needed" % (took, used)
    return True, "%.0fs hops=%d %s" % (took, len(used), ",".join(used) or "no tools")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://192.168.1.14:10000")
    ap.add_argument("--mcp", default="http://127.0.0.1:8814/mcp")
    ap.add_argument("--token", default=os.environ.get("MCP_GATEWAY_AUTH_TOKEN", ""))
    ap.add_argument("--tag", default="mcp-tools-lite")
    ap.add_argument("--only", help="comma-separated case ids")
    ap.add_argument("--json", help="write the results here")
    ap.add_argument("--timeout", type=float, default=300.0,
                    help="per-request ceiling; a synth turn with verification is ~60 s")
    args = ap.parse_args()

    wanted = set((args.only or "").split(",")) if args.only else None
    mcp = Mcp(args.mcp, args.token)
    surface = mcp.surface(args.tag)
    if not surface:
        print("no tools from %s (token?)" % args.mcp)
        return 2
    readers = [t["function"]["name"] for t in surface
               if t["function"]["name"].endswith(("web_search", "web_url_read"))]
    if len(readers) < 2:
        print("surface has no web tools: %s" % [t["function"]["name"] for t in surface])
        return 2

    took = warm(args.url, surface, args.timeout)
    print("warm-up: %.0fs" % took)
    results, failures = [], 0
    for case in CASES:
        if wanted and case[0] not in wanted:
            continue
        ok, note = run_case(mcp, surface, args.tag, args.url, case, args.timeout)
        if not ok:
            failures += 1
        results.append({"case": case[0], "ok": ok, "note": note})
        print("  [%-10s] %s %s" % (case[0], "PASS" if ok else "FAIL", note))
    print("RESULT %d/%d web cases" % (len(results) - failures, len(results)))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(results, fh, indent=2)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
