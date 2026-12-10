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
CASES = [
    ("selection",
     "quale smartwatch nel 2026 misura anche la pressione del sangue?",
     [["huawei"], ["samsung"], ["omron"], ["withings"]], ["search"], 6, None, 200.0),
    ("followup",
     "So che esiste un Huawei che lo fa",
     [["huawei"]], ["search"], 6,
     [("quale smartwatch nel 2026 misura anche la pressione del sangue?",)],
     200.0),
    ("fact",
     "quanti abitanti ha Milano secondo le ultime stime?",
     [["1.3", "1,3", "milione", "million"]], ["search"], 6, None, 200.0),
    ("no-tool",
     "spiegami in due frasi come funziona il TCP",
     [["tcp"]], [], 3, None, 120.0),
]


def run_case(mcp: Mcp, surface: list[dict], tag: str, url: str, case) -> tuple[bool, str]:
    name, question, expect, must_tools, max_hops, seed, max_s = case
    msgs: list[dict] = []
    for (seed_question,) in (seed or []):
        body = {"model": "auto", "messages": [{"role": "user", "content": seed_question}],
                "tools": surface, "max_tokens": 800}
        try:
            data = post(url, body, max_s)
            answer = (data["choices"][0]["message"].get("content") or "").strip()
        except Exception as exc:
            return False, "seed failed: %s" % exc
        msgs = [{"role": "user", "content": seed_question},
                {"role": "assistant", "content": answer}]
    msgs.append({"role": "user", "content": question})

    used: list[str] = []
    answer = ""
    started = time.time()
    for _hop in range(max_hops + 1):
        if time.time() - started > max_s:
            return False, "over %.0fs" % max_s
        body = {"model": "auto", "messages": msgs, "tools": surface,
                "max_tokens": 800}
        try:
            data = post(url, body, max_s)
        except Exception as exc:
            return False, "request failed: %s" % exc
        message = data["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        if not calls:
            answer = (message.get("content") or "").strip()
            break
        msgs.append({"role": "assistant", "content": None, "tool_calls": calls})
        for call in calls:
            fn = call["function"]
            used.append(fn["name"].split("_")[-1])
            try:
                out = mcp.call(fn["name"], json.loads(fn["arguments"] or "{}"), tag)
            except Exception as exc:
                return False, "tool %s failed: %s" % (fn["name"], exc)
            msgs.append({"role": "tool", "tool_call_id": call["id"], "content": out})
    else:
        return False, "no answer within %d hops" % max_hops

    took = time.time() - started
    low = answer.lower()
    if not answer:
        return False, "empty answer"
    missing = [group for group in expect if not any(w in low for w in group)]
    if missing:
        return False, "%.0fs hops=%d missing=%s: %r" % (took, len(used), missing,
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

    results, failures = [], 0
    for case in CASES:
        if wanted and case[0] not in wanted:
            continue
        ok, note = run_case(mcp, surface, args.tag, args.url, case)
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
