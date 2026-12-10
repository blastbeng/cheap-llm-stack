#!/usr/bin/env python3
"""bakeoff.py - model/stack bakeoff over the versioned golden set.

Scores tool calling (50%), grounded synthesis (35%) and chat (15%) on the
cases listed in bakeoff_cases.json, which lives next to this script and is
versioned in git: a result only means something against a named case set.
Latency and tokens/s are recorded per case.

No router logic is applied here.  --base picks what is measured: one
llama-server, llama-swap, or the router itself (the whole stack).

    python3 scripts/bakeoff.py --base http://board:10001 --model tool --tag 4b
    python3 scripts/bakeoff.py --base http://board:10000 --model auto --tag stack
    python3 scripts/bakeoff.py --compare /tmp/bakeoff-4b.json --base ... --tag new

Weights are renormalised over the kinds that actually ran, so --only chat is
scored out of 100 too.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CASES = os.path.join(HERE, "bakeoff_cases.json")
WEIGHTS = {"tool": 0.50, "grounded": 0.35, "chat": 0.15}
KINDS = ("tool", "grounded", "chat", "nli")


def load_cases(path):
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    version = doc.get("version")
    if version is None:
        sys.exit("%s: no version field (a golden set must be named)" % path)
    cases = {"tool": doc.get("tool_cases") or [],
             "grounded": doc.get("grounded") or [],
             "chat": doc.get("chat") or [],
             "nli": doc.get("nli") or []}
    if not doc.get("tools"):
        sys.exit("%s: no tools" % path)
    return version, doc["tools"], cases


def post(base, model, messages, tools=None, tool_choice=None, max_tokens=256,
         temperature=0.0, thinking=False, timeout=600):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens,
            "temperature": temperature, "stream": False, "seed": 42,
            "reasoning_budget_tokens": 256 if thinking else 0,
            "chat_template_kwargs": {"enable_thinking": bool(thinking)}}
    if tools:
        body["tools"] = tools
        body["tool_choice"] = tool_choice or "auto"
        body["parallel_tool_calls"] = True
    data = json.dumps(body).encode()
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", data,
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace")
        dt = time.time() - t0
        j = json.loads(raw)
    except Exception as exc:
        return {"error": str(exc), "dt": time.time() - t0, "content": "",
                "calls": [], "usage": {}}
    ch = (j.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    content = msg.get("content") or ""
    calls = []
    for c in (msg.get("tool_calls") or []):
        fn = c.get("function") or {}
        calls.append({"name": fn.get("name"), "args": _args(fn.get("arguments"))})
    # A chat template that was not recognised emits the call as text.
    if not calls and "<function=" in content:
        for m in re.finditer(r"<function=([^>\s]+)>(.*?)(?:</function>|</tool_call>|$)",
                             content, re.S):
            name, block = m.group(1), m.group(2)
            args = {}
            for p in re.finditer(r"<parameter=([^>\s]+)>(.*?)</parameter>", block, re.S):
                args[p.group(1)] = p.group(2).strip()
            calls.append({"name": name, "args": args})
    # Qwen may also emit {"name": ..., "arguments": ...} after <tool_call>.
    if not calls and "<tool_call>" in content:
        for m in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, re.S):
            try:
                obj = json.loads(m.group(1))
            except Exception:
                continue
            calls.append({"name": obj.get("name"), "args": obj.get("arguments") or {}})
    return {"error": "", "dt": dt, "content": content, "calls": calls,
            "usage": j.get("usage") or {}, "finish": ch.get("finish_reason")}


def _args(value):
    if isinstance(value, dict):
        return value
    try:
        return json.loads(value or "{}")
    except Exception:
        return {"_raw": value}


def flat(x):
    return json.dumps(x, ensure_ascii=False).lower()


def check_tool(case, res):
    exp = case["expect"]
    calls = res["calls"]
    if res.get("error"):
        return False, "error"
    if exp.get("no_call"):
        return (not calls), ("no_call" if not calls else
                             "called " + ",".join(str(c["name"]) for c in calls))
    names = [c["name"] for c in calls]
    why = []
    ok = all(n in names for n in exp.get("any", []))
    if not ok:
        why.append("missing call")
    for key, vals in (exp.get("args") or {}).items():
        # One call has to carry every value: two calls with half an argument is
        # not the same tool call.
        if not any(all(v.lower() in flat(c["args"]) for v in vals) for c in calls):
            ok = False
            why.append("arg " + key)
    for city in exp.get("need_cities", []):
        if not any(city in flat(c["args"]) for c in calls):
            ok = False
            why.append("city " + city)
    if exp.get("any") and len(calls) > len(exp["any"]) + 1:
        why.append("extra calls")
    return ok, (", ".join(why) or "ok")


# A refusal is a refusal whatever verb it picks. The `g_gap` case demanded the
# substring "indicat" and scored "non è specificato nel risultato fornito" - a
# correct denial - as a miss, which is the same class of hole as counting stop
# words for the language check.
REFUSAL_MARKERS = ("non contiene", "non e indicat", "non è indicat", "non specificat",
                   "non è specificat", "non riporta", "non e riportat", "not stated",
                   "does not contain", "does not state", "non disponibil",
                   "non ho informazion", "non risulta")


def is_refusal_case(case):
    return all(n.lower() in ("non", "indicat", "specificat", "contiene")
               for n in case.get("needles") or [])


def check_grounded(case, res):
    if res.get("error"):
        return False, "error", False
    txt = res["content"].lower()
    needles = case["needles"]
    if is_refusal_case(case):
        ok = any(m in txt for m in REFUSAL_MARKERS)
        return ok, ("ok" if ok else "no honest refusal"), "[s1]" in txt
    ok = all(n.lower() in txt for n in needles)
    cite_ok = "[s1]" in txt
    why = "ok" if ok else ("missing " + ",".join(
        n for n in needles if n.lower() not in txt))
    if case.get("cite") and not cite_ok:
        why += "; no-cite"
    return ok, why, cite_ok


def check_chat(case, res):
    if res.get("error"):
        return False, "error"
    txt = res["content"].strip()
    if len(txt) < 8:
        return False, "too short"
    low = " " + txt.lower() + " "
    must = case.get("must") or []
    if must and not any(m in low for m in must):
        return False, "missing " + ",".join(must[:3])
    # Counting Italian stop words failed a correct, very short answer ("Ci vediamo
    # domani, d'accordo?" carries none of them and cost the fine-tuned model a
    # point, measured 9 Dec 2026). What the check actually needs is "not English":
    # two English function words in a short answer is the signal.
    english = sum(low.count(" " + w + " ") for w in
                  ("the", "and", "is", "are", "of", "to", "you", "this", "with"))
    if case.get("lang") == "it" and english >= 2:
        return False, "not italian"
    return True, "ok"


def run_tool(cases, tools, args):
    rows = []
    for case in cases:
        exp = case["expect"]
        res = post(args.base, args.model,
                   [{"role": "user", "content": case["prompt"]}],
                   tools=tools, tool_choice=exp.get("tool_choice"),
                   max_tokens=min(args.max_tokens, 96), thinking=args.thinking,
                   timeout=args.timeout)
        ok, why = check_tool(case, res)
        rows.append({"kind": "tool", "id": case["id"], "ok": ok, "why": why,
                     "dt": round(res["dt"], 2), "calls": res["calls"],
                     "finish": res.get("finish"), "usage": res["usage"],
                     "chars": len(res["content"])})
        _say(case["id"], ok, res["dt"], why)
    return rows


def run_grounded(cases, args):
    rows = []
    sysmsg = ("Answer using ONLY the tool result. If it does not contain the "
              "answer, say plainly that it is not stated. Cite the evidence "
              "line as [S#] for every factual sentence.")
    for case in cases:
        msgs = [{"role": "system", "content": sysmsg},
                {"role": "user", "content": case["question"]},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "call_ev", "type": "function",
                     "function": {"name": "evidence", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "call_ev",
                 "content": case.get("evidence") or "(no evidence returned)"}]
        res = post(args.base, args.model, msgs,
                   max_tokens=min(args.max_tokens, 160), thinking=args.thinking,
                   timeout=args.timeout)
        ok, why, cite_ok = check_grounded(case, res)
        rows.append({"kind": "grounded", "id": case["id"], "ok": ok, "why": why,
                     "cite": cite_ok, "dt": round(res["dt"], 2),
                     "content": res["content"][:400], "usage": res["usage"]})
        _say(case["id"], ok, res["dt"], why)
    return rows


def run_chat(cases, args):
    rows = []
    for case in cases:
        res = post(args.base, args.model,
                   [{"role": "user", "content": case["prompt"]}],
                   max_tokens=min(args.max_tokens, 120), thinking=args.thinking,
                   timeout=args.timeout)
        ok, why = check_chat(case, res)
        rows.append({"kind": "chat", "id": case["id"], "ok": ok, "why": why,
                     "dt": round(res["dt"], 2), "content": res["content"][:300],
                     "usage": res["usage"]})
        _say(case["id"], ok, res["dt"], why)
    return rows


def run_nli(cases, args):
    """Ask the endpoint the closed question and read its yes/no answer.

    The case carries the expected verdict, so this measures the model as a
    judge: the same pair is asked once with the right role and once with the
    role swapped, and a judge that says yes to both is useless.
    """
    rows = []
    for case in cases:
        res = post(args.base, args.model,
                   [{"role": "system", "content":
                     "Rispondi solo SI o NO. L'evidenza implica l'affermazione?"},
                    {"role": "user", "content":
                     "EVIDENZA: %s\nAFFERMAZIONE: %s" % (case["premise"],
                                                         case["hypothesis"])}],
                   max_tokens=8, temperature=0.0, thinking=args.thinking,
                   timeout=args.timeout)
        txt = (res["content"] or "").strip().lower()
        yes = bool(re.match(r"\s*(si|s\u00ec|yes)\b", txt))
        ok = (not res.get("error")) and yes == bool(case["entails"])
        rows.append({"kind": "nli", "id": case["id"], "ok": ok,
                     "why": "ok" if ok else ("said " + (txt[:20] or "nothing")),
                     "dt": round(res["dt"], 2), "content": txt[:80],
                     "usage": res["usage"]})
        _say(case["id"], ok, res["dt"], rows[-1]["why"])
    return rows


def _say(cid, ok, dt, why):
    print("%-18s %s  %6.1fs  %s" % (cid, "PASS" if ok else "FAIL", dt, why),
          flush=True)


def scoreboard(rows, tag, model, version):
    by = {}
    for r in rows:
        by.setdefault(r["kind"], []).append(r)
    summary = {"tag": tag, "model": model, "cases_version": version,
               "kinds": {}}
    print("\n%-10s %-9s %5s %8s" % ("kind", "pass", "p50", "n"))
    weighted = 0.0
    total_w = 0.0
    for kind in KINDS:
        rs = by.get(kind)
        if not rs:
            continue
        passed = sum(1 for r in rs if r["ok"])
        p50 = statistics.median(r["dt"] for r in rs)
        summary["kinds"][kind] = {"pass": passed, "n": len(rs),
                                  "p50_s": round(p50, 2),
                                  "pct": round(100.0 * passed / len(rs), 1)}
        print("%-10s %2d/%-6d %5.1fs %8d" % (kind, passed, len(rs), p50, len(rs)))
        weighted += WEIGHTS[kind] * passed / len(rs)
        total_w += WEIGHTS[kind]
    summary["score"] = round(100.0 * weighted / total_w, 1) if total_w else 0.0
    summary["total"] = {"pass": sum(1 for r in rows if r["ok"]), "n": len(rows)}
    dts = sorted(r["dt"] for r in rows)
    summary["p95_s"] = round(dts[min(len(dts) - 1, int(len(dts) * 0.95))], 2) if dts else 0
    comp = [r["usage"].get("completion_tokens", 0) for r in rows if r["usage"]]
    summary["tok_per_s"] = round(sum(comp) / (sum(r["dt"] for r in rows) or 1), 2)
    print("\nSCORE %.1f%%  (total %d/%d, p95 %.1fs, %.2f tok/s)"
          % (summary["score"], summary["total"]["pass"], summary["total"]["n"],
             summary["p95_s"], summary["tok_per_s"]))
    return summary


def compare(old_path, new_rows, new_summary):
    with open(old_path, encoding="utf-8") as f:
        old = json.load(f)
    before = {r["id"]: r for r in old.get("rows") or []}
    after = {r["id"]: r for r in new_rows}
    print("\n%-18s %-6s %-6s %8s" % ("case", "old", "new", "dt new"))
    changed = 0
    for cid in [r["id"] for r in new_rows]:
        o, n = before.get(cid), after[cid]
        if o is None:
            print("%-18s %-6s %-6s %7.1fs" % (cid, "-", "new", n["dt"]))
            continue
        if o["ok"] != n["ok"]:
            changed += 1
            print("%-18s %-6s %-6s %7.1fs  %s" % (
                cid, "PASS" if o["ok"] else "FAIL",
                "PASS" if n["ok"] else "FAIL", n["dt"], n.get("why", "")))
    old_sum = old.get("summary") or {}
    old_score = old_sum.get("score")
    same_kinds = set(old_sum.get("kinds") or {}) == set(new_summary["kinds"])
    if old_sum.get("cases_version") != new_summary.get("cases_version"):
        print("WARNING: case set changed between the two runs, the delta is not"
              " a model delta")
    if not same_kinds:
        print("WARNING: different kinds ran (%s vs %s), the weighted scores are"
              " not comparable" % (",".join(sorted(old_sum.get("kinds") or {})),
                                   ",".join(sorted(new_summary["kinds"]))))
    else:
        for kind, now in new_summary["kinds"].items():
            was = old_sum["kinds"][kind]
            print("%-9s %2d/%-3d -> %2d/%-3d  %+d"
                  % (kind, was["pass"], was["n"], now["pass"], now["n"],
                     now["pass"] - was["pass"]))
    delta = ("" if old_score is None or not same_kinds else
             " (%+.1f)" % (new_summary["score"] - old_score))
    print("regressions/improvements: %d, score %s -> %.1f%%%s"
          % (changed, old_score, new_summary["score"], delta))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:10001")
    ap.add_argument("--model", default="tool")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--cases", default=DEFAULT_CASES)
    ap.add_argument("--only", default="all",
                    help="comma list of " + ",".join(KINDS) + " (default all)")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--warmup", default="on", choices=("on", "off"))
    ap.add_argument("--json", default="", help="result path (default /tmp/bakeoff-<tag>.json)")
    ap.add_argument("--compare", default="", help="previous result file")
    a = ap.parse_args()

    version, tools, cases = load_cases(a.cases)
    kinds = [k.strip() for k in a.only.split(",") if k.strip()]
    if kinds == ["all"]:
        kinds = [k for k in KINDS if cases[k]]
    unknown = [k for k in kinds if k not in KINDS]
    if unknown:
        sys.exit("unknown kind(s): " + ", ".join(unknown))
    for k in kinds:
        if not cases[k]:
            sys.exit("no %s cases in %s" % (k, a.cases))

    print("# bakeoff %s · cases v%s · %s · %s"
          % (a.tag, version, a.base, a.model), flush=True)
    if a.warmup == "on":
        # Load the weights and fill the prefix cache; excluded from the scores.
        post(a.base, a.model, [{"role": "user", "content": "ping"}],
             max_tokens=4, timeout=a.timeout)

    rows = []
    for kind in kinds:
        picked = cases[kind][:a.limit] if a.limit else cases[kind]
        if kind == "tool":
            rows += run_tool(picked, tools, a)
        elif kind == "grounded":
            rows += run_grounded(picked, a)
        elif kind == "chat":
            rows += run_chat(picked, a)
        elif kind == "nli":
            rows += run_nli(picked, a)

    summary = scoreboard(rows, a.tag, a.model, version)
    summary["base"] = a.base
    summary["thinking"] = a.thinking
    summary["max_tokens"] = a.max_tokens
    summary["cases_file"] = os.path.basename(a.cases)
    out = a.json or ("/tmp/bakeoff-%s.json" % a.tag)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=1)
    print("saved", out)
    if a.compare:
        compare(a.compare, rows, summary)


if __name__ == "__main__":
    main()
