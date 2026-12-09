#!/usr/bin/env python3
"""nlicheck.py - score an entailment judge on the Italian case set.

The verifier needs a judge that says "this evidence line does not support this
sentence" for a wrong *relation* between two true entities - the one failure a
lexicon cannot see. The first candidate (mDeBERTa-v3-base-xnli int8, ONNX
sidecar) scored the contract-99 role swap at 0.915 entailment: it accepted
exactly the fabrication it was added to catch. So a candidate is only worth its
RAM if it passes `scripts/nli_cases.json`, and the critical pairs are a hard
gate, not a percentage.

Two backends, because the two candidate families are different animals:

    # a chat model used as a judge (the 4B that is already loaded: no extra RAM)
    python3 scripts/nlicheck.py --chat http://board:10001 --model tool

    # an ONNX NLI sidecar (onnx_sidecar.py endpoints)
    python3 scripts/nlicheck.py --nli http://board:10900

Exit 0 = every critical pair right and accuracy over --min-accuracy; 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CASES = os.path.join(HERE, "nli_cases.json")

JUDGE_SYSTEM = ("Sei un verificatore. Rispondi solo SI se l'evidenza implica "
                "l'affermazione, NO se non la implica o la contraddice.")
JUDGE_USER = "EVIDENZA:\n%s\n\nAFFERMAZIONE:\n%s"


def load_cases(path):
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if not doc.get("version"):
        sys.exit("%s: no version field" % path)
    return doc["version"], doc["cases"]


def _post(url, body, timeout):
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def ask_chat(base, model, premise, hypothesis, timeout, retries=4):
    """One closed question to a chat model; returns (entails, raw, seconds)."""
    body = {"model": model, "temperature": 0,
            "max_tokens": 8, "stream": False,
            "reasoning_budget_tokens": 0,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "system", "content": JUDGE_SYSTEM},
                         {"role": "user",
                          "content": JUDGE_USER % (premise, hypothesis)}]}
    t0 = time.time()
    for attempt in range(retries):
        try:
            j = _post(base.rstrip("/") + "/v1/chat/completions", body, timeout)
            text = ((j.get("choices") or [{}])[0].get("message") or {}).get(
                "content") or ""
            yes = bool(re.match(r"\s*(si|sì|yes)\b", text.strip().lower()))
            return yes, text.strip()[:40], time.time() - t0
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 502, 503, 504) and attempt < retries - 1:
                time.sleep(5)
                continue
            return None, "HTTP %s" % exc.code, time.time() - t0
        except Exception as exc:
            if attempt < retries - 1:
                time.sleep(3)
                continue
            return None, repr(exc)[:60], time.time() - t0


def ask_nli(base, premise, hypothesis, threshold, timeout):
    """One ONNX sidecar call; entails when P(entailment) >= threshold."""
    t0 = time.time()
    try:
        j = _post(base.rstrip("/") + "/nli",
                  {"premise": premise, "hypothesis": hypothesis}, timeout)
    except Exception as exc:
        return None, repr(exc)[:60], time.time() - t0
    p = j.get("entailment")
    if not isinstance(p, (int, float)):
        return None, str(j)[:60], time.time() - t0
    return p >= threshold, "P(entailment)=%.3f" % p, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=DEFAULT_CASES)
    ap.add_argument("--chat", default="", help="OpenAI-compatible base URL")
    ap.add_argument("--model", default="tool")
    ap.add_argument("--nli", default="", help="onnx_sidecar base URL")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="P(entailment) cut for the sidecar backend")
    ap.add_argument("--min-accuracy", type=float, default=0.90)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--label", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    if not a.chat and not a.nli:
        sys.exit("nlicheck: give --chat or --nli")

    version, cases = load_cases(a.cases)
    label = a.label or (("chat:" + a.model) if a.chat else "nli")
    print("# nlicheck %s · cases v%s · %d pairs"
          % (label, version, len(cases)), flush=True)

    rows = []
    for case in cases:
        if a.chat:
            got, raw, secs = ask_chat(a.chat, a.model, case["premise"],
                                      case["hypothesis"], a.timeout)
        else:
            got, raw, secs = ask_nli(a.nli, case["premise"], case["hypothesis"],
                                     a.threshold, a.timeout)
        ok = got is not None and got == bool(case["entails"])
        crit = bool(case.get("critical"))
        rows.append({"id": case["id"], "want": bool(case["entails"]), "got": got,
                     "ok": ok, "critical": crit, "raw": raw, "dt": round(secs, 1)})
        mark = "PASS" if ok else ("FAIL!" if crit else "FAIL ")
        print("%-16s %s want=%-5s got=%-7s %-22s %5.1fs"
              % (case["id"], mark, "yes" if case["entails"] else "no",
                 "?" if got is None else ("yes" if got else "no"), raw, secs),
              flush=True)

    total = len(rows)
    right = sum(1 for r in rows if r["ok"])
    crit = [r for r in rows if r["critical"]]
    crit_bad = [r["id"] for r in crit if not r["ok"]]
    # A false accept is the error that ships a fabrication; a false reject only
    # costs a repair turn. Reported separately so a candidate that trades one
    # for the other cannot look good on accuracy alone.
    false_accept = [r["id"] for r in rows if r["want"] is False and r["got"] is True]
    false_reject = [r["id"] for r in rows if r["want"] is True and r["got"] is False]
    accuracy = right / total if total else 0.0
    print("\n%s: %d/%d (%.0f%%) critical %d/%d  false-accept %d  false-reject %d"
          % (label, right, total, 100 * accuracy, len(crit) - len(crit_bad),
             len(crit), len(false_accept), len(false_reject)))
    if crit_bad:
        print("CRITICAL MISSES: " + ", ".join(crit_bad))
    if false_accept:
        print("false accepts: " + ", ".join(false_accept))
    verdict = (not crit_bad) and accuracy >= a.min_accuracy
    print("VERDICT: %s" % ("USABLE" if verdict else "NOT USABLE"))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"label": label, "cases_version": version,
                       "accuracy": round(accuracy, 3), "rows": rows,
                       "critical_misses": crit_bad,
                       "false_accepts": false_accept,
                       "false_rejects": false_reject,
                       "usable": verdict}, f, indent=1)
        print("saved", a.json)
    sys.exit(0 if verdict else 1)


if __name__ == "__main__":
    main()
