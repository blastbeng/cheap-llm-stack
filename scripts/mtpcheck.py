#!/usr/bin/env python3
"""mtpcheck.py - prove that speculative decoding (draft-mtp) is actually on.

Why this exists
---------------
`--spec-type draft-mtp` is a llama.cpp flag, and llama.cpp is rebuilt weekly on
this board.  When an upstream change drops or breaks MTP, nothing fails: the
server starts, /health is green, chat answers, the answer is correct - it is
just 30-40 % slower, which nobody notices until an agent turn crawls.  A build
gate that only checks tool calling cannot see that.

What is measured
----------------
llama.cpp reports the speculative counters in the response's `timings` block:

    "draft_n": 28, "draft_n_accepted": 9

`draft_n > 0` is the only signal that cannot be faked: the server actually
drafted tokens for this request and the model's MTP head accepted some.  So:
200 + draft_n > 0 is a pass, draft_n == 0 is a fail (the flag was accepted but
did nothing), and a model that does not serve at all is a fail too.

The probe goes through llama-swap on purpose: that is the exact command line
from config.yaml, so a broken flag is caught where it would actually bite.  It
costs no extra memory (it loads `tool`, which the stack loads anyway) and it
retries while llama-swap is busy: right after a restart the router is already
warming the same model and llama-swap answers 429 until the slot frees.

    python3 scripts/mtpcheck.py                          # probe the stack
    python3 scripts/mtpcheck.py --base http://board:10001 --model tool
    python3 scripts/mtpcheck.py --standalone --binary /opt/.../bin/llama-server \\
        --model-file /opt/.../models/Qwen3.5-4B-Q4_0.gguf

Exit code 0 = drafting confirmed, 1 = broken, 2 = flag accepted but MTP not
observable (the field is missing: report it, do not roll back a working build).
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

PROMPT = ("Scrivi in italiano due frasi sul mare d'inverno. "
          "Poi elenca tre citta italiane.")


def _post(url, body, timeout):
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8", "replace"))


def _chat(base, model, timeout):
    body = {"model": model,
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": 64, "temperature": 0.0, "stream": False,
            "reasoning_budget_tokens": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    return _post(base.rstrip("/") + "/v1/chat/completions", body, timeout)


def probe(base, model, wait, timeout):
    """Wait for the slot to be free, then read one answer's timings."""
    deadline = time.time() + wait
    last = "no attempt"
    while time.time() < deadline:
        try:
            status, j = _chat(base, model, timeout)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:300]
            last = "HTTP %s %s" % (exc.code, body)
            # 429/503/502 = busy or still loading: llama-swap queues by refusing.
            if exc.code in (429, 502, 503, 504):
                time.sleep(5)
                continue
            raise SystemExit("mtpcheck: %s\n%s" % (last, body))
        except Exception as exc:  # connection refused while the child binds
            last = repr(exc)
            time.sleep(3)
            continue
        if status != 200:
            last = "HTTP %s" % status
            time.sleep(3)
            continue
        return j
    raise SystemExit("mtpcheck: no answer in %.0fs (%s)" % (wait, last))


def verdict(j):
    timings = j.get("timings") or {}
    usage = j.get("usage") or {}
    drafted = timings.get("draft_n")
    accepted = timings.get("draft_n_accepted")
    text = ((j.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    if not text.strip():
        return 1, "the model answered with an empty content field"
    if drafted is None:
        return 2, ("no speculative counters in timings (%s): the endpoint is "
                   "healthy but MTP cannot be observed" % sorted(timings))
    if drafted == 0:
        return 1, ("draft_n=0: --spec-type draft-mtp was accepted but the "
                   "server drafted nothing (prompt %s tokens, %s generated)"
                   % (usage.get("prompt_tokens"), usage.get("completion_tokens")))
    rate = (accepted or 0) / drafted if drafted else 0.0
    return 0, ("draft_n=%d accepted=%d (%.0f%%) over %s generated tokens"
               % (drafted, accepted or 0, 100.0 * rate,
                  usage.get("completion_tokens")))


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def standalone(binary, model_file, threads, wait):
    """Launch a throwaway llama-server with the MTP flags and probe it.

    Only for a machine where the stack is stopped: the 4B costs ~5.5 GB and on
    a warm board it would push the resident set into swap.
    """
    port = free_port()
    cmd = [binary, "-m", model_file, "--host", "127.0.0.1", "--port", str(port),
           "--threads", str(threads), "--threads-batch", "8", "--parallel", "1",
           "--ctx-size", "2048", "--flash-attn", "on", "--jinja", "--no-webui",
           "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
    log = tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False)
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.time() + wait
        while time.time() < deadline:
            if proc.poll() is not None:
                log.flush()
                tail = open(log.name).read()[-2000:]
                return 1, ("llama-server exited with %s:\n%s"
                           % (proc.returncode, tail))
            try:
                with urllib.request.urlopen("http://127.0.0.1:%d/health" % port,
                                            timeout=3) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(3)
        else:
            return 1, "llama-server did not become healthy in %.0fs" % wait
        j = probe("http://127.0.0.1:%d" % port, "m", 30, 300)
        return verdict(j)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        try:
            os.unlink(log.name)
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:10001")
    ap.add_argument("--model", default="tool")
    ap.add_argument("--wait", type=int, default=300,
                    help="seconds to wait for the slot (model load included)")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--standalone", action="store_true")
    ap.add_argument("--binary", default="/opt/cheap-llm-stack/bin/llama-server")
    ap.add_argument("--model-file",
                    default="/opt/cheap-llm-stack/models/Qwen3.5-4B-Q4_0.gguf")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()

    t0 = time.time()
    if a.standalone:
        rc, msg = standalone(a.binary, a.model_file, a.threads, a.wait)
    else:
        j = probe(a.base, a.model, a.wait, a.timeout)
        rc, msg = verdict(j)
    tag = {0: "OK", 1: "BROKEN", 2: "UNOBSERVED"}[rc]
    print("mtpcheck: %s - %s (%.0fs)" % (tag, msg, time.time() - t0))
    sys.exit(rc)


if __name__ == "__main__":
    main()
