#!/usr/bin/env python3
"""ONNX sidecar for the router: multilingual NLI.

The lexicographic verifier in `router/grounding.py` notices a number or a name
that is missing, but it cannot see a wrong *relation* expressed with a synonym
or spread over two sentences. A small multilingual entailment model can: the
claim is the hypothesis, the evidence line is the premise, and `entailment`
below the threshold means the evidence does not support the claim.

The model is `mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` int8, which covers
Italian (HHEM, the other obvious choice, is EN/FR/DE only). It runs on the CPU
through onnxruntime; the router calls it over localhost, so the router itself
stays stdlib-only and a missing sidecar degrades to the old verifier.

Endpoints:
  GET  /health     -> {"status":"ok","model":"...","labels":[...]}
  POST /nli        -> {"premise": "...", "hypothesis": "..."}
                      {"entailment":0.93,"neutral":0.06,"contradiction":0.01,...}
  POST /nli_batch  -> {"pairs":[["premise","hypothesis"], ...]}
                      {"scores":[{"entailment":...}, ...]}
"""
from __future__ import annotations

import json
import math
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import onnxruntime as ort
from tokenizers import Tokenizer

MODEL = os.environ.get("NLI_MODEL", os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "onnx", "nli", "model_int8.onnx"))
TOKENIZER = os.environ.get("NLI_TOKENIZER", os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "onnx", "nli", "tokenizer.json"))
HOST = os.environ.get("NLI_HOST", "127.0.0.1")
PORT = int(os.environ.get("NLI_PORT", "10900"))
MAX_LEN = int(os.environ.get("NLI_MAX_LEN", "512"))
MAX_BODY = int(os.environ.get("NLI_MAX_BODY", str(256 * 1024)))
LABELS = ["entailment", "neutral", "contradiction"]

tokenizer = Tokenizer.from_file(TOKENIZER)
tokenizer.enable_truncation(max_length=MAX_LEN)
session = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
INPUTS = {i.name for i in session.get_inputs()}


def _softmax(values):
    top = max(values)
    exp = [math.exp(v - top) for v in values]
    total = sum(exp) or 1.0
    return [v / total for v in exp]


def nli(premise: str, hypothesis: str) -> dict:
    enc = tokenizer.encode(premise or "", hypothesis or "")
    feeds = {"input_ids": [enc.ids], "attention_mask": [enc.attention_mask]}
    if "token_type_ids" in INPUTS:
        feeds["token_type_ids"] = [enc.type_ids]
    logits = session.run(None, feeds)[0][0]
    probs = _softmax([float(x) for x in logits])
    out = {label: round(prob, 6) for label, prob in zip(LABELS, probs)}
    out["label"] = max(out, key=out.get)
    return out


class Handler(BaseHTTPRequestHandler):
    server_version = "nli-sidecar/1.0"

    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("/health", ""):
            self._send(200, {"status": "ok", "model": os.path.basename(MODEL),
                             "labels": LABELS})
            return
        self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_BODY:
            self._send(413, {"error": "body missing or too large"})
            return
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8", "replace"))
        except Exception as exc:
            self._send(400, {"error": "invalid json: %s" % exc})
            return
        try:
            if self.path.rstrip("/") == "/nli":
                self._send(200, nli(str(body.get("premise") or ""),
                                    str(body.get("hypothesis") or "")))
                return
            if self.path.rstrip("/") == "/nli_batch":
                pairs = body.get("pairs") or []
                if not isinstance(pairs, list) or len(pairs) > 64:
                    self._send(400, {"error": "pairs must be a list of <=64 pairs"})
                    return
                self._send(200, {"scores": [nli(str(p[0]), str(p[1])) for p in pairs]})
                return
            self._send(404, {"error": "not found"})
        except Exception as exc:
            self._send(500, {"error": "%s: %s" % (type(exc).__name__, exc)})

    def log_message(self, fmt, *args):
        sys.stderr.write("nli %s\n" % (fmt % args))


def main() -> int:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print("nli sidecar on %s:%d model=%s" % (HOST, PORT, os.path.basename(MODEL)),
          flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
