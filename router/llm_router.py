#!/usr/bin/env python3
"""
llm-router — the "orchestrator" of cheap-llm-stack.

A dependency-free (stdlib only) OpenAI-compatible facade in front of llama-swap.
It decides *which* model should answer a request, so that the expensive act of
switching models happens rarely and always on purpose.

Why a router and not "one big model":
  * since 30 Nov 2026 the stack is a pipeline of small specialists, all resident
    (3.8 GB): LFM3-1.7B (`chat`) for chat, LFM2-1.2B-Tool (`tool`) for calls,
    Qwen3-1.7B (`rag`) for grounded synthesis and reasoning, LFM2-350M
    (`extract`) for extraction; Qwen3-4B-Instruct (`deep`) is the precision
    tier, and every model answers to exactly one id — llama-swap has no
    `aliases:` entries, the router resolves its own route names;
  * llama-swap can only swap by request *model name*, it cannot inspect content;
  * therefore content-aware routing belongs in this small proxy: keep the cheap,
    always-resident models for what they are good at, and pay a swap only when the
    request genuinely needs the 4B, the VLM or the embedding model.

Decision cascade (fastest first):
  0. tools in the request, or a tool result in the history -> tools / synth
  1. explicit model in the request  -> a router route name (`reason`, `tools`,
     `fast`, ...) resolves to its model and knobs; a llama-swap id is forwarded
     untouched (no routing at all)
  2. images present                 -> vision (single VLM) ; OCR hints only relabel it
  3. deterministic keyword rules     -> code / translate / summarize / reason / trivial
  4. embedding similarity            -> reuses the always-on embedding-model, 0 extra RAM
  5. default                         -> chat (LFM3-1.7B)

Tool calling is the reason step 0 exists. An agent client (Open WebUI, or anything
that speaks OpenAI + MCP/tools) sends `tools` on every turn and expects the same
model to keep interpreting its own tool results, so a tool conversation must never
be downgraded to the fast tier and must never bounce between models: the split
decision below is made once and re-pinned in the sticky table. `rag` scores 9/9 on
the 9-case battery (5 tools, parallel calls, one negative case, two synthesis turns,
IT+EN) — the same score the retired MoE had, at ~3x the wall clock.

`reasoning_budget_tokens` is injected per route because it is the one sampling knob
that changes behaviour here: at 0 the thinking leaks into `content`; the call turn
needs ~90 tokens of thought, and the answer turn needs 256. At 2.8 tok/s every
extra thought token costs 0.36 s, so the router keeps the budgets tight.

`deep` (Qwen3-4B, 3.4 tok/s) is the precision tier: `auto` reaches it only for a
long reasoning question with no tools and no image (ROUTER_DEEP_TIER=1), never
mid-loop, and `model: deep` asks for it explicitly. Everything else stays on
`rag`, which the `reason` route runs with thinking ON per request — the same
model the synthesis turn uses with thinking off.

Every route is sticky per session (X-Session-Id header, else a hash of the first
user message, else client IP+UA) for STICKY_TTL seconds, and the decision is made
once, at the front of the loop: after a tool call has been issued the session keeps
the model that issued it (`sticky-loop`), because a swap is the most expensive
thing this router can do — ~100 s of cold load, plus the prompt cache holding the
tool-schema block. A switch happens only when it is unavoidable: an image turn for
a model with no vision, or the first tool turn of a session that started on the
fast tier.

Response headers: X-Route, X-Route-Model, X-Route-By, X-Route-Ms, X-Route-Budget.

The router also advertises a synthetic model id, `auto`, in GET /v1/models. Without
it a client can only pick a raw llama-swap id (chat, rag, tool, deep, extract,
vision, embedding-model), which is passed through verbatim and therefore
*bypasses* every decision above. `auto`, `router` and `orchestrator` are the three
magic ids that mean "route this request". A route name (`fast`, `assistant`,
`reason`, `tools`, `synth`, `extract`, `vision`, `vision-docs`, `deep`,
`embedding`) is resolved here to its model plus that route's knobs, so debugging
a tier never requires an alias entry in llama-swap.
"""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import math
import os
import re
import select
import socket
import socketserver
import struct
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import budget as BUDGET
import calc as CALC
import clock as CLOCK
import files as FILES
import grounding as G
import metatools as MT
import webread as WR
import policy as POLICY
import research as RESEARCH
import tables as TABLES

UPSTREAM_HOST = os.environ.get("LLAMA_SWAP_HOST", "127.0.0.1")
UPSTREAM_PORT = int(os.environ.get("LLAMA_SWAP_PORT", "10001"))
LISTEN_HOST = os.environ.get("ROUTER_HOST", "0.0.0.0")
LISTEN_PORT = int(os.environ.get("ROUTER_PORT", "10000"))

# Socket timeout of the proxy -> llama-swap connection, i.e. the longest silent
# gap tolerated while a prompt is prefilled (llama.cpp sends the SSE headers and
# then nothing until the first token). It is per read, not a total: once tokens
# flow they arrive far inside it. It has to sit at or above the client's own
# total (Open WebUI 3600 s, LiteLLM 3600 s), otherwise the router cuts a long
# prefill before either layer can: at 21-35 tok/s a 24k-token prompt needs more
# than 900 s, which was the old hardcoded value.
UPSTREAM_TIMEOUT = float(os.environ.get("ROUTER_UPSTREAM_TIMEOUT", "3600"))

# ROUTER_DEBUG_BODY=1 logs the exact JSON handed upstream. It exists for one job:
# a tool-call case that passes straight at `tool` and fails through this proxy is
# only explainable by what the proxy changed in the payload, and guessing that is a
# waste of an afternoon at 20 s per case. Off by default — a request body carries
# user text.
DEBUG_BODY = os.environ.get("ROUTER_DEBUG_BODY", "0") == "1"

STICKY_TTL = int(os.environ.get("ROUTER_STICKY_TTL", "1800"))
SEM_THRESHOLD = float(os.environ.get("ROUTER_SEM_THRESHOLD", "0.45"))
SEM_MIN_MARGIN = float(os.environ.get("ROUTER_SEM_MARGIN", "0.02"))
MAX_STICKY = 1024

# reasoning_budget_tokens per route (llama.cpp's per-request thinking cap). -1 would
# mean "use the server default"; we always say it explicitly so a route change is one
# edit here and not a service restart. Values are measured, see the module docstring:
#   96  for plain chat. 32 was enough for short answers but not for a prompt that
#       needs a real plan: the cap then cuts the thought mid-sentence and the leftover
#       is returned inside `content` (" thinking We need to answer in Italian...") —
#       measured on "spiega passo per passo come funziona TCP" (150 ch of thought in
#       reasoning_content, the rest dumped in content). At 96 the same prompt is clean
#       and often *faster* (26.0 s vs 32.1 s on a Rust/Go comparison) because the
#       model stops re-thinking; typical chat prompts cost 0-3 s more.
#   96  for the tool-call turn as well. 32 looked right on the short battery prompts
#       (7/7 at 17-19 s) but starves the real Open WebUI request: with the MCP
#       instructions as a system message plus "cerca sul web chi è Gerry Scotti e
#       dimmi chi è in due frasi", 32 cuts the thought *while it is planning the
#       call* and dumps "The user asks in Italian: Search the web who is…" into
#       content — no tool_calls at all. Measured on the flat surface, streaming,
#       seeds 15/25/47/55/65: 32 -> 3/5 calls, 64 -> 1/5, 96 -> 5/5 (12-14 s),
#       128 -> 5/5 (12-16 s). The call needs ~90 tokens of thought, not 32.
#   256 for the rare "prove it / design it" request, which is the only place a long
#       thinking pass pays for itself at 10 tok/s
ROUTE_BUDGET = {
    # `fast` hosts chitchat, trivial asks, short translations and code reading.
    # 16 is measured (8 Dec 2026): "Scrivi una lista di 3 città italiane" took
    # 7.6-8.3 s with the exact list, 18.5-21.3 s unlimited (and rambling), and a
    # greeting is not slower because REASON_BUDGET["chitchat"] removes the thought
    # from the social turns that do not need one.
    "fast": int(os.environ.get("ROUTER_BUDGET_FAST", "16")),
    "assistant": int(os.environ.get("ROUTER_BUDGET_CHAT", "96")),
    "reason": int(os.environ.get("ROUTER_BUDGET_REASON", "256")),
    "tools": int(os.environ.get("ROUTER_BUDGET_TOOLS", "96")),
    "vision": int(os.environ.get("ROUTER_BUDGET_VISION", "32")),
    "vision-docs": int(os.environ.get("ROUTER_BUDGET_VISION", "32")),
    # The 350M extractor is a field copier, not a thinker: any thought it spends
    # is a field it does not copy, on the smallest window in the stack (4 k).
    "extract": int(os.environ.get("ROUTER_BUDGET_EXTRACT", "0")),
    # Only used from the `deep` route: at 2.9 tok/s a 256-token thought is 88 s
    # before the first word of the answer.
    "deep": int(os.environ.get("ROUTER_BUDGET_DEEP", "128")),
}
# A tool call is ~120 tokens of reasoning + ~60 of arguments; a client that caps the
# answer at 200 tokens truncates the call instead of the prose, which the agent then
# never sees. Raise the ceiling on tool turns only, never lower a client's value.
TOOLS_MIN_MAX_TOKENS = int(os.environ.get("ROUTER_TOOLS_MIN_MAX_TOKENS", "800"))
# A `response_format` answer that came back wrapped in prose or a code fence gets
# one cold rewrite. The value is short by construction (the client asked for
# JSON), so this is a rewrite budget, not an answer budget.
JSON_REPAIR_TOKENS = int(os.environ.get("ROUTER_JSON_REPAIR_TOKENS", "600"))
# A JSON value shares max_tokens with the model's thought block, and the
# assistant route gives it 96 tokens of thinking. Measured on the board,
# 7 Dec 2026: a `json_object` request with max_tokens 80 answered on the
# assistant route came back with EMPTY content and finish_reason length (the
# whole budget was spent thinking), max_tokens 100 with the value. Same rule as
# TOOLS_MIN_MAX_TOKENS: raise the ceiling, never lower a client's value.
JSON_MIN_MAX_TOKENS = int(os.environ.get("ROUTER_JSON_MIN_MAX_TOKENS", "256"))
# The reasoning route (`reason`, thinking on) must be allowed the thought *and* the
# answer inside max_tokens, because they share it. Measured on the board, 1 Dec
# 2026: max_tokens 200 -> 356 chars of reasoning_content and an EMPTY content;
# 700 -> the answer after the thought. 1024 is 256 of thought plus room.
REASON_MIN_MAX_TOKENS = int(os.environ.get("ROUTER_REASON_MIN_MAX_TOKENS", "1024"))
# A client's max_tokens is the client's contract; the thought block is ours. On
# the plain chat route the two share the budget, so a cap smaller than the thought
# plus a one-liner leaves nothing to say. Measured on the board, 8 Dec 2026:
# "In una frase: cosa è il protocollo TCP?" with max_tokens 60 came back
# finish_reason length with EMPTY content -- the whole 60 tokens went into the
# thought. Raising the ceiling to 352 fixed the empty answer but answered at
# length (155 tokens, 15 s) what was asked short. So the thought is what gives
# way: below this much room for the answer, the turn runs without thinking and
# the client's cap is honoured. The routes whose *job* needs room (tools, json,
# reason, synth) keep their floor instead -- there the answer itself does not fit.
ASSISTANT_ANSWER_MIN = int(os.environ.get("ROUTER_ASSISTANT_ANSWER_MIN", "64"))
# The other half of the same contract: the *answer* needs a ceiling too. A body
# with no `max_tokens` is not "the client trusts us", it is llama.cpp at -1: the
# model generates until EOS or until the 16 384-token context is full, which on
# a tier that shares two cores is most of an hour. Measured on the board, 8 Dec
# 2026, `Quali sono i tre fiumi più lunghi d'Europa?` with no client cap:
# 1201 completion tokens in 131 s, still looping, then 2359 tokens in 262 s on
# the same question a session later. The ceiling is only introduced when the
# client sent none (a client that names its own cap keeps it, as everywhere
# else) and it is set from measurement: 512 cut the TCP/UDP explanation at
# 58.7 s with finish_reason length (the Italian answer is longer than the
# English one it was measured on before the frames got a language), while 768
# finished the same answer at 482 tokens in 51.7 s. `reason`/`tools`/`synth`/
# json keep their own floors above; this map only covers the routes that had
# no ceiling at all.
ANSWER_MAX_TOKENS = {
    "fast": int(os.environ.get("ROUTER_FAST_MAX_TOKENS", "192")),
    "assistant": int(os.environ.get("ROUTER_ANSWER_MAX_TOKENS", "768")),
    "extract": int(os.environ.get("ROUTER_EXTRACT_MAX_TOKENS", "256")),
}
# A route with no entry in ROUTE_BUDGET used to forward *no* budget at all, and
# llama.cpp reads a missing budget as "unrestricted" (-1): `fast` spent 106-136
# tokens of thought to answer "Ciao, come stai?" (4.8 s for a 6-token answer),
# and the same turn with a 30-token client cap came back as EMPTY content with
# finish_reason length (measured on the board, 8 Dec 2026). Two constants close
# that class of bug, so a route added tomorrow cannot be born unlimited:
#   * DEFAULT_ROUTE_BUDGET is what any route without an entry gets;
#   * TIGHT_CAP_BUDGET is the smallest thought a turn is allowed when the client's
#     max_tokens cannot hold the route budget plus a one-liner. It is not 0: at
#     budget 0 the same model answers a trivial turn with a rambling monologue
#     (measured: "In una frase: dove si trova Trento?" -> 3 self-corrections in
#     the answer), while 8 keeps the answer and the finish_reason honest.
DEFAULT_ROUTE_BUDGET = int(os.environ.get("ROUTER_BUDGET_DEFAULT", "96"))
TIGHT_CAP_BUDGET = int(os.environ.get("ROUTER_TIGHT_CAP_BUDGET", "8"))
# A pure social turn buys no thought: measured on the board at budget 0 and 16,
# "come stai?" answered in 2.6 s with a greeting and in 6.2 s with the model
# introducing itself ("Sono un LFM (Liquid Foundation Model)..."), and "dimmi una
# barzelletta" in 4.2 s vs 7.7 s with the same joke. Keyed by the routing
# *reason*, because the reason is what knows the turn is a greeting.
REASON_BUDGET = {"chitchat": int(os.environ.get("ROUTER_BUDGET_CHITCHAT", "0"))}
# The thinking budget belongs to the difficulty of the job, which is what the
# classifier was asked to grade. The reduction applies to the route that pays
# for the thought (`reason`, 256): a `low` reading there is the model saying
# "this is not a reasoning job". Measured on the board, 8 Dec 2026, "Scrivi i
# primi 10 numeri primi separati da virgola" (`llm:math/low`) took 42.6 s at
# 256 and 9.9 s at 32 with the same list both times; the palindrome function
# (`llm:code/low`) 84.4 s at 256 and 55.8 s at 32 with the same code. The other
# routes keep their own budgets: 96 on `assistant` is the setting whose measured
# answers stay short and correct.
LOW_COMPLEXITY_BUDGET = int(os.environ.get("ROUTER_BUDGET_LOW_COMPLEXITY", "32"))


def complexity_of(why: str) -> str:
    """The complexity the classifier named in a routing reason (`llm:<intent>/<x>`).

    The thinking budget belongs to the difficulty of the job, which is what the
    classifier was asked to grade: a `low` reading on the thinking route is the
    model saying "this is not a reasoning job", and it pays for a 256-token
    thought anyway. Measured on the board, 8 Dec 2026, "Scrivi i primi 10 numeri
    primi separati da virgola" (`llm:math/low`): 42.6 s at 256, 9.9 s at 32, the
    same list both times.
    """
    parts = re.split(r"[:/]", (why or ""))
    return parts[-1] if len(parts) == 3 and parts[0] == "llm" else ""


def reason_budget(why: str) -> int | None:
    """The budget a routing *reason* overrides, if any.

    The reason is a label (`chitchat`, `trivial`, `llm:chitchat/low`), so it is
    matched token by token: the classifier's `llm:chitchat/low` means the same
    thing as the rule's `chitchat`, and it is the same turn.
    """
    for token in re.split(r"[:/]", why or ""):
        if token in REASON_BUDGET:
            return REASON_BUDGET[token]
    return None


# A tool turn is two different jobs and they want opposite budgets.
#   * emitting a call  -> 32 tokens of thinking is measured 7/7 at 17-19 s;
#   * writing the answer from the tool result -> the thinking has to FIT, or the
#     model stops with an EMPTY answer (the whole budget is spent thinking and
#     nothing is left to say). Measured on a replayed synthesis turn with real
#     web_search output (LFM2.5-8B-A1B, Open WebUI payload, 3 runs per point):
#       budget  32 -> 0/3 answers   (6 s: pure loss)
#       budget  96 -> 0/3 answers   (the old value)
#       budget 192 -> 2/3 answers   (20-35 s)
#       budget 256 -> 3/3 answers with a compact result (33 s)
#       budget 384 -> 3/3 answers, 54 s
#     An empty answer is exactly what Open WebUI shows as a hung chat, and a
#     32-token cap on the *call* turn plus a 256-token cap on the *answer* turn
#     is the pair that makes both jobs work.
TOOLS_SYNTH_BUDGET = int(os.environ.get("ROUTER_BUDGET_TOOLS_SYNTH", "256"))
# A tool result is re-sent on every following turn, and its size is what the
# model thinks about: the raw 1.5 kB web_search JSON (lanes, timings) produced an
# empty answer at budget 96-128 (0/3, 1/3), while two or three compact
# "title / url / snippet" lines answer at budget 256. Keep head + tail but keep
# it small: the head carries the match, the tail carries the date/source footer.
TOOL_RESULT_MAX_CHARS = int(os.environ.get("ROUTER_TOOL_RESULT_MAX_CHARS", "1500"))
# Below this the model answers a tool request in prose instead of emitting the call.
# Measured, see apply_route_knobs. 0 disables the floor.
TOOLS_MIN_TEMPERATURE = float(os.environ.get("ROUTER_TOOLS_MIN_TEMPERATURE", "0.6"))
# The synthesis turn — the one that has to write the answer from a tool result — is a
# fidelity job, not a sampling job. Measured with scripts/factcheck.py, 28 Nov 2026, on
# replayed web_search turns: the incumbent MoE answered from its own memory three times
# in a row ("Gerry Scotti nacque il 14 gennaio 1961", "Partito Democratico della
# Sinistra", "nel 1991 la conduceva Corrado Guzzanti") while the snippet in the same
# turn said 7 agosto 1956 / PSI di Craxi / Mike Bongiorno. Two cheap levers, both here:
#   * append one instruction to answer only from the results and to say what is missing
#     (TOOLS_GROUNDING_NOTE) — same mechanism as the loop guard, cached prefix intact;
#   * do not raise the temperature to 0.6 on this turn; cap it at 0.2 instead
#     (TOOLS_ANSWER_TEMPERATURE, 0 disables the cap).
# ROUTER_TOOLS_GROUNDING=0 turns the note off, for an A/B or for a client that brings
# its own grounding policy.
TOOLS_GROUNDING = os.environ.get("ROUTER_TOOLS_GROUNDING", "1") == "1"
TOOLS_GROUNDING_NOTE = os.environ.get(
    "ROUTER_TOOLS_GROUNDING_NOTE",
    "[router] The tool results are already in this conversation: answer now with "
    "them, without calling another tool. You may combine, compare and calculate the "
    "data that is there; do not add facts that the results do not contain — if a "
    "detail is missing, say so.")
TOOLS_ANSWER_TEMPERATURE = float(os.environ.get("ROUTER_TOOLS_ANSWER_TEMPERATURE", "0.2"))
# The agent plans (research over shops, image lookup) hand over a ledger of what
# they actually saw, and this is the instruction the synthesis model gets. It is
# English because the model is measurably better at following an English
# instruction, and it says "answer in the language of the question" because the
# answer is the only thing that must be localised — the data never is.
LEDGER_SYSTEM = os.environ.get(
    "ROUTER_LEDGER_SYSTEM",
    "Write the answer to the question from the records below, and from nothing else. "
    "Every record is already exact: keep its names, numbers and links unchanged, "
    "translate only the labels and the reasons into the language of the question, "
    "and never add a shop, a model, a price or a spec that is not there. Use one "
    "short bullet per recommended model (model, specs, price, link) and one line for "
    "the candidates marked partial or rejected, with their reason. If no record "
    "starts with 'fits:', then no model matches: say that first, then list what was "
    "seen and why it does not qualify. Never propose a model, a shop or a link that "
    "is not in a record. Do not print the [S#] ids, the field names or the word "
    "'record'. No preamble, no closing question.")
# A picture lookup is one finished sentence, not a row of fields: told to fill
# "model, specs, price, link" the 1.7B turned "searched Wikipedia, the pageimages
# API and Commons, nothing passed the check" into a product line and lost the
# sources (measured 1 Dec 2026). Translation is the shape that survives: 3/3
# records kept every name, the paths and the reasons.
LEDGER_IMAGE_SYSTEM = os.environ.get(
    "ROUTER_LEDGER_IMAGE_SYSTEM",
    "Each record below is a finished sentence in English about the outcome of a "
    "picture lookup. Answer the question by translating those sentences into the "
    "language of the question: keep every name, path, link and number exactly as it "
    "is, and keep every detail, including the sources that were searched and the "
    "reason nothing was sent. Do not add, drop or reorder facts. Do not print the "
    "[S#] ids. No preamble, no closing question.")
# "No record fits" is the hard branch: asked for "one bullet per recommended
# model", the 1.7B kept inventing a recommended model to fill the shape (measured
# 1 Dec 2026: "LG 3000 ... EUR 399.00 (not listed in the data)", "Euronics
# E1000"). The prompt for that branch asks for the outcome and the rejected
# candidates only, and says twice that nothing may be proposed.
LEDGER_NONE_SYSTEM = os.environ.get(
    "ROUTER_LEDGER_NONE_SYSTEM",
    "None of the records below qualifies, and the records are the only data you "
    "have. Answer the question in three sentences at most: first say that no model "
    "meets the requirements; then name, one short line each, only the candidates "
    "the records carry, with their price, their shop and the reason the record "
    "gives for rejecting them. Never propose a model, a brand, a price or a link "
    "that is not in a record, and do not suggest alternatives. Keep the names, "
    "numbers and links exactly as they are. Do not print the [S#] ids or the field "
    "names. No preamble, no closing question.")
# The plan names the shape of its records; the router owns the prompt.
LEDGER_SYSTEMS = {"records": LEDGER_SYSTEM, "none": LEDGER_NONE_SYSTEM,
                  "image": LEDGER_IMAGE_SYSTEM}
# Loop guard. A slow model can keep asking for "one more page":
# measured on Open WebUI chat 1f7d4872 (web_search -> web_url_read EN -> IT,
# 55 s per turn) it never stopped because every result was page chrome, and the
# fourth turn spent its whole 256-token thinking budget planning another fetch
# and returned no content at all (empty answer, usage.incomplete). So after this
# many tool results the turn is a synthesis turn whether the model agrees or not.
#
# What the guard must NOT do is take the schemas away. Measured here on 28 Nov,
# replayed history, same seed: llama.cpp installs the model's tool-call parser
# only when `tools` is in the request, and `tool_choice: "none"` is not a way
# around it — the server drops the schemas from the rendered prompt all the same
# (prompt_n 132 -> 4). Either way the model's native
# `<tool_call>/<arg_key>/<arg_value>` markup leaks into `content` as plain text,
# Open WebUI renders it verbatim and the run ends with usage.incomplete — that is
# exactly how the 08:09 automation died after three calls. Keeping the schemas
# and appending one user message instead: 2/2 prose answers, 15 s, no call. It is
# also cheaper, because the cached prefix survives and only the appended line is
# prefilled, where dropping the tools re-prefilled all 3 011 tokens (143 s).
#
# 10 results leaves a real run (search -> read -> read -> ...) room before the
# synthesis is forced; 0 disables the guard.
TOOL_LOOP_MAX_RESULTS = int(os.environ.get("ROUTER_TOOL_LOOP_MAX_RESULTS", "10"))
LOOP_GUARD_NOTE = os.environ.get(
    "ROUTER_LOOP_GUARD_NOTE",
    "[router] %d tool results are already in this turn and no further tool result "
    "will be available. Do not call a tool: answer now with what you have, and say "
    "explicitly what you could not verify.")
# The `deep` route reaches Qwen3-4B-Instruct-2507 (3.4 tok/s decode, 12 tok/s
# prefill on this board): it is the precision tier, not a default, because a
# 1.5 kB evidence pack costs ~2 minutes before the first word. DEEP_ENABLED=1
# (see systemd/llm-router.service) lets `auto` choose it for a *long reasoning
# question with no tools and no image*; the id `deep` also works directly. With
# 0, `auto` never chooses it and `looks_deep`/`deep_seen` stay dormant.
DEEP_ENABLED = os.environ.get("ROUTER_DEEP_TIER", "0") == "1"
# "Long enough to be worth an escalation", judged on the last user turn only.
DEEP_MIN_CHARS = int(os.environ.get("ROUTER_DEEP_MIN_CHARS", "400"))
DEEP_MIN_WORDS = int(os.environ.get("ROUTER_DEEP_MIN_WORDS", "25"))
# Mid-chat escalation stays off on purpose: a session that escalated once is
# sticky on `deep` for STICKY_TTL, and the swap itself throws away the prompt
# cache. `auto` reaches `deep` at the front of a session, which is enough.
DEEP_ESCALATE = os.environ.get("ROUTER_DEEP_ESCALATE", "0") == "1"
# How long an escalated session is remembered beyond the sticky TTL.
DEEP_SEEN_TTL = int(os.environ.get("ROUTER_DEEP_SEEN_TTL", "21600"))
CONTEXT_LENGTH = int(os.environ.get("ROUTER_CONTEXT_LENGTH", "12288"))

# --------------------------------------------------------------- grounding ---
# Structural anti-hallucination. The router stopped trusting a text model to
# "answer from the tool results": every tool message becomes a numbered ledger
# ([S1]...), the ledger is injected as a system note, and the answer is checked
# back against it sentence by sentence. See router/grounding.py for why this is
# not a second LLM (a model judging a model propagates errors, arXiv 2606.07937).
GROUNDING = os.environ.get("ROUTER_GROUNDING", "1") == "1"
VERIFY = os.environ.get("ROUTER_VERIFY", "1") == "1"
# Minimum embedding similarity between a claim and its best evidence sentence.
VERIFY_MIN = float(os.environ.get("ROUTER_VERIFY_MIN", "0.55"))
# Multilingual entailment sidecar. The embedding verifier cannot see a wrong
# relation between two true entities; this one can. Empty URL = disabled, and a
# sidecar that is down leaves the old verdict untouched.
# An entailment judge for the one gap the lexicon cannot close.
#
# `_relation_ok` binds a role word and a name inside one evidence line, which
# catches "il corriere è ACME" when the line says "fornitore: ACME". It cannot
# catch the same sentence over a compact record that carries both roles on one
# line ("contratto 42: fornitore ACME, corriere Bartolini"): role and name are
# both there, the binding is wrong.
#
# The first attempt at a second opinion was an ONNX mDeBERTa-xnli sidecar
# (338 MB int8, 750 MB RSS). Measured on the board, 9 Dec 2026, on
# scripts/nli_cases.json: 28/31 but it scored the two role-swap pairs as
# entailment (P=0.915 on the contract-99 one) - it accepts exactly the
# fabrication it was meant to catch, so it stays off. The 4B that is already
# loaded, asked the same closed question, gets every applicable pair right
# (6/6) and costs ~4 s on a claim the lexical check could not settle: no extra
# RAM, no extra model to keep warm.
#
# Default on: it only runs on role claims the lexicon already bound, so a normal
# answer pays nothing, and a wrong binding is a fabrication that ships. 0
# disables. ROUTER_VERIFY_JUDGE_MODEL must be a tier id llama-swap serves.
VERIFY_JUDGE = os.environ.get("ROUTER_VERIFY_JUDGE", "1") == "1"
JUDGE_MODEL = os.environ.get("ROUTER_VERIFY_JUDGE_MODEL", "tool")
JUDGE_TIMEOUT = float(os.environ.get("ROUTER_VERIFY_JUDGE_TIMEOUT", "60"))
JUDGE_MIN = float(os.environ.get("ROUTER_VERIFY_JUDGE_MIN", "0.5"))
_judge_cache: dict = {}
_judge_lock = threading.Lock()
_JUDGE_CACHE_MAX = 512
JUDGE_SYSTEM = ("Sei un verificatore. Rispondi solo SI se l'evidenza implica "
                "l'affermazione, NO se non la implica o la contraddice.")


def judge_score(premise: str, hypothesis: str):
    """1.0 when the 4B says the evidence implies the claim, 0.0 when it does not.

    None means "no opinion" (the judge could not run), and the caller keeps the
    verdict it already had: a measurement that cannot run must never cost the
    answer. The question is closed on purpose - an open "is this supported?"
    invites a paragraph, and this is a 4B under a two-minute budget.
    """
    if not VERIFY_JUDGE:
        return None
    key = ((premise or "")[:400], (hypothesis or "")[:400])
    with _judge_lock:
        if key in _judge_cache:
            return _judge_cache[key]
    payload = {"model": JUDGE_MODEL,
               "temperature": 0, "max_tokens": 8, "stream": False,
               "reasoning_budget_tokens": 0,
               "chat_template_kwargs": {"enable_thinking": False},
               "messages": [{"role": "system", "content": JUDGE_SYSTEM},
                            {"role": "user", "content": "EVIDENZA:\n%s\n\nAFFERMAZIONE:\n%s"
                             % ((premise or "")[:2000], (hypothesis or "")[:1000])}]}
    score = None
    try:
        answer = upstream_json("/v1/chat/completions", payload, timeout=JUDGE_TIMEOUT)
        text = ((answer.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        if re.match(r"\s*(si|s\u00ec|yes)\b", text.strip().lower()):
            score = 1.0
        elif re.match(r"\s*(no|non)\b", text.strip().lower()):
            score = 0.0
        else:
            log("judge: unreadable answer %r" % text.strip()[:40])
    except Exception as exc:
        log("judge unavailable: %s: %s" % (type(exc).__name__, exc))
    if score is not None:
        with _judge_lock:
            if len(_judge_cache) >= _JUDGE_CACHE_MAX:
                _judge_cache.clear()
            _judge_cache[key] = score
    return score


# Share of claims that must be supported for the answer to pass unchanged.
VERIFY_MIN_RATIO = float(os.environ.get("ROUTER_VERIFY_MIN_RATIO", "0.9"))
# One bounded rewrite when the verifier flags claims. 0 disables the retry.
VERIFY_REPAIR = os.environ.get("ROUTER_VERIFY_REPAIR", "1") == "1"
# How much evidence to inject, in claims' worth of text (grounding.py caps it).
GROUNDING_MAX_ITEMS = int(os.environ.get("ROUTER_GROUNDING_MAX_ITEMS", "24"))
# Dynamic tool surface: 31 MCP schemas are 7 640 prompt tokens on this board and
# the model picks the wrong tool more often. Keep the k most relevant plus any
# tool already used in the loop (arXiv 2512.17052: 23-104 % better call accuracy).
TOOLS_DYNAMIC = os.environ.get("ROUTER_TOOLS_DYNAMIC", "1") == "1"
TOOLS_MAX = int(os.environ.get("ROUTER_TOOLS_MAX", "4"))
# Deterministic tool choice for intents that have exactly one right tool. A
# 1.2B model does not reliably read "weather" or "remember this" as a tool call
# (measured: 6/9 vs 9/9 for a 7.5B); the policy layer knows, the model only fills
# the arguments. 0 disables.
TOOL_FORCE = os.environ.get("ROUTER_TOOL_FORCE", "1") == "1"
# After this many tool results in one turn, the next turn is synthesis: the RAG
# model answers from the ledger instead of planning another call. 0 disables.
SYNTH_AFTER = int(os.environ.get("ROUTER_SYNTH_AFTER", "2"))
SYNTH_MIN_TOKENS = int(os.environ.get("ROUTER_SYNTH_MIN_TOKENS", "400"))
# The ledger answer is a list, not an essay: at 7.3 tok/s on this board every 100
# tokens is ~14 s of wall clock, and measurements on the agent plans show the
# useful answer fits in ~250 tokens (one line per candidate).
LEDGER_MAX_TOKENS = int(os.environ.get("ROUTER_LEDGER_MAX_TOKENS", "280"))
# Numeric facts the model may not add: a price, a capacity, a depth. The ledger is
# exact data, so a number in the answer that is not in the ledger is invented —
# cheaper and more precise than the sentence-level verifier, which reads compact
# records badly (measured: 0/3 claims "supported" on a 3-line ledger).
# Both orders matter: the ledger writes "EUR 649.00" and "8 kg", a model may write
# "649,00 €". A price in the "EUR 399.00" form was invisible to the guard and an
# invented "EUR 399.00 (Yeppon)" reached the answer (measured 1 Dec 2026).
FACT_RE = re.compile(
    r"(?:(\d+(?:[.,]\d+)?)\s*(€|eur|euro|kg|cm|mm)(?![a-z]))"
    r"|(?:(?:€|eur|euro)\s*(\d+(?:[.,]\d+)?)(?![\d.,]))", re.I)
SYNTH_TEMPERATURE = float(os.environ.get("ROUTER_SYNTH_TEMPERATURE", "0.2"))
# A synthesis turn is a read-and-cite job: the evidence that matters is the
# newest ledger, not the whole thread. On the 4B (~12 tok/s prefill) a 4 k synth
# prompt cost 316 s on the 1.5 kB `synthweb` case; 2048 keeps the evidence and
# the question while cutting the older turns first. `0` falls back to the model
# cap.
SYNTH_MAX = int(os.environ.get("ROUTER_BUDGET_MAX_SYNTH", "2048"))
# How much of the ledger the synthesis turn reads. `evidence_items` caps by
# characters, not by usefulness: a web ledger of 24 lines carries the answer in
# three and a page footer in the rest, and every line is prefill on a 4B that
# reads at ~17 tok/s. The items are ranked against the question with the resident
# embedder and the top N kept, in their original order (a computed result and a
# "fits:" decision are always kept — the plan put them there to be read).
# 0 disables the selection.
SYNTH_EVIDENCE = int(os.environ.get("ROUTER_SYNTH_EVIDENCE", "8"))
# A targeted rewrite answers one line per flagged sentence, so its cap is per
# sentence, not per answer: 40 tokens is a sentence plus its citation.
REPAIR_SENTENCE_TOKENS = int(os.environ.get("ROUTER_REPAIR_SENTENCE_TOKENS", "200"))
# A question about a named entity, with no tool surface and no evidence, gets a
# deterministic "non posso verificarlo" instead of a model call. This is the one
# place where refusing is the correct answer, and a 1.2-1.7B model asked to
# self-assess does not refuse (measured twice). 0 disables.
STRICT_FACTS = os.environ.get("ROUTER_STRICT_FACTS", "1") == "1"
# Self-consistency on the synthesis turn: sample N answers and keep the one the
# verifier supports best. A 1.2B model is not deterministic in quality — measured
# on the same 7-case battery, one greedy run answered "Martedì" and the next put
# the courier name in the wrong slot. Two samples cost ~10 s and remove most of
# that variance; 1 disables it.
SYNTH_SAMPLES = int(os.environ.get("ROUTER_SYNTH_SAMPLES", "1"))
# MCP meta-tools (find_tool -> run_tool). A 1.2B cannot drive that indirection
# (measured 0/3 on both hops), so the router emits the two calls and the RAG
# model only fills the JSON arguments. 0 disables.
METATOOLS = os.environ.get("ROUTER_METATOOLS", "1") == "1"
# The model that compiles tool arguments: Qwen3-1.7B follows a schema 2/2 where
# LFM2-Tool answers in prose. It is the same model the synth turn uses.
META_ARGS_MODEL = os.environ.get("ROUTER_META_ARGS_MODEL", "rag")
META_ARGS_TOKENS = int(os.environ.get("ROUTER_META_ARGS_TOKENS", "200"))
# Arithmetic over tool results (`router/calc.py`): the quantity a question asks
# for and the evidence states as a relation ("il doppio è la lunghezza della
# gemella") is computed here and enters the ledger as `calculation result: 256`,
# so the synthesis turn reports a number it has evidence for instead of quoting
# the inputs. This is the `multihop` case, the one grounded battery item a 1.7B
# kept failing after every prompt fix: the reading was right, the multiplication
# was not. CALC.MODEL compiles an expression only for relations the module
# cannot derive itself (`chat` is core/persistent, so that hop is warm).
# 0 disables.
CALC_MODEL = CALC.MODEL
# Unknown tool names emitted by the model are remapped onto a real schema when
# the arguments fit, and dropped otherwise (a client answers "Tool X not found"
# and the whole turn dies). 0 disables.
CALL_GUARD = os.environ.get("ROUTER_CALL_GUARD", "1") == "1"
# Deterministic agent plans (research on shops, "send me a picture of X"): the
# router emits the tool calls itself, because a 1.2B answers a deep instruction
# with one search and then the synthesis invents the rest. Measured on the
# dryers automation: one `search_and_read`, a 403 comparator, and a final answer
# copied from the example line of the prompt. 0 disables.
AGENT = os.environ.get("ROUTER_AGENT", "1") == "1"
# Tool results are cut before they reach the ledger. A single fact fits in 1500
# chars; a product page whose price and depth sit in a spec table does not, so
# an agent plan raises the cap (the plan reads fields, it never dumps the page
# into a prompt).
RESEARCH_RESULT_CHARS = int(os.environ.get("ROUTER_RESEARCH_RESULT_CHARS", "9000"))

# --------------------------------------------------------------- classifier ---
# The intent decision used to be a regex cascade, and every reported mistake added
# a rule. A regex cannot tell "spiega come funziona X" (world knowledge) from
# "cerca X e dimmi" (a tool job), and the tables drifted. The decision belongs to
# a model: one call, a fixed JSON schema, cached per question, and the rules stay
# as the fallback when the model answers garbage or the upstream is down.
# Measured on this board (1 Dec 2026): LFM2-350M-Extract answers "chitchat" for
# everything (unusable), LFM3-1.7B is correct on 7/7 prompts at 3.0-5.2 s.
CLASSIFIER = os.environ.get("ROUTER_CLASSIFIER", "1") == "1"
CLASSIFIER_MODEL = os.environ.get("ROUTER_CLASSIFIER_MODEL", "chat")
CLASSIFIER_TIMEOUT = float(os.environ.get("ROUTER_CLASSIFIER_TIMEOUT", "25"))
CLASSIFIER_CACHE_TTL = int(os.environ.get("ROUTER_CLASSIFIER_TTL", "1800"))
CLASSIFIER_MAX_CHARS = int(os.environ.get("ROUTER_CLASSIFIER_MAX_CHARS", "1200"))
CLASSIFIER_PROMPT = os.environ.get(
    "ROUTER_CLASSIFIER_PROMPT",
    "Classify the user request. Answer with JSON only, no prose:\n"
    '{"intent": "chitchat|question|explain|code|math|translate|summarize|extract|'
    'shopping|research|image|action", "complexity": "low|high", '
    '"needs_tools": true|false, "language": "<ISO 639-1 code>"}\n'
    "explain = a why/how that world knowledge can answer; research = needs current "
    "web pages or shop prices; action = send, remember or run something; image = "
    "asks for or about a picture; code = write or debug code; math = a calculation "
    "or a proof.")
REFUSAL_MODEL = os.environ.get("ROUTER_REFUSAL_MODEL", "1") == "1"
REFUSAL_SYSTEM = (
    "The records say there is no evidence for this question. Reply in the language "
    "of the question with two short sentences: you cannot verify it because no "
    "search results or documents were provided, and the user can enable web search "
    "(or repeat the question with a source) to get an answer with citations. Do not "
    "answer the question itself and do not add facts, dates, names or numbers. "
    "Both sentences, and every word in them, must be in the language of the "
    "question: never leave an English phrase in a non-English answer.")
# The last resort when the model's own refusal does not survive the guard. It is
# a fixed sentence, so it cannot follow a language it was not written in: it was
# English only, and an Italian user asking about a small-town mayor got it
# (measured 2 Dec 2026). The language comes from the classifier that already read
# the request; anything unknown keeps English rather than guessing.
REFUSAL_FALLBACK = {
    "it": ("Non posso verificarlo: non sono arrivati risultati di ricerca né "
           "documenti da citare. Attiva la ricerca web (o ripeti la domanda "
           "indicando una fonte) e risponderò citando le fonti. Preferisco dire "
           "che non lo so invece di inventarlo."),
    "en": ("I cannot verify this: the request arrived with no search results "
           "or documents to cite. Enable web search (or repeat the question "
           "with a source) and I will answer with the sources. I would "
           "rather say I do not know than invent it."),
}
CAPABILITY_SYSTEM = (
    "The records are the tools this assistant has right now. Answer the question "
    "about them in the language of the question: one short bullet per capability, "
    "with what it is for, and never claim a capability that is not in the records. "
    "No preamble, no closing question.")
# Identity is not a world fact and not a capability record: asked "who are you"
# the small chat model declares the model it was trained as (measured 7 Dec 2026:
# "sono un Liquid Foundation Model") and the reasoning tier invents a persona
# ("sono Leonardo"). The product answers for itself, with a fixed sentence, in the
# language of the question: no model call, nothing to fabricate.
SELF_DESCRIPTION = {
    "it": ("Sono auto, un assistente che gira interamente su un server locale: "
           "rispondo in streaming, uso strumenti (ricerca web, calcoli esatti, "
           "file, immagini) quando la domanda li richiede e cito le fonti. Quando "
           "non posso verificare un fatto, dico che non lo so invece di inventarlo."),
    "en": ("I am auto, an assistant running entirely on a local server: I answer "
           "in streaming, use tools (web search, exact maths, files, images) when a "
           "question needs them, and cite sources. When I cannot verify a fact I "
           "say I do not know instead of inventing it."),
}
INTENTS = {"chitchat", "question", "explain", "code", "math", "translate",
           "summarize", "extract", "shopping", "research", "image", "action"}
CLASS_ROUTES = {
    "chitchat": "fast",
    "question": "assistant",
    "explain": "assistant",
    "translate": "assistant",
    "summarize": "assistant",
    "shopping": "assistant",
    "research": "assistant",
    "action": "assistant",
    "extract": "extract",
    "code": "reason",
    "math": "reason",
    "image": "vision",
}
_class_cache: dict = {}
_class_lock = threading.Lock()


def _json_object(text: str):
    """The model's verdict, only when the whole reply is one JSON object.

    A classifier that appends "Wait, the user asked in Italian..." after its JSON
    has told us it is unsure; the first object is then a guess, not a verdict.
    Measured on the board, 7 Dec 2026: `Quanti giorni mancano a Natale 2026?` got
    `{"language": "en"}` followed by a prose self-correction, and the English
    label sent an English refusal to an Italian user. Only a reply that is
    exactly one object (optionally in one fence) is a verdict; anything else
    leaves `classify` with None, which is a supported state.
    """
    text = (text or "").strip()
    if not text:
        return None
    fence = re.fullmatch(r"```[A-Za-z]*\s*(.*?)\s*```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        value = json.loads(text)
    except Exception:
        return None
    return value if isinstance(value, dict) else None


def classify(question: str):
    """The model's reading of the request, or None when it is unavailable."""
    if not CLASSIFIER or not (question or "").strip():
        return None
    key = hashlib.sha1((question.strip().lower())[:CLASSIFIER_MAX_CHARS].encode()).hexdigest()
    now = time.time()
    with _class_lock:
        item = _class_cache.get(key)
        if item and now - item[0] < CLASSIFIER_CACHE_TTL:
            return item[1]
    verdict = None
    try:
        payload = upstream_json(
            "/v1/chat/completions",
            {"model": CLASSIFIER_MODEL,
             "messages": [{"role": "system", "content": CLASSIFIER_PROMPT},
                          {"role": "user", "content": question[:CLASSIFIER_MAX_CHARS]}],
             "temperature": 0, "max_tokens": 64, "stream": False,
             "reasoning_budget_tokens": 0,
             "chat_template_kwargs": {"enable_thinking": False}},
            timeout=CLASSIFIER_TIMEOUT)
        content = payload["choices"][0]["message"].get("content") or ""
        verdict = _json_object(content)
        if not verdict or str(verdict.get("intent")) not in INTENTS:
            verdict = None
    except Exception as exc:
        log("classifier unavailable: %s" % exc)
    with _class_lock:
        if len(_class_cache) > 512:
            _class_cache.clear()
        _class_cache[key] = (now, verdict)
    return verdict


def route_for(verdict) -> str:
    """The text route a classification implies ('' when it says nothing)."""
    if not verdict:
        return ""
    intent = str(verdict.get("intent") or "")
    route = CLASS_ROUTES.get(intent, "")
    if intent in ("explain", "question") and str(verdict.get("complexity")) == "high":
        route = "reason"
    return route


def language_code(question: str) -> str:
    """The question's ISO code: the classifier's, or the deterministic guess.

    The fixed sentences of the pipeline (the refusal, the denial of an unstated
    role, the verification note) are keyed by code, so they need the code and not
    the English name. Same cache as `answer_language`: no extra model call.

    The classifier is a model call and it can name nothing: ROUTER_CLASSIFIER=0,
    a timeout while another turn holds the model's only slot, or a failure the
    cache remembers for its TTL. The language of a sentence the machine writes
    must not disappear with it — measured on the board, 7 Dec 2026, with the
    classifier silent, an Italian factual question fell through to '' and was
    refused with the English fallback. `grounding.line_language` already guesses
    it/en from the question for the denial and caveat lines; this is the same
    fallback for the refusal, from the one deterministic hint in `policy`.

    A label can also be wrong while being present: measured on the board, the
    same day, `Quanti giorni mancano a Natale 2026?` was labelled `"en"` by the
    classifier's first object, which then corrected itself in prose. A confident
    Italian score (three function words) overrides a contradictory code, because
    the sentences the pipeline writes cannot follow a guess.
    """
    code = str((classify(question) or {}).get("language") or "").strip().lower()
    code = code.split("-")[0].split("_")[0]
    if code == "it":
        return "it"
    if POLICY.italian_score(question) >= 3:
        return "it"
    # A question that is a bare name plus two Italian function words — "Chi è
    # Gerry Scotti?", "Quando è nato ...?" — is labelled `en` by the classifier
    # (the name dominates the text) and the English refusal went out to an
    # Italian user (measured on the board, 8 Dec 2026). Two Italian markers
    # outrank the label when the text carries no English marker at all: only the
    # absence of the other language counts, nothing is guessed.
    if code and POLICY.italian_score(question) >= 2 and not POLICY.english_score(question):
        return "it"
    # The same rule one step earlier, for the questions the score cannot see:
    # "Chi era Nikola Tesla?" and "Chi ha scritto I Promessi Sposi?" carry a
    # single Italian marker each and a foreign name, so the classifier's `en`
    # won and the Italian user read an English refusal (measured on the board,
    # 8 Dec 2026). An interrogative no other language uses outranks the label;
    # any English marker at all still outranks it in turn.
    if POLICY.italian_ask(question) and not POLICY.english_score(question):
        return "it"
    return code or POLICY.language_guess(question)


def answer_language(question: str) -> str:
    """The English name of the question's language, or '' when unknown.

    The name comes from the classifier, i.e. from a model that already had to read
    the request — the router does not carry a stop-word table per language. The
    synthesis prompts keep saying "in the language of the question" so this is an
    amplifier, never the only instruction.
    """
    return TABLES.LANGUAGES.get(language_code(question), "")


def refusal_fallback(language: str = "") -> str:
    """The fixed refusal, in the question's language when the classifier named it.

    Pure and offline on purpose: the last resort must never depend on a model
    call, and `scripts/guardcheck.py` pins it without a model.
    """
    code = (language or "").strip().lower().split("-")[0].split("_")[0]
    return REFUSAL_FALLBACK.get(code, REFUSAL_FALLBACK["en"])


# A marketplace listing is a product title, not a source: "Nuovo Smartwatch Uomo
# Salute, ECG/HRV/BMI, 1,96 AMOLED (Nero)" was pinned as the richest line and the
# answer repeated it instead of naming a watch (measured 10 Dec 2026).
MARKETPLACES = ("amazon.", "ebay.", "aliexpress.", "temu.", "wish.com", "subito.it")

# A line the plan wrote is never a ranking casualty. The dash is the whole point: the
# ledger renders it as "- fits: AEG TR8BGH38YA ...", so startswith("fits:") missed it
# and the synthesis answered from the rejected records while the plan had already
# chosen a product (measured 10 Dec 2026, dryers 10/10 -> 0/2).
PLAN_LINE = re.compile(r"^\s*[-\u2022*]?\s*(calculation result|fits:)")


def is_marketplace(source: str) -> bool:
    low = (source or "").lower()
    return any(host in low for host in MARKETPLACES)


def compact_items(items: list[dict], question: str, keep: int = 0) -> tuple[list[dict], int]:
    """Keep the `keep` evidence lines that best match the question.

    `evidence_items` caps the ledger by characters, which bounds the prompt but
    not its usefulness: a web result contributes its title, the line with the
    answer, and then a page footer, a cookie banner and a price table for another
    product. Every one of those lines is prefill on a model that reads at ~17
    tok/s and a distraction for a 4B that is asked to cite one of them.

    Ranking uses the embedder that is already resident, so this costs one extra
    embedding batch and not a model. A line that came from the plan is always
    kept ("calculation result" is the answer to a quantity question, "fits:" is a
    decision the plan made), and a failure to rank returns the ledger untouched:
    losing the line that carries the answer to save a second is the wrong trade.
    """
    keep = keep or SYNTH_EVIDENCE
    # A selection question that has a page read answers from the page: a search
    # snippet is a pointer, and a pointer to a marketplace listing is a product title
    # the 4B repeats verbatim (three runs of the selection case, 10 Dec 2026).
    if POLICY.is_selection(question) and any(it.get("kind") == "page" for it in items):
        items = [it for it in items if it.get("kind") == "page"
                 or PLAN_LINE.match(str(it.get("text", "")))]
    direct = [i for i, item in enumerate(items) if not is_marketplace(item.get("source"))]
    if direct and len(direct) < len(items):
        items = [items[i] for i in direct]
    if keep <= 0 or len(items) <= keep:
        return items, 0
    # The newest reply is pinned: when the user asks again and the router searches
    # again, the fresh results are the answer - pinning every page line instead kept
    # seven Popglory snippets and dropped the Huawei ones the new search had just
    # found (measured 10 Dec 2026).
    pinned = [i for i, item in enumerate(items)
              if PLAN_LINE.match(str(item.get("text", "")))
              or item.get("newest")]
    # Always keep the single line that names the most things: on "quale smartwatch"
    # the ranking kept eight lines of guide prose and dropped the one with the models,
    # and the answer hedged with "il contesto non elenca i nomi" while the names were
    # in the ledger (measured 10 Dec 2026, 117 s turn).
    named = [(len(POLICY.proper_names(str(it.get("text", "")))), i)
             for i, it in enumerate(items) if i not in pinned]
    named = [pair for pair in named if pair[0] >= 2]
    if named and len(pinned) < 24:
        pinned.append(max(named)[1])
    rest = [i for i in range(len(items)) if i not in pinned]
    room = keep - len(pinned)
    if room <= 0:
        chosen = pinned[:keep]
    elif len(rest) <= room:
        chosen = pinned + rest
    else:
        try:
            # Same reason as the page excerpt: rank a shortlist, not the whole
            # ledger. 23 lines of 1.2 kB timed out and left the turn unranked and
            # unverified (measured 10 Dec 2026).
            if len(rest) > 3 * keep:
                short = sorted(rest, key=lambda i: -_overlap(question, items[i]["text"]))
                rest = short[:3 * keep]
            vectors = embed([question or ""] + [items[i]["text"][:1200] for i in rest])
            # Cosine alone prefers the line that repeats the question ("9 modelli
            # di smartwatch per la pressione sanguigna") over the line that names
            # one ("Smartwatch Popglory, 1.85\"..."), which is exactly the answer
            # to "quale smartwatch": the page was in the ledger and the names were
            # dropped as off-question (measured 10 Dec 2026).
            scores = {i: G.cosine(vectors[0], vec)
                         + 0.02 * min(3, len(POLICY.proper_names(items[i]["text"])))
                      for i, vec in zip(rest, vectors[1:])}
            chosen = pinned + sorted(rest, key=lambda i: scores[i],
                                     reverse=True)[:room]
        except Exception as exc:
            log("evidence ranking unavailable: %s: %s" % (type(exc).__name__, exc))
            return items, 0
    chosen.sort()
    return [items[i] for i in chosen], len(items) - len(chosen)


def _sentence_rx(text: str):
    """A regex that finds `text` in an answer whatever its whitespace.

    The verifier's claims are whitespace-normalised, the answer is not: an exact
    substring search misses every sentence the model wrapped or indented.
    """
    words = [w for w in text.split() if w]
    if not words:
        return None
    return re.compile(r"\s+".join(re.escape(w) for w in words), re.I)


def ledger_prompt(shape: str, question: str, items=None) -> str:
    """The synthesis system prompt for a record shape, plus the answer language.

    The shape is what the plan says its records are; when it says nothing the
    answer shape is read from the records themselves — a ledger with no "fits:"
    line is the no-match case, which needs its own prompt.
    """
    prompt = LEDGER_SYSTEMS.get(shape or "", "")
    if not prompt:
        prompt = LEDGER_SYSTEM
        if items is not None and not any(
                str(item.get("text") or "").startswith("fits:") for item in items):
            prompt = LEDGER_NONE_SYSTEM
    name = answer_language(question)
    return ("%s Write the answer in %s." % (prompt, name)) if name else prompt


DEFAULT_ROUTE = "assistant"

# route -> llama-swap model id
#
# `reason` lands on `rag` (Qwen3-1.7B): it is the only 1.7B text model on the
# board that reasons *inside* the model, and the route turns its thinking on
# (see REASON_MIN_MAX_TOKENS).
# `assistant`/`fast` stay on LFM3-1.7B, a chat model with a short thought
# budget; `tools` is the non-thinking function-calling model; `deep` is the 4B:
# `auto` only sends it a long reasoning question that needs no tool, because at
# 3.4 tok/s it is a decision, not a default.
ROUTE_MODEL = {
    "fast": "chat",            # Qwen3.5-2B, fast tier, ~7 tok/s
    "assistant": "chat",       # general chat: Qwen3.5-2B
    "reason": "tool",          # Qwen3.5-4B: the reasoning tier, thinking on
    "tools": "tool",           # Qwen3.5-4B, native FC + MTP
    "synth": "tool",           # Qwen3.5-4B, answers only from the ledger
    "extract": "tool",         # the 4B copies fields; the 350M tier is retired
    "vision": "vision",        # LFM3-VL-2B, on demand
    "vision-docs": "vision",
    "deep": "tool",            # the 4B is the precision tier too
    "embedding": "embedding-model",
}
# Which tier the text routes land on. A fine-tuned candidate is a different file
# behind llama-swap, and switching it has to be one environment variable - the
# alternative is editing this table and a restart per experiment, which is how a
# half-reverted table ends up shipping.
TOOL_MODEL = os.environ.get("ROUTER_TOOL_MODEL", "tool").strip() or "tool"
for _route in ("reason", "tools", "synth", "extract", "deep"):
    ROUTE_MODEL[_route] = TOOL_MODEL

# The fast tier, by its llama-swap id. A tool turn addressed to it is redirected to
# the tools route (see Handler.do_POST): the 2B chat model must not be the one that
# reads a tool result, and the 4B `tool` tier is trained for the call.
TINY_MODELS = {"chat"}

# Qwen3.5 templates think by default. `reasoning_budget_tokens=0` alone does not
# stop them (measured: a 40-token greeting turned into 40 tokens of
# `reasoning_content` and an empty `content`), so the switch is the template
# kwarg. These are the model ids that need it, and `normalize_reasoning` must not
# drop it for them.
QWEN35_MODELS = {"chat", "tool"}

# `ROUTER_TIERS_PUBLIC=0` keeps the public surface to `auto` + `embedding-model`:
# every tier id (`chat`, `tool`, `vision`, and the route names) is an operator
# detail and answers 404 to a client. Set it to 1 to allow pinning a tier when
# debugging one.
TIERS_PUBLIC = os.environ.get("ROUTER_TIERS_PUBLIC", "0") == "1"

# Models that declare no `tools` capability in config.yaml. Nothing qualifies now:
# both resident text models declare tools, and the routes that must not see a
# schema are stripped by SCHEMA_FREE_ROUTES.
NO_TOOL_MODELS = set()

# Routes forwarded without a tool surface. Two different reasons, one outcome:
#   * `fast`/`assistant` land on `chat`, which *does* declare tools: it is stripped
#     because intent decided this turn needs no tool (Open WebUI attaches its MCP
#     surface to every message, and a model offered one keeps looking for a reason
#     to call it — measured: "what can you do?" -> web_search for "things to do at
#     home");
#   * `reason`/`synth`/`deep`/`extract` land on a model with no capability at all
#     (NO_TOOL_MODELS).
# `tools` and `vision` keep the schemas: `tool` is the caller, and the VLM emits
# calls too (that is what lets an agent attach an image and tools to one turn).
SCHEMA_FREE_ROUTES = {"fast", "assistant", "reason", "rag", "synth", "deep", "extract"}

# Every id llama-swap actually serves. A proxy in front of this router (Open WebUI
# and LiteLLM both do it) may expose these with a connection prefix, e.g.
# `cheap/auto`; the wire then carries the prefix, and llama-swap has no such id.
MODEL_IDS = set(ROUTE_MODEL.values())

# Every id this router will route or forward: the llama-swap models above, the
# route names, and the two synthetic product ids. Anything else is a typo, and a
# typo is answered *here* rather than forwarded: llama-swap's own 404 carries
# `"src":"llama-swap"` and "no router for requested model", i.e. the same ops
# implementation detail that GET /v1/models is not allowed to show (invariant 2).
_KNOWN_IDS_LOWER = {m.lower() for m in MODEL_IDS} | {"auto", "router", "orchestrator"}


def is_known_model(name: str) -> bool:
    """True when the wire may name it: `auto`, `embedding-model`, or (debug) a tier."""
    low = str(name or "").strip().lower()
    if not TIERS_PUBLIC and low not in ("auto", "embedding-model",
                                       "router", "orchestrator"):
        return False
    return low in ROUTE_MODEL or low in _KNOWN_IDS_LOWER


def is_chat_model(name: str) -> bool:
    """False for the one id that has no chat template (the embedding model).

    `/v1/embeddings` already forces this model; a *chat* request that names it is
    a category error, and llama.cpp answers it with 200 and degenerate text
    instead of a 4xx. One predicate, so the rule is testable without a server.
    """
    return str(name or "").strip().lower() != "embedding-model"

# The ids a client may see in GET /v1/models. Everything else llama-swap serves
# is an ops id: `auto` is the product, `embedding-model` is the embedding
# surface, and a tier name (`chat`, `tool`, `rag`, `deep`, `extract`, `vision`)
# is an implementation detail a client must not be able to pin. A tier id is
# still honoured when it arrives on the wire -- that is how an operator debugs
# one tier -- it is simply never advertised.
PUBLIC_MODEL_IDS = ("auto", "embedding-model")


def public_catalogue(data: dict) -> dict:
    """The body of GET /v1/models: `auto` first, `embedding-model` second.

    llama-swap lists every tier it is configured with; a client reading that
    list would see six ops ids and could pin one, bypassing every routing
    decision. Measured on the board, 7 Dec 2026: Open WebUI's model picker
    showed all eight ids for a product whose surface is two.

    `data` is the upstream body and is never modified: both entries are
    synthesised from one template. `auto` keeps the capabilities this
    orchestrator actually offers and exists even when llama-swap is configured
    without it; `embedding-model` keeps only the capability it has. The upstream
    object for the embedder carried `owned_by: llama-swap`, a `meta.llamaswap`
    block, an `architecture` block and `capabilities.function_calling: true` with
    `supported_parameters: ["tools", "tool_choice"]` (measured on the board,
    8 Dec 2026) — the runtime named on the public wire, and a tool surface
    offered by a model that cannot call a tool.
    """
    out = dict(data) if isinstance(data, dict) else {}
    out["data"] = [
        {
            "id": "auto",
            "object": "model",
            "created": int(time.time()),
            "owned_by": "cheap-llm-stack",
            "name": "auto · orchestrator (tools + vision, routes per request)",
            "context_length": CONTEXT_LENGTH,
            "capabilities": {"function_calling": True, "vision": True, "embeddings": False},
            "supported_parameters": ["tools", "tool_choice", "parallel_tool_calls",
                                     "reasoning_budget_tokens", "max_tokens", "stream",
                                     "n"],
        },
        {
            "id": "embedding-model",
            "object": "model",
            "created": int(time.time()),
            "owned_by": "cheap-llm-stack",
            "name": "embedding-model · always online · 4096 tokens",
            "context_length": BUDGET.CTX.get("embedding-model", 4096),
            "capabilities": {"embeddings": True, "function_calling": False,
                             "vision": False},
            "supported_parameters": ["input", "encoding_format", "dimensions"],
        },
    ]
    return out


def bare_model(name: str) -> str:
    """Strip a proxy prefix from a model id: `cheap/auto` -> `auto`.

    A client configured with a connection prefix (`cheap`) sends the prefixed
    id to this router; only the suffix is a route or a llama-swap model. The
    suffix is resolved against the tables above, so an unknown id keeps its
    original text and still gets the upstream 404 -- a prefix must never turn a
    typo into a different model. Handles nested prefixes (`team/cheap/auto`)
    by taking the last segment, which is the only part that can be an id.
    """
    text = str(name or "")
    if "/" not in text:
        return text
    tail = text.rsplit("/", 1)[-1]
    low = tail.lower()
    if low in ROUTE_MODEL:
        return low
    if low in ("auto", "router", "orchestrator"):
        return low
    for model in MODEL_IDS:
        if low == model.lower():
            return model
    return text


# ---------------------------------------------------------- response headers ---
# The X-Route vocabulary: every value it may carry is a routing decision this
# router made, never a model id and never a string copied from the request.
# `chat`, `tool`, `rag`, `deep`, `extract`, `vision` and `embedding-model` are
# ops ids — a client header must not name them — and a client-supplied id can
# carry CRLF, which `send_header` writes as a second header. Both were measured
# on the board, 8 Dec 2026: `model: chat` answered `X-Route: chat`, `model: rag`
# `X-Route: rag`, a chat on `embedding-model` `X-Route: embedding-model`, and
# `model: "x\r\nX-Injected: yes"` returned `X-Injected: yes` in the response.
WIRE_ROUTES = frozenset(ROUTE_MODEL) | {"passthrough", "client"}

_HEADER_UNSAFE = re.compile(r"[^\x20-\x7e]")


def wire_route(route: str) -> str:
    """The value for X-Route: a route name, or `client` for a pinned id.

    An id this router does not recognise as a route is what a client asked for
    verbatim (a tier id for debugging, or a typo); it is not a routing decision,
    so the header says `client` and the journal keeps the details.
    """
    name = str(route or "")
    return name if name in WIRE_ROUTES else "client"


def header_safe(value, limit: int = 64) -> str:
    """One header value: printable ASCII only, bounded, no CR/LF.

    `http.server.send_header` writes the value as-is, so a CRLF in anything that
    carries client text (a model id, a classifier label) would start a new
    header; a non-Latin-1 byte would raise after the model already answered.
    Both are impossible past this function.
    """
    return _HEADER_UNSAFE.sub(" ", str(value))[:limit].strip()


# --------------------------------------------------------------- prototypes ---
# One short utterance per intent, in English and Italian (this stack is used in
# Italian). They are embedded once at startup with the always-on embedding model.
# One short utterance per intent, in English and in Italian (this stack is used
# in Italian). They are embedded once at startup with the always-on embedding
# model, so they are examples of what a user writes, not instructions to a model:
# they live in tables.json with the rest of the domain data.
PROTOTYPES = TABLES.PROTOTYPES

# ---------------------------------------------------------------- rule hints ---
# An actual snippet or crash in the message, not the *name* of a technology. The
# difference matters: "riassumi in 5 punti i vantaggi di Rust rispetto a Go" is 10
# words and used to hit this rule through the word "rust", land on the (then) 0.6B
# and come back with three shallow lines. Technology vocabulary lives in TECH_RE and
# now only guards the fast tier; a shortcut to it needs code you can point at.
CODE_RE = re.compile(
    r"```|~~|\bdef\s+\w+\s*\(|\bclass\s+\w+|\bfunction\s+\w+\(|\bimport\s+\w+|#include"
    r"|\bTraceback \(most recent call last\)|\b\w+Error:|\bsegfault\b|\bnull pointer\b"
    r"|\bSELECT\b.+?\bFROM\b|\bCREATE TABLE\b",
    re.IGNORECASE,
)
REASON_RE = re.compile(
    r"\b(prove|derive|step[ -]by[ -]step|trade-?offs?|architect(ure|ural)|root cause"
    r"|algorithm|complexity|optimi[sz]e|refactor|benchmark|dimostra|dimostrazione"
    r"|passo[ -]per[ -]passo|passo passo|architettura|complessità|ottimizza|rifattorizza"
    r"|causa (radice|del problema))\b",
    re.IGNORECASE,
)
TRANSLATE_RE = re.compile(r"\b(translate|traduci|traduzione|in inglese|in italiano)\b", re.IGNORECASE)
SUMMARY_RE = re.compile(r"\b(summar(y|ize|ise)|tl;?dr|riassum(i|ere|to)|sintesi)\b", re.IGNORECASE)
EXTRACT_RE = re.compile(r"\b(estrai|estrarre|extract|in json|json con|schema|campi)\b", re.IGNORECASE)
# "JSON" in a request is an output format far more often than an extraction task:
# "rispondi solo con un oggetto JSON con le chiavi capitale e paese per l'Italia"
# is a closed-book question that wants a JSON answer. The 350M extractor has no
# world knowledge, so routing it there is a wrong answer, not a slower one —
# measured on the board, 7 Dec 2026: that prompt came back
# {"lingua": "Italiano", "periodo": "Renaissance", "contesto": ...} in 42 s
# (cold load of `extract` included), while `chat`/`rag` answered
# {"capitale": "Roma", "paese": "Italia"} in 10-14 s. The extractor is used only
# when the turn carries the text to extract from: a long last user message, or a
# phrase that points at one.
EXTRACT_SOURCE_RE = re.compile(
    r"\b(questo testo|dal testo|dai dati|seguente|qui sotto|sotto riportat\w*"
    r"|this text|from the text|following text|below|given text|dataset)\b",
    re.IGNORECASE,
)
EXTRACT_SOURCE_CHARS = 400
OCR_RE = re.compile(
    r"\b(ocr|screenshot|receipt|invoice|scanned|scan\b|table|spreadsheet|csv|form\b|document"
    r"|scontrino|ricevuta|fattura|tabella|foglio|modulo|documento"
    # reading text *out of* a picture is the document model's job even when the
    # sentence never names a document: "trascrivi il testo, riga per riga" used
    # to fall through to the conversational VLM, which then had to be swapped
    # for the OCR one on the very next turn (~100 s of microSD load each way).
    r"|trascriv\w*|transcri\w*|estrai il testo|extract text|leggi il testo|read the text)\b",
    re.IGNORECASE,
)
SHORT_HINT_RE = re.compile(
    r"^(what|who|when|where|which|how much|how many|define|convert|translate|capital of"
    r"|che|chi|quando|dove|quanto|quanti|qual|quale|quali|definisci|converti)\b",
    re.IGNORECASE,
)
# Greetings, thanks, "are you there": the only requests where the fast tier is
# unambiguously good enough. Kept narrow on purpose — small talk is cheap only if it
# stays small.
CHITCHAT_RE = re.compile(
    r"^\W*(ciao|salve|hey|hi|hello|buongiorno|buonasera|grazie|thanks|thank you|ok|okay"
    r"|sei (li|connesso)|ci sei|come stai|how are you|che ore|what time)\b",
    re.IGNORECASE,
)
# Asking the model to *produce* or *change* code is never a fast-tier job, however
# short the sentence: "scrivi una funzione python ..." is 9 words and used to land
# on the 0.6B, where it came back as broken docstring prose.
GENERATE_RE = re.compile(
    r"\b(write|create|implement|generate|refactor|fix|add|rewrite|convert .* (to|into)"
    r"|scrivi|crea|implementa|genera|rifattorizza|correggi|aggiungi|riscrivi|sistema)\b",
    re.IGNORECASE,
)
# Anything that asks for an explanation, a comparison or a why/how does NOT belong on
# the fast tier: the (then) 0.6B answered "Un MoE (Moyen d'Équipe)" — 2 s of
# latency saved are not worth a hallucinated acronym.
EXPLAIN_RE = re.compile(
    r"\b(explain|describe|summar|compare|difference|why|how (does|do|is|are)|tell me about"
    r"|spiega|spiegami|descrivi|riassum|confronta|differenza|perch[eé]|come (funziona|si)\b)"
    r"|\bcos'?\s?[eè] (un|una|il|la|lo|i|gli|le|l')\b|\bche cos'?[eè]\b|\bwhat(?:'s| is) a\b",
    re.IGNORECASE,
)
# Vocabulary that turns even a 5-word question into a job for the MoE: a 0.6B-tier
# model invents acronyms when asked about anything technical ("MoE = Model of
# Explanation").
TECH_RE = re.compile(
    r"\b(moe|llm|model of experts|mixture of experts|transformer|attention|embedding|token"
    r"|quantizzazion\w*|quantization|gguf|lora|qlora|kv[- ]cache|context window|thread|mmap"
    r"|npu|gpu|cpu|ram|vram|swap|zram|docker|kubernetes|systemd|api|http|tls|vpn|ssh|dns"
    r"|regex|sql|git|python|rust|golang|javascript|typescript|kernel|filesystem)\b",
    re.IGNORECASE,
)
# Questions that need stored world knowledge, not a one-liner. "Chi ha scritto la
# Divina Commedia e in che anno è ambientata?" is 11 words and starts with "chi",
# so it matched the trivial rule and the (then) 0.6B answered "periodo 1301-1310".
FACTUAL_RE = re.compile(
    r"\b(chi ha (scritto|detto|fatto|inventato|creato|dipinto|composto)"
    r"|in che (anno|secolo|periodo|epoca)"
    r"|quando (è|e) (uscito|nato|morto|ambientat|avvenut)"
    r"|dove (è|e) (nato|ambientat|situat)"
    r"|who (wrote|invented|discovered|painted|composed)"
    r"|when was .{0,40}(born|released|published))",
    re.IGNORECASE,
)
# A capitalised word that is not the first token is a name, a place or a title: the
# request is about an entity, so the tier that has room for facts answers it.
WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
# A model code as a shop writes it: one to four letters, two to four digits, then
# anything alphanumeric ("RC80V9AV2W", "WQG233D40", "DV80TA020AT", "WM2000B").
# Not CODE_RE: that one answers "does this message contain code", and a dryer
# model number is not code — it stole the code route from the reasoning tier.
MODEL_CODE_RE = re.compile(r"\b[A-Z]{1,4}\d{2,4}[A-Z0-9-]*\b")


def has_proper_noun(text: str) -> bool:
    if any(w[0].isupper() and len(w) > 2 for w in WORD_RE.findall(text)[1:]):
        return True
    # A product or model code is a name too, and every part of it is too short to
    # be a proper noun by length: "quanto costa l'asciugatrice LG RC80V9AV2W?"
    # matched the trivial rule and the chat model invented "15.000-20.000 €".
    return bool(MODEL_CODE_RE.search(text))


def log(msg: str) -> None:
    sys.stderr.write("%s llm-router %s\n" % (time.strftime("%Y-%m-%dT%H:%M:%S"), msg))
    sys.stderr.flush()


# ------------------------------------------------------------- synth trace ---
# The synthesis turn is the one place where the wall clock is worth explaining:
# prefill (reading the ledger), decode (writing the answer), verification
# (embeddings, one per claim) and the optional rewrite run in series, and "it
# took 300 s" says nothing about which of the four to fix. llama.cpp already
# reports the split in the response `timings` block, so the router only reads it:
# a timer around the socket would charge llama-swap's queueing to generation.
SYNTH_TRACE = os.environ.get("ROUTER_SYNTH_TRACE", "1") == "1"


def upstream_timings(data: bytes) -> dict:
    """The generation split llama.cpp reports, or {} when the body is not JSON."""
    try:
        timings = json.loads(data or b"{}").get("timings") or {}
    except Exception:
        return {}
    out = {}
    for key, name in (("prompt_n", "prefill_n"), ("prompt_ms", "prefill_ms"),
                      ("predicted_n", "decode_n"), ("predicted_ms", "decode_ms"),
                      ("draft_n", "draft_n"),
                      ("draft_n_accepted", "draft_accepted")):
        value = timings.get(key)
        if isinstance(value, (int, float)):
            out[name] = value
    return out


def machine_state() -> str:
    """`cpu=1.80GHz temp=57C` - the two numbers that explain a slow turn.

    Measured on the board, 9 Dec 2026: one synth turn decoded at 1.3 tok/s where
    the same prompt had decoded at 3.2 twenty minutes earlier, and nothing in the
    log said whether the model was the cause or the SoC had clocked down. Two
    sysfs reads cost nothing; the alternative is guessing.
    """
    freq = temp = 0.0
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq") as fh:
            freq = int(fh.read().strip()) / 1e6
    except Exception:
        pass
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as fh:
            temp = int(fh.read().strip()) / 1000.0
    except Exception:
        pass
    return "cpu=%.2fGHz temp=%dC" % (freq, temp)


def synth_trace(model: str, timings: dict, wall_ms: float, extra, trace: dict) -> str:
    """One greppable line: `synth trace: prompt=.. prefill=.. decode=..`."""
    parts = ["route=synth model=%s wall=%.1fs" % (model, wall_ms / 1000.0)]
    if timings.get("prefill_n"):
        parts.append("prompt=%d tok" % timings["prefill_n"])
        if timings.get("prefill_ms"):
            parts.append("prefill=%.1fs (%.1f tok/s)"
                         % (timings["prefill_ms"] / 1000.0,
                            timings["prefill_n"] * 1000.0 / timings["prefill_ms"]))
    if timings.get("decode_n"):
        parts.append("decode=%d tok" % timings["decode_n"])
        if timings.get("decode_ms"):
            parts.append("(%.1f tok/s)" % (timings["decode_n"] * 1000.0
                                           / timings["decode_ms"]))
    if timings.get("draft_accepted") is not None and timings.get("draft_n"):
        parts.append("draft=%d/%d" % (timings["draft_accepted"], timings["draft_n"]))
    if trace.get("verify_ms") is not None:
        parts.append("verify=%.1fs" % (trace["verify_ms"] / 1000.0))
    if trace.get("repair_ms"):
        parts.append("rewrite=%.1fs" % (trace["repair_ms"] / 1000.0))
    parts.append("evidence=%s" % trace.get("evidence", "-"))
    parts.append("calls=%s" % trace.get("calls", "-"))
    parts.append("verify=%s" % (extra or {}).get("X-Verify", "-"))
    parts.append("claims=%s" % (extra or {}).get("X-Verify-Claims", "-"))
    parts.append(machine_state())
    return "synth trace: " + " ".join(parts)


# ------------------------------------------------------------------ upstream ---
def upstream_json(path: str, payload: dict | None = None, timeout: float = 120.0) -> dict:
    url = "http://%s:%d%s" % (UPSTREAM_HOST, UPSTREAM_PORT, path)
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, method="POST" if data else "GET")
    if data:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def upstream_ok(path: str = "/health", timeout: float = 5.0) -> bool:
    """True when llama-swap answers 2xx. It replies with the plain text "OK",
    not JSON, so this must not try to parse a body."""
    url = "http://%s:%d%s" % (UPSTREAM_HOST, UPSTREAM_PORT, path)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


# How long the count may wait on llama-swap's tokenizer. Ten seconds is right
# for a model that is already loaded (it answers in milliseconds) and wrong for
# one that is not, because llama-swap loads a tier on *any* request it proxies,
# `/upstream/<id>/tokenize` included: the call that was supposed to measure the
# body aborts while the load it just started is still running. Measured on the
# board, 16 Dec 2026, on the first image turn of a session: the router logged
# `POST /upstream/vision/tokenize 499 26.8 s` — client closed, i.e. this timeout
# — while the load it had triggered ran 17:47:28 -> 17:47:54 (26 s), so the fit
# fell back to the 3.5-chars-per-token estimate on exactly the turn the window
# count exists for. The same call once the tier was up answered `200`, 28
# tokens, in 1.1 ms. The load is paid either way (the turn needs the tier), so
# waiting for it costs the client nothing and buys the measurement back.
TOKENIZE_TIMEOUT = float(os.environ.get("ROUTER_TOKENIZE_TIMEOUT", "10"))
TOKENIZE_COLD_TIMEOUT = float(os.environ.get("ROUTER_TOKENIZE_COLD_TIMEOUT", "90"))


def upstream_ready(model: str) -> bool | None:
    """Is `model` loaded in llama-swap right now? None when it cannot be read.

    llama-swap's `/running` is local, answers in under a millisecond and is the
    only way to tell a tier that will count a body in 1 ms from one that will
    spend the next half minute reading it off the microSD. Unknown (an upstream
    that cannot be read at all) is not cold: waiting 90 s on a broken upstream
    would be worse than today's behaviour.
    """
    try:
        out = upstream_json("/running", timeout=3.0)
    except Exception:
        return None
    running = out.get("running")
    if not isinstance(running, list):
        return None                     # not the shape we know: do not guess
    for item in running:
        if isinstance(item, dict) and item.get("model") == model:
            return str(item.get("state") or "").strip().lower() == "ready"
    return False


def token_count(model: str, text: str) -> int | None:
    """llama.cpp's own count for one text, None when it cannot be had. Cheap on
    a resident model (milliseconds), and it is the only number that settles a
    boundary case — the estimator in budget.py is a 3.5-chars-per-token guess."""
    timeout = TOKENIZE_TIMEOUT
    if upstream_ready(model) is False:
        timeout = TOKENIZE_COLD_TIMEOUT
        log("tokenize: %s is cold, the count waits up to %.0fs for its load"
            % (model, timeout))
    try:
        out = upstream_json("/upstream/%s/tokenize" % model,
                            {"content": text}, timeout=timeout)
        return len(out.get("tokens") or []) or None
    except Exception:
        return None


def tokenizer_cap(raw: bytes, model: str) -> int | None:
    """A budget target the model's tokenizer agrees with, or None.

    Only the window-limited tiers reach here, i.e. the ones where `target_for`
    is the window itself (`deep`, `vision`, `extract`): on `chat`, `tool` and
    `rag` the 4 k latency cap sits far below 16 k, so the estimate's error
    cannot overflow. On a 4 k window it can, and did: a 44 157-char paste,
    classed as extraction, was fitted to 3 703 estimated tokens for `extract`
    and reached llama.cpp as 4 592 (board, 7 Dec 2026) — dense Italian is
    ~2.9 chars/token, not 3.5, and `400 exceed_context_size_error` went back
    to the client. The estimate is a guess; the tokenizer is not.

    The measured count is taken on the body about to be fitted (its text plus
    the schemas), so one fit with the corrected target replaces the guesswork
    and still marks the cut. A failed count (None) leaves today's behaviour.
    """
    try:
        body = json.loads(raw or b"{}")
        ctx = BUDGET.CTX.get(model, BUDGET.CONTEXT_DEFAULT)
        target = BUDGET.target_for(body, ctx, model)
        if target < BUDGET.window_target(body, ctx):
            return None                   # the latency cap binds, not the window
        measured = token_count(model, BUDGET.wire_text(body))
        if not measured:
            return None
        estimated = BUDGET.estimate(body)
        tighter = BUDGET.correct_target(target, estimated, measured)
        if tighter < target:
            log("budget: %s tokenizer counts %d tokens where the estimator saw %d "
                "(target %d -> %d)" % (model, measured, estimated, target, tighter))
            return tighter
    except Exception as exc:
        log("budget: measured target skipped (%s)" % exc)
    return None


# The tool surface re-embeds the same schemas on every turn: the ~31 MCP
# blurbs are ~15 k chars of prompt and the embedding model prefills this board
# at ~28 tok/s on one long text, so the selector paid ~22 s per tool turn
# (measured 7 Dec 2026) to recompute vectors it had already built on the reply
# before. An exact-text cache at this chokepoint makes the next turn pay only
# for the question (nothing at all on a regenerate), covers the routing
# prototypes and the classifier the same way, and never changes a vector:
# embeddings are deterministic and the model is resident for the process
# lifetime. Set ROUTER_EMBED_CACHE=0 to disable it.
EMBED_CACHE_MAX = int(os.environ.get("ROUTER_EMBED_CACHE", "512"))
_embed_cache: dict[str, list[float]] = {}
_embed_lock = threading.Lock()

# One embedder, one lane. llama-swap answers a second request while the first is
# in flight with 429 `concurrency_limit` (measured on the board, 8 Dec 2026:
# 193 µs, {"code": "concurrency_limit"}), and llama-server serialises embedding
# requests even with `--parallel 2` (measured: three 2-token inputs sent during
# one 3 200-token input all returned 200 after 258 s, not before it). So a
# client indexing job and a router measurement cannot overlap — but a 429 is
# instant, and the bulk request that caused it usually ends in seconds: a short
# bounded retry turns the common collision into a success instead of a lexical
# tool ranking and an `X-Verify: unavailable`.
EMBED_BUSY_DELAYS = (0.3, 0.9)

# The other half of the trade-off is the wait: when the measurement does get
# through the gate, it sits behind whatever the lane is doing. The deadline is
# therefore tied to what this lane has measured — 18 838 chars of schema blurbs
# prefill in 35.2 s (board, 8 Dec 2026), i.e. ~535 chars/s — instead of a flat
# 60 s that a starved turn paid in full before falling back anyway.
EMBED_CHARS_PER_SEC = 400.0
EMBED_DEADLINE_MIN = 12.0
EMBED_DEADLINE_MAX = 90.0


def embed_deadline(chars: int) -> float:
    """Seconds an embedding of `chars` characters is allowed to take."""
    return max(EMBED_DEADLINE_MIN,
               min(EMBED_DEADLINE_MAX, chars / EMBED_CHARS_PER_SEC))


def clear_embed_cache() -> None:
    """Drop the memoised vectors (tests; never needed by the running router)."""
    with _embed_lock:
        _embed_cache.clear()


def embed(texts: list[str], use_cache: bool = True,
          timeout: float | None = None) -> list[list[float]]:
    """Vectors for `texts`, memoised unless `use_cache` is False.

    `timeout` overrides the measurement deadline (`embed_deadline`). The warm
    loop passes its own: loading a model is not a measurement, and a 12 s bound
    timed out the very load it was asking for (measured on the board, 8 Dec 2026:
    `warm embedding-model failed after 12.0s: timed out` on a restart while a
    client held the lane).

    `use_cache=False` is what the warm loop needs: a llama-swap restart evicts
    every model, and "warm" is already in the cache from the previous warm-up,
    so the cached path answered without ever touching the server. Measured on
    the board, 8 Dec 2026: after `systemctl restart llama-swap` the router
    logged `warm embedding-model in 0.0s` while `/running` listed only the four
    text tiers, and the first real embedding request paid 4.95 s of model load.
    """
    window = BUDGET.CTX.get("embedding-model", BUDGET.CONTEXT_DEFAULT)
    target = window - BUDGET.SAFETY
    fitted = []
    cut = 0
    for t in texts:
        f, c = BUDGET.fit_text(t)
        if c:
            n = token_count("embedding-model", f)
            if n:
                f, c2 = BUDGET.refit(f, n, target)
                c += c2
        cut += c
        fitted.append(f)
    if cut:
        log("embed: %d char(s) fitted to the %d-token window (%d text(s))"
            % (cut, window, len(texts)))
    unique = list(dict.fromkeys(fitted))
    if use_cache:
        with _embed_lock:
            vectors = {t: _embed_cache[t] for t in unique if t in _embed_cache}
    else:
        vectors = {}
    missing = [t for t in unique if t not in vectors]
    if missing:
        payload = {"model": "embedding-model", "input": missing,
                   "encoding_format": "float"}
        deadline = timeout or embed_deadline(sum(len(t) for t in missing))
        attempt = 0
        while True:
            try:
                out = upstream_json("/v1/embeddings", payload, timeout=deadline)
                break
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 503) or attempt >= len(EMBED_BUSY_DELAYS):
                    raise
                delay = EMBED_BUSY_DELAYS[attempt]
                attempt += 1
                log("embed: upstream busy (HTTP %d), retry %d in %.1fs"
                    % (exc.code, attempt, delay))
                time.sleep(delay)
        got = [d["embedding"] for d in out["data"]]
        if len(got) != len(missing):
            # Never pair a vector with the wrong text: the caller treats this as
            # a failed measurement (lexical fallback), not as a result.
            raise RuntimeError("embedding model returned %d vector(s) for %d input(s)"
                               % (len(got), len(missing)))
        vectors.update(zip(missing, got))
        if use_cache and EMBED_CACHE_MAX > 0:
            with _embed_lock:
                for t in missing:
                    _embed_cache[t] = vectors[t]
                while len(_embed_cache) > EMBED_CACHE_MAX:
                    _embed_cache.pop(next(iter(_embed_cache)))
    if len(unique) > len(missing):
        log("embed: %d/%d text(s) from cache" % (len(unique) - len(missing), len(unique)))
    return [vectors[t] for t in fitted]


def fit_embedding_input(value):
    """Fit an OpenAI `/v1/embeddings` `input` to the embedding model's window.

    The router's own `embed()` calls were fitted on 2 Dec 2026; the route this
    router *exposes* was not. Measured on the board, 4 Dec 2026: a client posting
    one 24 002-token passage got

        HTTP 400 {"message": "request (24002 tokens) exceeds the available
                  context size (4096 tokens)", "type": "exceed_context_size_error"}

    i.e. the body reached the wire bigger than the window the server has, which
    is exactly what a chat body may never do. llama.cpp applies n_ctx to each
    input sequence, not to the batch (measured the same day: 1 500 inputs,
    4 500 tokens total, 200 OK), so the bound is per input — the OpenAI contract
    says the same.

    Strings are cut and marked by `budget.fit_text` (the module that owns the
    bound) and, when that estimate cut them, re-cut against llama.cpp's own count
    (`budget.refit`: dense European text runs ~3.1 chars/token, not 3.5). The
    token-id arrays the OpenAI schema also allows are truncated to the window.
    Returns `(fitted, characters_cut)`; a cut is marked in the text and logged by
    the caller, never silent.
    """
    window = BUDGET.CTX.get("embedding-model", BUDGET.CONTEXT_DEFAULT)
    target = max(1, window - BUDGET.SAFETY)

    def one(text: str) -> tuple[str, int]:
        fitted, cut = BUDGET.fit_text(text)
        if cut:
            n = token_count("embedding-model", fitted)
            if n:
                fitted, more = BUDGET.refit(fitted, n, target)
                cut += more
        return fitted, cut

    if isinstance(value, str):
        return one(value)
    if isinstance(value, list):
        if all(isinstance(v, str) for v in value):
            out, cut = [], 0
            for v in value:
                fitted, c = one(v)
                out.append(fitted)
                cut += c
            return out, cut
        if value and all(isinstance(v, int) and not isinstance(v, bool) for v in value):
            kept = value[:target]
            return kept, len(value) - len(kept)
        if value and all(isinstance(v, list) for v in value):
            out, cut = [], 0
            for v in value:
                kept = v[:target]
                cut += len(v) - len(kept)
                out.append(kept)
            return out, cut
    return value, 0


def shape_embeddings(data: bytes, dimensions=None, encoding_format="float") -> bytes:
    """Honour `dimensions` on the public embedding route (Matryoshka truncation).

    Qwen3-Embedding-0.6B is trained for Matryoshka representation learning: a
    prefix of its 1024-dim vector, renormalised, *is* the model's own smaller
    embedding (the card documents every size from 32 up). llama.cpp ignores the
    OpenAI `dimensions` field, so before this the route answered 1024 floats to
    a client that asked for 256 — a silent shape mismatch in every index column
    or DB vector width that sized itself on the request (measured on the board,
    8 Dec 2026: `dimensions: 8` -> 1024). A request that asks for more than the
    model produces is a client error, not a padded vector: it raises, and the
    caller answers 400 before a byte goes out.

    The body is only rewritten when something has to change: a request without
    `dimensions` (or one that names the model's own size) is returned as the
    exact bytes the upstream wrote. Base64 input is decoded, truncated and
    re-encoded, so `encoding_format: base64` keeps working with `dimensions`.
    """
    try:
        payload = json.loads(data or b"{}")
    except Exception:
        return data
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not rows:
        return data
    want = None
    if isinstance(dimensions, int) and not isinstance(dimensions, bool) and dimensions > 0:
        want = dimensions
    fmt = "base64" if str(encoding_format or "").strip().lower() == "base64" else "float"
    changed = False
    for row in rows:
        if not isinstance(row, dict):
            continue
        vec = row.get("embedding")
        encoded = isinstance(vec, str)
        if encoded:
            try:
                raw = base64.b64decode(vec)
                vec = list(struct.unpack("<%df" % (len(raw) // 4), raw))
            except Exception:
                continue
        if not isinstance(vec, list) or not vec:
            continue
        shrunk = False
        if want is not None:
            if want > len(vec):
                raise ValueError(
                    "dimensions %d is larger than the %d dimensions this embedding "
                    "model produces" % (want, len(vec)))
            if want < len(vec):
                # Matryoshka: keep the leading prefix and restore unit length.
                vec = vec[:want]
                norm = math.sqrt(sum(x * x for x in vec)) or 1.0
                vec = [x / norm for x in vec]
                shrunk = True
        if fmt == "base64":
            if shrunk or not encoded:
                row["embedding"] = base64.b64encode(
                    struct.pack("<%df" % len(vec), *vec)).decode()
                changed = True
        elif encoded or shrunk:
            row["embedding"] = vec
            changed = True
    return json.dumps(payload).encode() if changed else data


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb + 1e-12)


# ------------------------------------------------------------------ warming ---
# The resident set is warmed here, not by llama-swap's preload hook, and the hook
# is deliberately absent from config.yaml.
#
# llama-swap implements hooks.on_startup.preload as a synthetic `GET /` routed to
# the model, and the status of that GET is what it calls success (upstream:
# internal/server/api.go, startPreload). llama.cpp built with
# -DLLAMA_USE_PREBUILT_UI=OFF (our build; the option fetches a UI bundle from a
# Hugging Face bucket at build time) registers no `/` route, so
# every preload logged
#     [ERROR] failed to preload model <id>: status 404
# while the model loaded fine. Verified on this board against a stub upstream:
# health passes, then GET / answers 404 and the preload is declared failed. A
# permanent false alarm in the only monitor this box has is worse than the
# silence it replaces, and a preload hook cannot do the two jobs that matter:
#   * it runs only when llama-swap itself starts. The weekly rebuild restarts
#     llama-swap, so the first request after an update paid the model load: measured
#     93 s for the first tool case of the battery against 17 s for the rest.
#   * `GET /` warms nothing but the process. A 1-token completion also warms the
#     prompt cache and the KV slots, which is what makes a tools+system prefix
#     cost 4-6 s warm instead of 43 s cold.
WARM_ENABLED = os.environ.get("ROUTER_WARM", "1") == "1"
# The interval only bounds how long after a llama-swap restart the warm-up starts;
# between restarts the loop costs one /proc scan and one HTTP GET.
WARM_POLL_SEC = int(os.environ.get("ROUTER_WARM_POLL", "20"))
# Order matters: the embedding model is what Prototypes.build is waiting for, and
# the 4B is the slowest core load (2.7 GB of weights plus a 16 k KV cache), so it
# goes last and never blocks the front door.
#
# These are llama-swap *ids*, not routes: `rag` and `extract` are route names that
# resolve to `tool`, and warming them asked for ids the config no longer serves.
# Measured on the board, 16 Dec 2026: every router restart logged `warn: warm rag
# failed after 0.0s: HTTP Error 404` and the same for `extract`, two permanent
# false alarms left by the 9 Dec two-tier rewrite. `vision` is deliberately absent:
# it shares `heavy` with `chat` and warming it would evict the 2B at boot.
WARM_MODELS = ("embedding-model", "chat", "tool")
# A cold model read from microSD is minutes; a warm one is seconds.
WARM_TIMEOUT = float(os.environ.get("ROUTER_WARM_TIMEOUT", "900"))


def warm_model(model: str) -> bool:
    """One-token request that makes llama-swap load `model` and keeps its caches
    hot. reasoning_budget_tokens=0 because the reply is thrown away and the
    cheapest generation is the right one; the budget-0 thinking leak into
    `content` is not read by anyone here."""
    t0 = time.time()
    try:
        if model.startswith("embedding"):
            # Never through the cache: "warm" is memoised from the previous
            # warm-up, so the cached path answers with the model still unloaded
            # and the first real request pays the load (see embed()). The
            # timeout is the load budget, not a measurement deadline.
            embed(["warm"], use_cache=False, timeout=WARM_TIMEOUT)
        else:
            upstream_json("/v1/chat/completions",
                          {"model": model,
                           "messages": [{"role": "user", "content": "ok"}],
                           "max_tokens": 1, "temperature": 0.0, "stream": False,
                           "reasoning_budget_tokens": 0},
                          timeout=WARM_TIMEOUT)
        log("warm %s in %.1fs" % (model, time.time() - t0))
        return True
    except Exception as exc:
        # Deliberately not fatal: an unwarm model is slow, not broken, and the
        # next request loads it anyway.
        log("warn: warm %s failed after %.1fs: %s" % (model, time.time() - t0, exc))
        return False


def llama_swap_identity() -> tuple[int, int] | None:
    """(pid, start time) of the running llama-swap, or None when it is not running.

    /proc/<pid>/stat field 22 is the process start time in clock ticks since boot,
    so the pair changes whenever the service is replaced. The identity is *read*
    from /proc rather than polled over HTTP because a `systemctl restart` is over
    in 1-2 s: a liveness poll every 20 s misses the down window entirely and the
    warm-up silently never runs (measured — the first version of this loop watched
    /health and logged nothing across a real restart). Scanning /proc also avoids
    a `systemctl show` subprocess and any dependency on the unit name.
    """
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open("/proc/%s/comm" % entry) as fh:
                if fh.read().strip() != "llama-swap":
                    continue
            with open("/proc/%s/stat" % entry) as fh:
                # "pid (comm) state ppid ..." — the comm field can contain spaces
                # and parentheses, so split on the last ") ".
                tail = fh.read().rsplit(") ", 1)[1].split()
            return int(entry), int(tail[19])      # field 22 == starttime
        except (FileNotFoundError, PermissionError, ProcessLookupError,
                IndexError, ValueError, OSError):
            continue
    return None


def warm_loop() -> None:
    """Warm the resident set at boot and again every time the llama-swap process
    is replaced — a restart evicts every model, and that is the case a preload
    hook cannot cover: the weekly rebuild restarts llama-swap, and the update
    gate's first tool case measured the model load (93 s) instead of the build
    (17 s)."""
    seen = None
    while True:
        ident = llama_swap_identity()
        if ident is None:
            seen = None                    # llama-swap is gone; warm when it is back
        elif ident != seen:
            if upstream_ok(timeout=3.0):
                log("warming the resident set (%s)"
                    % ("boot" if seen is None else "llama-swap pid %d" % ident[0]))
                seen = ident
                for model in WARM_MODELS:
                    warm_model(model)
            # not answering yet: leave `seen` alone and try again next poll
        time.sleep(WARM_POLL_SEC)


class Prototypes:
    """Prototype vectors, built once the embedding model is answering."""

    def __init__(self) -> None:
        self.vectors: dict[str, list[tuple[str, list[float]]]] = {}
        self.ready = threading.Event()

    def build(self) -> None:
        texts, index = [], []
        for route, samples in PROTOTYPES.items():
            for s in samples:
                texts.append(s)
                index.append(route)
        for attempt in range(1, 121):
            try:
                vecs = embed(texts)
                built: dict[str, list[tuple[str, list[float]]]] = {}
                for route, text, vec in zip(index, texts, vecs):
                    built.setdefault(route, []).append((text, vec))
                self.vectors = built
                self.ready.set()
                log("prototypes ready (%d utterances, %d routes)" % (len(texts), len(built)))
                return
            except Exception as exc:  # embedding model still loading
                if attempt in (1, 6, 20, 60):
                    log("waiting for embedding-model (%s): %s" % (attempt, exc))
                time.sleep(5)
        log("ERROR: could not build prototypes; falling back to rules only")

    def best_route(self, text: str) -> tuple[str | None, float, float]:
        if not self.ready.is_set() or not text.strip():
            return None, 0.0, 0.0
        try:
            (vec,) = embed([text[:2000]])
        except Exception as exc:
            log("embedding lookup failed: %s" % exc)
            return None, 0.0, 0.0
        scored = []
        for route, samples in self.vectors.items():
            scored.append((max(cosine(vec, v) for _, v in samples), route))
        scored.sort(reverse=True)
        if not scored:
            return None, 0.0, 0.0
        best = scored[0][0]
        margin = best - (scored[1][0] if len(scored) > 1 else 0.0)
        return scored[0][1], best, margin


PROTO = Prototypes()

# ------------------------------------------------------------------ sessions ---
_sticky: dict[str, tuple[str, float]] = {}
_sticky_lock = threading.Lock()
_stats: dict[str, int] = {}
_stats_lock = threading.Lock()


def sticky_get(key: str) -> str | None:
    now = time.time()
    with _sticky_lock:
        item = _sticky.get(key)
        if item and now - item[1] < STICKY_TTL:
            return item[0]
        _sticky.pop(key, None)
    return None


def sticky_put(key: str, route: str) -> None:
    with _sticky_lock:
        if len(_sticky) > MAX_STICKY:
            oldest = sorted(_sticky.items(), key=lambda kv: kv[1][1])[: len(_sticky) // 4]
            for k, _ in oldest:
                _sticky.pop(k, None)
        _sticky[key] = (route, time.time())


def sticky_drop(key: str) -> None:
    with _sticky_lock:
        _sticky.pop(key, None)


def route_available(route: str) -> bool:
    """Is this route reachable with the current configuration?

    A sticky entry can outlive the configuration it was made under: a session
    parked on `deep` while ROUTER_DEEP_TIER was 1 kept answering from the 4B
    after the flag was turned off (the route is still in ROUTE_MODEL), i.e. 3.4
    tok/s for every later turn of that chat. Unavailable routes are dropped
    here instead of being trusted from the table.
    """
    if route not in ROUTE_MODEL:
        return False
    if route == "deep" and not DEEP_ENABLED:
        return False
    return True


def bump(route: str) -> None:
    with _stats_lock:
        _stats[route] = _stats.get(route, 0) + 1


# Sessions that have already been on the quality tier at least once. Kept apart from
# _sticky because it outlives it: the sticky entry expires after STICKY_TTL (30 min),
# and without this memory a long chat could escalate, fall back, escalate again --
# two model swaps per turn pair, 100 s each on this board.
_deep_seen: dict[str, float] = {}
_deep_seen_lock = threading.Lock()


def deep_seen(key: str) -> bool:
    now = time.time()
    with _deep_seen_lock:
        stamp = _deep_seen.get(key)
        if stamp is not None and now - stamp < DEEP_SEEN_TTL:
            return True
        _deep_seen.pop(key, None)
    return False


def deep_mark(key: str) -> None:
    with _deep_seen_lock:
        if len(_deep_seen) > MAX_STICKY:
            oldest = sorted(_deep_seen.items(), key=lambda kv: kv[1])[: len(_deep_seen) // 4]
            for k, _ in oldest:
                _deep_seen.pop(k, None)
        _deep_seen[key] = time.time()


# --------------------------------------------------------------- language -----
# Small models drift between languages: the 0.6B tier asked "grazie, sei gentile"
# in Italian answered in Spanish. One short system line fixes it, ~20 prompt tokens.
LANG_HINT = "Answer in the user's language. Be brief and concrete."


def keep_language(body: dict) -> dict:
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return body
    if any(isinstance(m, dict) and m.get("role") == "system" for m in msgs):
        return body
    body["messages"] = [{"role": "system", "content": LANG_HINT}] + msgs
    return body


def with_clock_context(body: dict, question: str) -> dict:
    """Give a relative-time turn the board's date, once.

    "Cosa è successo oggi?" is not a calendar question (that is answered directly
    by `clock.answer`), but its answer still depends on which day "today" is.
    The line is a system message, prepended so the small templates see it before
    the user turn; it is idempotent, because a retry must not stack two dates.
    """
    if not CLOCK.ENABLED or not CLOCK.is_time_question(question):
        return body
    msgs = list(body.get("messages") or [])
    line = CLOCK.context_line()
    if msgs and isinstance(msgs[0], dict) and msgs[0].get("role") == "system":
        # A second system message is not allowed by this template: it raises
        # "System message must be at the beginning" and the client gets a 500.
        # Measured on the board, 9 Dec 2026: `route=fast` prepends LANG_HINT,
        # then "Riscrivi in modo più formale: ci vediamo domani, ok?" is a time
        # question ("domani") and the date line became system message number two.
        # One system turn, extended, is the only shape the template accepts.
        content = str(msgs[0].get("content") or "")
        if content.startswith("Current date:") or line in content:
            return body
        msgs[0] = dict(msgs[0], content=(content.rstrip() + "\n" + line).strip())
        body["messages"] = msgs
        return body
    body["messages"] = [{"role": "system", "content": line}] + msgs
    return body


# --------------------------------------------------------- structured output ---
# llama.cpp does not implement `response_format`: the field is forwarded and
# ignored. Measured through Open WebUI on the board, 6 Dec 2026, on a
# `{"type": "json_object"}` request for `{"capitale", "paese"}`: the tool route
# answered with a fenced object, then "**Rationale:**" prose, and stopped on the
# 800-token floor with `finish_reason: length` — a body no `json.loads` accepts.
# The contract the client asked for is the VALUE, not the wrapper, so the router
# owns it: extract the value when it is already there (no model call), otherwise
# one cold rewrite, and only then admit the failure in the headers.
JSON_NOTE = ("Reply with one valid JSON value only: no markdown fences, no "
             "commentary before or after it.")


CHAT_ROLES = ("system", "developer", "user", "assistant", "tool", "function")
# Endpoints whose body carries a chat transcript. `/v1/completions` is the
# legacy prompt-in/text-out shape and is deliberately not in this list.
CHAT_PATHS = ("/v1/chat/completions", "/api/chat")


def body_shape_error(body, path: str) -> str | None:
    """The structural checks a real chat API makes before any model work.

    A malformed body used to reach the routing code and raise there: the
    threaded handler answered nothing at all — connection closed, traceback in
    the journal — for `"messages": "ciao"` and for `"tools": "x"`, and
    `POST /v1/embeddings []` crashed on `body["model"] = ...` (measured on the
    board, 8 Dec 2026). OpenAI answers 400 with a message; so does this router,
    and the model is never called for a request that cannot be understood.
    """
    if not isinstance(body, dict):
        return "the request body must be a JSON object"
    route = path.split("?")[0]
    if route in CHAT_PATHS:
        messages = body.get("messages")
        if messages is None:
            return "'messages' is required"
        if not isinstance(messages, list):
            return "'messages' must be an array"
        if not messages:
            return "'messages' must contain at least one message"
        for index, message in enumerate(messages):
            if not isinstance(message, dict):
                return "messages[%d] must be an object" % index
            role = message.get("role")
            if not isinstance(role, str) or role not in CHAT_ROLES:
                return ("messages[%d]: invalid 'role' %r" % (index, role))
            # An assistant turn may carry `tool_calls` and a null content; every
            # other role must say something.
            if role != "assistant" and message.get("content") is None:
                return "messages[%d]: 'content' is required" % index
    tools = body.get("tools")
    if tools is not None and not isinstance(tools, list):
        return "'tools' must be an array"
    if route in CHAT_PATHS:
        n = body.get("n")
        if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n < 1):
            return "'n' must be a positive integer"
    if route.startswith("/v1/embeddings"):
        # The embedding route has its own small schema. `dimensions` is the one
        # field the upstream ignores, so the router honours it (shape_embeddings);
        # a value it cannot honour is refused here rather than answered as a
        # different vector than the client sized its index for.
        value = body.get("input")
        if value is None:
            return "'input' is required"
        if not isinstance(value, (str, list)):
            return "'input' must be a string or an array"
        if isinstance(value, list) and not value:
            return "'input' must not be an empty array"
        fmt = body.get("encoding_format")
        if fmt is not None and (not isinstance(fmt, str)
                                or fmt.strip().lower() not in ("float", "base64")):
            return "'encoding_format' must be 'float' or 'base64'"
        dims = body.get("dimensions")
        if dims is not None and (isinstance(dims, bool) or not isinstance(dims, int)
                                 or dims < 1):
            return "'dimensions' must be a positive integer"
    return None


def wants_json(body: dict):
    """The JSON contract a request asks for, or None.

    `json_object` asks for any valid value; `json_schema` also names the shape,
    and its top-level `required` list is the part the router can check without a
    schema validator (the router is stdlib-only).
    """
    fmt = body.get("response_format")
    if not isinstance(fmt, dict):
        return None
    kind = fmt.get("type")
    if kind == "json_object":
        return {"kind": "json_object", "schema": None}
    if kind == "json_schema":
        spec = fmt.get("json_schema")
        schema = spec.get("schema") if isinstance(spec, dict) else None
        return {"kind": "json_schema",
                "schema": schema if isinstance(schema, dict) else None}
    return None


def json_value(text: str):
    """The first complete JSON value in `text`, or None.

    A clean parse is tried first; then a code fence (` ```json ` or bare); then a
    balanced scan for the first object or array, which is what a model that
    prepended a sentence produces. Only complete values are returned: a
    truncated object is a failure, not a partial answer.
    """
    text = (text or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        pass
    for block in re.findall(r"```[A-Za-z]*\s*(.*?)```", text, re.S):
        block = block.strip()
        if block:
            try:
                return json.loads(block)
            except Exception:
                continue
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        while start != -1:
            depth = 0
            in_str = False
            esc = False
            for pos in range(start, len(text)):
                ch = text[pos]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == opener:
                    depth += 1
                elif ch == closer:
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(text[start:pos + 1])
                        except Exception:
                            break
            start = text.find(opener, start + 1)
    return None


def json_needs_tools(question: str, body: dict, messages: list) -> bool:
    """A `response_format` turn keeps its tool surface only when it is an action.

    A JSON request wants a document now, not a loop: offered four MCP schemas,
    the tool tier answered about MCP ("il numero ... per il servizio MCP è
    +39 06 12345678") instead of the question it was given — a fabricated phone
    number, measured through Open WebUI on the board, 6 Dec 2026. Without an
    action in the question the surface is dropped before the route is chosen,
    so the turn is answered or refused like any other closed-book question. An
    action ("cerca il prezzo di X e dammi JSON") keeps the schemas, and a turn
    with a tool result in flight is already past the decision.
    """
    if not body.get("tools"):
        return False
    return has_tool_history(messages) or POLICY.is_action(question or "")


def json_missing(value, schema) -> list:
    """Top-level `required` keys `value` does not carry (stdlib-only check)."""
    if not isinstance(schema, dict) or not isinstance(value, dict):
        return []
    required = schema.get("required")
    if not isinstance(required, list):
        return []
    return [key for key in required if isinstance(key, str) and key not in value]


# ------------------------------------------------------------------ routing ---
def message_text(messages: list[dict]) -> str:
    parts = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            for chunk in c:
                if isinstance(chunk, dict) and chunk.get("type") == "text":
                    parts.append(chunk.get("text", ""))
    return "\n".join(parts).strip()


def last_user_text(messages: list[dict]) -> str:
    """Text of the newest user turn -- the request the decision is actually about.

    `message_text` concatenates system, assistant and tool messages too, and an
    Open WebUI turn carries a ~1.5 kB system prompt describing the tool surface:
    it mentions HTTP, docker and tokens before the user has typed anything, and it
    is longer than any deep threshold. Judged on that text every chat looks deep;
    judged on the last user turn only, the gate measures the question.
    """
    for m in reversed(messages or []):
        if isinstance(m, dict) and m.get("role") == "user":
            return message_text([m])
    return ""


ASK_CHARS = int(os.environ.get("ROUTER_ASK_CHARS", "600"))


def ask_of(question: str) -> str:
    """The user's ask: a pasted document is context, not the request.

    `last_user_text` is the whole last turn, which is right for the routing
    decisions but not for the policy gates: they ask "is the user asking about
    this assistant / about today / about a named entity", and a 45 kB document
    that happens to contain "what can you do" or "today" is not doing any of
    that. Measured 8 Dec 2026 on the board: a 45 000-char paste ending in
    "di che progetto parla il documento?" was answered with the self-description
    and zero model calls, because META_RE matched a sentence inside the paste.

    The instruction to a pasted document lives in its last paragraph, so that is
    what the gates read; a short turn is returned untouched, byte for byte.
    """
    text = (question or "").strip()
    if len(text) <= ASK_CHARS:
        return text
    tail = text[-ASK_CHARS:]
    paragraphs = [part.strip() for part in tail.split("\n\n") if part.strip()]
    return paragraphs[-1] if paragraphs else tail


def admission_question(messages: list[dict]) -> str:
    """`ask_of` the newest user turn, whatever shape its `content` has.

    A turn that carries an image has `content` as a list of parts, not a string,
    and `ask_of` reads `.strip()` off it. Measured on the board, 16 Dec 2026:
    every image turn answered HTTP 500 `AttributeError: 'list' object has no
    attribute 'strip'` from the admission hook, so the vision tier was never
    reached — `auto` advertises `vision: true` and the only pictures that ever
    arrived died in the router. `message_text` flattens the turn to its text
    parts (the pixels are not the question), and a text turn comes back
    byte-identical because it is the same single part.
    """
    for m in reversed(messages or []):
        if isinstance(m, dict) and m.get("role") == "user":
            return ask_of(message_text([m]))
    return ""


# The four closed-book frames. A 1.7B reads the first system turn and ignores a
# note appended after the user one, so these go in front (measured on this
# template). One frame per intent, and the choice is a pure function so the
# offline battery can pin it: see `closed_book_note`.
CONCEPT_NOTE = (
    "This is a request to explain a concept, not to verify a fact about a named "
    "entity. Answer from general knowledge, concisely and directly, with no "
    "mention of missing documents or sources. Do not invent dates, names or "
    "figures you are not sure of, and never cite a URL you cannot verify.")
MEMORY_NOTE = (
    "Answer from the conversation above: say what the user told you, in the "
    "language of the question. Do not describe yourself, your training or your "
    "capabilities, and do not add anything the conversation does not contain.")
FOLLOWUP_NOTE = (
    "This turn is part of an ongoing conversation. If it refers to something "
    "said earlier (a person, a place, a thing, a pronoun), resolve it from the "
    "messages above and answer directly; if it is a new question, answer it "
    "normally. Never describe yourself, your model, your training or your "
    "capabilities, and do not add facts the conversation does not contain.")
ADVICE_NOTE = (
    "This is a request for advice or a recommendation, not a fact to verify. "
    "Answer helpfully and briefly from general knowledge: a recommendation and "
    "one or two reasons. Do not invent specific dates, names, prices or "
    "statistics, and do not mention missing documents, sources or search "
    "results.")
CLOSED_BOOK_NOTE = (
    "You have no documents and no search results for this question. If the "
    "answer needs a verifiable fact, state that you cannot verify it and suggest "
    "searching for it; never invent dates, names, numbers or sources.")


def with_language(note: str | None, ask: str, language: str = "") -> str | None:
    """Append the answer-language instruction a 1.7B actually follows.

    The four frames are English, and a 1.7B mirrors the language of the rule it
    is obeying: `Quali sono i tre fiumi più lunghi d'Europa?` opened with
    "I cannot verify this with available documents or search results" and then
    answered the whole question in English (measured on the board, 8 Dec 2026,
    2 of 2 runs). The ledger prompts already end with "Write the answer in
    Italian" (measured 3/3); the frames never got it. The code is the
    deterministic guess — no model call, no extra latency — and an English
    question adds nothing, because the frame is already English.
    """
    if not note:
        return note
    code = (language or "").strip().lower().replace("_", "-").split("-")[0]
    if not code:
        code = POLICY.language_guess(ask)
    name = TABLES.LANGUAGES.get(code, "")
    if not name or name == "English":
        return note
    return "%s Write the answer in %s." % (note, name)


def closed_book_note(ask: str, prior_turns: int, route: str,
                     language: str = "") -> str | None:
    """The frame for a turn with no tools and no evidence (None = no note).

    The order matters. A question about the thread is answered from the thread;
    a short follow-up resolves its referent there too; a definition is explained;
    an advice request is advised. Only a plain closed-book question keeps the
    "no documents" note, and only the routes that carry the default frame get it
    (`fast` is chit-chat, code and translation: a note there would be noise).
    A named fact never reaches this function — the gate refuses it first.

    Every frame carries the question's language (`with_language`), so the
    sentence the model writes back is the one the user typed in.
    """
    note = None
    if POLICY.is_about_memory(ask):
        note = MEMORY_NOTE
    elif POLICY.is_followup(ask, prior_turns):
        note = FOLLOWUP_NOTE
    elif POLICY.is_concept(ask):
        note = CONCEPT_NOTE
    elif POLICY.is_advice(ask):
        note = ADVICE_NOTE
    elif route in ("assistant", "reason"):
        note = CLOSED_BOOK_NOTE
    return with_language(note, ask, language)


def has_image(messages: list[dict]) -> bool:
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for chunk in c:
                if isinstance(chunk, dict) and chunk.get("type") in ("image_url", "input_image", "image"):
                    return True
    return False


# ---- images the runtime cannot decode --------------------------------------
# llama.cpp's mtmd decodes a still image with stb_image (PNG, JPEG, BMP, TGA,
# GIF, PSD, PNM, HDR) and hands every other one — WebP, AVIF, HEIC, TIFF — to an
# `ffmpeg`/`ffprobe` subprocess: the other codecs are deliberately not linked
# in. Measured on the board, 9 Dec 2026, an 8x8 PNG and a 30 KB WebP through
# `auto`: the PNG answered 200 in 4.5 s, the WebP answered 400 in 11 ms with
# `Failed to load image or audio file`, and the llama-swap log named the cause —
# `E probe: failed to launch ffprobe` / `video_open: the video decoder failed to
# open the video`. With ffmpeg installed (install.sh) the same body answered 200
# in 5.0 s and described the picture.
#
# The package is the dependency half of that defect; this is the message half.
# When a decode still fails — no ffmpeg on a hand-built board, a corrupt upload,
# a format no codec knows — the client must read which image failed and what to
# send instead, not an upstream sentence about audio.
IMAGE_DATA_URI_RE = re.compile(rb"data:(image/[A-Za-z0-9.+-]+);base64,", re.I)
# stb_image's formats: decoded in-process, no subprocess involved.
STB_IMAGE_TYPES = frozenset((
    "image/png", "image/jpeg", "image/jpg", "image/bmp", "image/x-ms-bmp",
    "image/gif", "image/tga", "image/x-tga", "image/vnd.adobe.photoshop",
    "image/x-portable-anymap", "image/x-portable-pixmap",
    "image/x-portable-graymap", "image/x-portable-bitmap",
    "image/vnd.radiance", "image/hdr", "image/x-hdr",
))
# What mtmd writes when no decoder could read the bytes (llama.cpp mtmd-helper).
IMAGE_DECODE_ERRORS = ("failed to load image", "failed to decode",
                       "mtmd_helper_bitmap")


def image_mimes(raw: bytes) -> list[str]:
    """The image media types a request body carries, in order, once each."""
    seen: list[str] = []
    for hit in IMAGE_DATA_URI_RE.findall(raw or b""):
        mime = hit.decode("ascii", "ignore").lower()
        if mime and mime not in seen:
            seen.append(mime)
    return seen


def image_decode_error(raw: bytes, data: bytes) -> bytes | None:
    """None, or the client's body for an image the runtime could not decode.

    `data` is the upstream error body, read and never edited: the reply is a new
    object. Every other upstream error returns None, so llama-server's own
    wording (a parameter it does not accept, a body it cannot fit) keeps
    reaching the client unchanged.
    """
    try:
        message = str(((json.loads(data) or {}).get("error") or {}).get("message") or "")
    except Exception:
        message = data.decode("utf-8", "replace")[:400]
    if not any(mark in message.lower() for mark in IMAGE_DECODE_ERRORS):
        return None
    mimes = image_mimes(raw)
    if not mimes:
        return None
    which = mimes[0] if len(mimes) == 1 else "%d images (%s)" % (
        len(mimes), ", ".join(mimes))
    if mimes[0] in STB_IMAGE_TYPES:
        advice = "The file may be corrupt or incomplete."
    else:
        advice = "Send it as PNG or JPEG."
    log("vision: no decoder for %s (%s); the client reads the cause"
        % (which, message[:120]))
    return json.dumps({"error": {
        "message": "The vision model could not decode %s. %s" % (which, advice),
        "type": "invalid_image_error", "param": "messages", "code": 400}}).encode()


def tools_disabled(body: dict) -> bool:
    """True when the client explicitly turned the tool surface off.

    OpenAI's `tool_choice: "none"` (or `{"type": "none"}`) means "answer in
    text". llama-server parses the field and then ignores it: with `tools`
    present it still installs the tool grammar and returns the call as
    `<|tool_call_start|>[get_weather(city="Milano")]<|tool_call_end|>` inside
    `content` (measured on the board, 8 Dec 2026), and the router's own forcing
    overrode the client anyway — a user who switched tools off in Open WebUI
    still got a `get_weather` call. The right reading of "none" is no schemas at
    all: without them the model answers in prose, as the same probe showed.
    """
    choice = body.get("tool_choice")
    if isinstance(choice, str):
        return choice.strip().lower() == "none"
    if isinstance(choice, dict):
        return str(choice.get("type") or "").strip().lower() == "none"
    return False


def chosen_tool(body: dict) -> str | None:
    """The function the client named in `tool_choice`, if any.

    An explicit choice outranks the router's own forcing: the client said which
    tool to call, so `force_tool` must not replace it with its guess.
    """
    choice = body.get("tool_choice")
    if isinstance(choice, dict) and str(choice.get("type") or "").lower() == "function":
        name = (choice.get("function") or {}).get("name")
        return name if isinstance(name, str) and name else None
    return None


def tool_choice_required(body: dict) -> bool:
    """True when the client demanded a call without naming the tool.

    OpenAI's `tool_choice: "required"` (some SDKs send `"any"`, and the
    equivalent object form is `{"type": "required"}`) means the turn MUST be a
    tool call. llama-server parses the field and then ignores it: measured on
    the board, 8 Dec 2026, `tool_choice: "required"` with two schemas on a
    prose question came back as a prose answer with no `tool_calls` — the
    client's contract was silently broken. The router therefore reads it as an
    instruction: the tool is chosen deterministically (`force_tool`, else the
    first schema, the one this template emits for an ambiguous choice) and the
    turn runs through the same forced path a named `tool_choice` uses, which
    buffers the call and validates its name and arguments.
    """
    choice = body.get("tool_choice")
    if isinstance(choice, str):
        return choice.strip().lower() in ("required", "any")
    if isinstance(choice, dict):
        return str(choice.get("type") or "").strip().lower() in ("required", "any")
    return False


def first_tool_name(tools: list) -> str | None:
    """The first schema's name: this template calls it when the choice is open."""
    for entry in tools or []:
        if not isinstance(entry, dict):
            continue
        name = (entry.get("function") or entry).get("name")
        if isinstance(name, str) and name:
            return name
    return None


def has_tools(body: dict) -> bool:
    """The client offered tools on this turn."""
    tools = body.get("tools")
    if isinstance(tools, list) and tools:
        return True
    # legacy OpenAI "functions" API, still emitted by a few clients
    functions = body.get("functions")
    return isinstance(functions, list) and bool(functions)


def has_tool_history(messages: list[dict]) -> bool:
    """A tool has already been called in this conversation (we are mid-loop)."""
    for m in messages:
        if not isinstance(m, dict):
            continue
        if m.get("role") in ("tool", "function"):
            return True
        if m.get("tool_calls") or m.get("function_call"):
            return True
        content = m.get("content")
        if isinstance(content, list):
            for chunk in content:
                if isinstance(chunk, dict) and str(chunk.get("type", "")).startswith("tool"):
                    return True
    return False


def normalize_reasoning(body: dict) -> dict:
    """Stop a client from switching thinking *off* on a reasoning-only model.

    LFM2.5 always thinks; asked to answer without a thinking block it writes the
    monologue into `content` (measured: 5/7 on the tool battery, replies like
    "The user's request is to send a message on Telegram..."). We keep the budget
    in charge instead, which ends the block cleanly.
    """
    kwargs = body.get("chat_template_kwargs")
    # `get`, not `pop`: popping first deleted `enable_thinking: true` as well,
    # so every route that asks for thinking (the `reason` tier) forwarded an
    # empty kwargs dict and the model answered without thinking.
    #
    # Qwen3.5 is the exception: its template thinks by default and
    # `reasoning_budget_tokens=0` does not stop it (measured: the whole budget
    # went into `reasoning_content`, `content` came back empty). For those ids
    # the kwarg is the switch, not a hint to be dropped.
    qwen35 = str(body.get("model", "")).strip().lower() in QWEN35_MODELS
    if isinstance(kwargs, dict) and kwargs.get("enable_thinking") is False and not qwen35:
        kwargs.pop("enable_thinking", None)
        body["chat_template_kwargs"] = kwargs
        if not kwargs:
            body.pop("chat_template_kwargs", None)
        log("dropped chat_template_kwargs.enable_thinking=false (budget governs thinking)")
    if str(body.get("reasoning_effort", "")).lower() in ("none", "off", "0"):
        body.pop("reasoning_effort", None)
        log("dropped reasoning_effort=none (budget governs thinking)")
    return body


# A chat template can end a turn with `</|end_of_sentence|>` while its GGUF carries
# that marker as ordinary text pieces rather than as a control token: on a
# degenerate turn the model *writes* it into the answer. That is exactly what
# Open WebUI stored on 26 Nov ("Cerca gerry scotti sul web e dimmi chi è</｜
# end▁of▁sentence>") and showed to the user. A stop string is free and keeps the
# garbage out of the client; it never fires on a well-formed turn because a real
# tool call arrives as a parsed `tool_calls`, not as text. The markers are model
# agnostic and harmless when the template does not use them.
STOP_MARKERS = ("</|end_of_sentence|>", "</｜end▁of▁sentence>", "<|im_end|>")

# A stop string cannot cover every control token: some of them close a template
# block the model is *supposed* to write (a bare `<|end_of_thought|>` ends the
# thought), so stopping on them would truncate a healthy turn instead of cleaning
# a degenerate one. They are stripped at the boundary instead — in the buffered
# body and in every streamed delta.
#
# Only the control-token shape is matched, never a bare `<...>`: an answer may
# legitimately contain HTML, a comparison (`a < b`) or a generic. Measured on the
# board, 8 Dec 2026: a `reason` turn at a 32-token thinking budget left a template
# tag in `content`, and a user must never read `<|im_end|>` as part of an answer.
TEMPLATE_TOKEN_RE = re.compile(r"</?[|｜][^|｜<>\n]{1,40}[|｜]?>")


def strip_template_tokens(text: str) -> str:
    """`text` without the template's control tokens (the prose is untouched)."""
    if not isinstance(text, str) or "<" not in text:
        return text
    clean = TEMPLATE_TOKEN_RE.sub("", text)
    if clean == text:
        return text
    return clean.strip()


REFUSAL_MARKERS = ("cannot", "can not", "can't", "unable", "not able", "no evidence",
                   "non posso", "non è possibile", "non posso verificare", "impossibile",
                   "non ho i dati", "no results", "nessun risultato", "non verificabile")
# The markers above are the shapes the refusal prompt asks for. A 1.7B writes the
# same idea with other words ("non è stato verificato", "non risulta"), and a
# marker miss is not free: the caller falls back to a fixed sentence, which used
# to be English only. Measured on the board, 2 Dec 2026, the `admit` case of
# factcheck: the model answered "Il sindaco del comune di Miradolo Terme nel 2026
# non è stato verificato. Puoi abilitare una ricerca web..." — a textbook refusal
# — and `_refusal_ok` said no. What has to be recognised is the *negation of
# knowledge*, never a negated fact ("... non è Giuseppe Rossi" is an answer).
REFUSAL_RE = re.compile(
    r"\bnon (?:è|sono) (?:stato|stata|stati|state) (?:verificat|confermat|trovat)"
    r"|\bnon (?:posso|riesco|sono in grado di) (?:verificare|sapere|rispondere|"
    r"confermare|trovare|dirlo)"
    r"|\bnon (?:ho|abbiamo) (?:dati|informazioni|notizie|risultati|elementi)"
    r"|\bnon (?:risulta|risultano|conosco|lo so)\b"
    r"|\bnon (?:è|sono) (?:possibile|verificabile|noto|disponibile|indicato|"
    r"specificato|menzionato)\b", re.I)


def _refusal_ok(answer: str, question: str) -> bool:
    """True when the reply is a refusal, not a repetition or an answer."""
    text = " ".join((answer or "").split())
    # "Non lo so." is a refusal: the floor only exists to rule out an echo or a
    # fragment, and the marker plus the echo check below already do that.
    if len(text) < 8:
        return False
    asked = " ".join((question or "").split()).strip().strip("?").lower()
    low = text.lower()
    if asked and len(asked) >= 12 and low.startswith(asked):
        # The model restated the question and then refused: "What is a hash
        # table? What is a hash table? You cannot verify it..." (measured 8 Dec
        # 2026). The refusal is right and the echo is not — the fixed sentence
        # is cleaner and already in the question's language.
        return False
    if text.strip().strip("?").lower() == asked:
        return False
    return any(marker in low for marker in REFUSAL_MARKERS) or bool(REFUSAL_RE.search(text))


# Where a sentence starts, capitalisation is grammar and carries no information:
# "Non è stato verificato. Puoi abilitare la ricerca." has two capitals and no
# name. Treating them as invented entities rejected every Italian refusal whose
# first sentence began with an ordinary word, and the English fallback went out
# to an Italian user. A name is still caught mid-sentence, and a two-word name is
# caught by its second word.
SENTENCE_START = ".!?…\n"


def _adds_entity(answer: str, question: str) -> bool:
    """True when the answer introduces a capitalised word the question lacks."""
    known = {word.lower() for word in re.findall(r"[A-Za-zÀ-ÿ]{3,}", question or "")}
    text = answer or ""
    for found in re.finditer(r"\b[A-ZÀ-Þ][A-Za-zÀ-ÿ]{2,}", text):
        word = found.group(0)
        if word.lower() in known:
            continue
        before = text[:found.start()].rstrip()
        if not before or before[-1] in SENTENCE_START:
            continue
        return True
    return False


# The refusal is the one sentence a model writes for the pipeline, and a 1.7B
# translates the first half of it and leaves the second half in the prompt's
# language. Measured on the board, 7 Dec 2026, twice on the same question:
#   "Il sindaco ... 2026 non è stato verificato. You cannot verify it because no
#    search results or documents were provided, and the user can enable web search
#    (or repeat the question with a source) to get an answer with citations."
# `_refusal_ok` accepted it (a refusal marker is present) and the user read a
# bilingual answer. The deterministic lines of the pipeline already follow the
# question's language; this is the model-written one, so it needs the same check.
# These are the function words that tell the two languages apart, not a language
# detector: a tie or an unknown code stays usable rather than guessing.
LANGUAGE_WORDS = {
    "it": {"il", "lo", "la", "gli", "del", "dei", "dello", "della", "delle",
           "degli", "che", "non", "sono", "stato", "nessun", "nessuna", "senza",
           "puoi", "attiva",
           "ripeti", "ricerca", "risultati", "documenti", "citare", "verificato",
           "verificare", "invece", "inventarlo", "domanda", "risposta", "fonte"},
    "en": {"the", "and", "because", "cannot", "can", "you", "your", "provided",
           "enable", "search", "results", "documents", "citations", "question",
           "answer", "with", "this", "that", "repeat", "source", "would",
           "rather", "know", "invent"},
}
WORD_SPLIT_RE = re.compile(r"[A-Za-zÀ-ÿ']+")


def refusal_language_ok(answer: str, language: str) -> bool:
    """False when the refusal is in the other language, or mixes both.

    Only `it`/`en` are judged: they are the codes the pipeline has a fixed
    sentence for, and guessing a language it does not know is how the English
    fallback reached an Italian user in the first place. Three function words of
    the other language are enough to call it a mix when the asked language also
    has three; a borrowed name, a URL or a short answer is never a rejection.
    """
    lang = (language or "").strip().lower().split("-")[0].split("_")[0]
    other = {"it": "en", "en": "it"}.get(lang)
    if not other:
        return True
    words = [word.lower() for word in WORD_SPLIT_RE.findall(answer or "")]
    mine = sum(1 for word in words if word in LANGUAGE_WORDS[lang])
    theirs = sum(1 for word in words if word in LANGUAGE_WORDS[other])
    if theirs < 3:
        return True
    return not (mine >= 3 or theirs > mine)


def refusal_usable(answer: str, question: str, language: str) -> bool:
    """The model's own refusal, or False when the fixed sentence must go out.

    One predicate on purpose: the guard has three jobs (it must refuse, it must
    not answer, it must be in the question's language) and `_refuse` should not
    be the place where one of them is forgotten. `scripts/guardcheck.py` pins
    all three against the texts measured on the board.
    """
    return (bool((answer or "").strip()) and _refusal_ok(answer, question)
            and not _adds_entity(answer, question)
            and refusal_language_ok(answer, language))


def prose_without_a_call(data: bytes) -> bool:
    """True when a tool-tier body carries an answer where a call was due.

    The closed-book gate refuses a named-entity fact that has no evidence on the
    chat tiers. A client that attaches a surface (Open WebUI attaches its MCP
    catalogue to *every* message) sends the same question to the tool tier
    instead, where the gate never ran: measured on the board, 9 Dec 2026, with
    one `web_search` schema attached, "Rispondi in tre righe: quando è nato Gerry
    Scotti e di quale partito è stato parlamentare?" came back `finish_reason:
    stop`, no call at all, and "nacque nel 1959 ... Liberali del Quebec" — a
    fabricated named fact on the path production actually uses. A call is the
    right answer and is left alone; an empty body is an upstream problem, not an
    invention; prose is the fabrication this returns True for.
    """
    try:
        payload = json.loads(data or b"{}")
        choice = payload["choices"][0]
        message = choice["message"]
    except Exception:
        return False
    if message.get("tool_calls") or message.get("function_call"):
        return False
    return bool(str(message.get("content") or "").strip())


def with_text_answer(data: bytes, text: str) -> bytes:
    """Replace the text of a buffered completion, keeping id, usage and shape.

    Only the sentence changes: the id, the created stamp and the usage stay, so
    a client that asked for `stream_options.include_usage` still gets the chunk
    (the tool tier did run and its tokens were spent — reporting them is honest
    even though the answer they produced is discarded), and `finish_reason` says
    `stop` because the refusal is a complete answer.
    """
    try:
        payload = json.loads(data or b"{}")
        choice = payload["choices"][0]
        message = choice["message"]
    except Exception:
        return data
    message["content"] = text
    message.pop("reasoning_content", None)
    message.pop("tool_calls", None)
    choice["finish_reason"] = "stop"
    return json.dumps(payload, ensure_ascii=False).encode()


def _norm_number(text: str) -> str:
    text = (text or "").strip().replace(",", ".")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


URL_RE = re.compile(r"https?://[^\s)>\]\"']+")
def _ledger_tokens(ledger: str) -> tuple[set, set]:
    text = ledger or ""
    urls = {url.rstrip(".,;)") for url in URL_RE.findall(text)}
    codes = {code for code in MODEL_CODE_RE.findall(text)}
    return urls, codes


def _numbers_of(text: str) -> dict:
    """Numbers a text states with a unit, keyed by their normalised value.

    URLs are removed first: the MediaWorld slug `...-648-cm-classe-a-...` carries
    "648", and the old guard counted it as a known fact, so a synthesizer that
    read "648 cm deep" straight out of the slug passed verification (measured
    7 Dec 2026). A number inside a link is not a spec the record states.
    """
    out = {}
    for found in FACT_RE.finditer(URL_RE.sub(" ", text or "")):
        value = _norm_number(found.group(1) or found.group(3) or "")
        out.setdefault(value, found.group(0).strip())
    return out


CLASS_CLAIM_RE = re.compile(
    r"\bclass(?:e|i)?\b(?:\s+(?:energetica|di|in|efficienza))?\s*[:=]?\s*"
    r"([A-G](?:\s*(?:[/,]|o|e|or|and)\s*[A-G])*)", re.I)
# A product line often states the energy class as a bare letter ("8 kg, A,
# 64.8 cm"), not as "class A". A range quoted by a record's reason ("outside
# A/B/C") is a constraint, not a claim about the product, so list runs are
# removed before a bare letter is read.
BARE_CLASS_RE = re.compile(r"(?<![A-Za-z0-9])([A-G])(?![A-Za-z0-9])")
CLASS_LIST_RE = re.compile(r"\b[A-G](?:\s*[/,]\s*[A-G])+\b")
UNIT_RE = re.compile(r"\d\s*(?:kg|cm|mm|€|EUR|eur|euro)|(?:€|EUR|eur|euro)\s*\d",
                     re.I)


def _classes_of(text: str) -> set:
    """Every energy class a text names, including a quoted constraint list."""
    out = set()
    for found in CLASS_CLAIM_RE.finditer(URL_RE.sub(" ", text or "")):
        out |= set(re.findall(r"[A-G]", found.group(1).upper()))
    return out


def _class_claims(text: str) -> set:
    """The classes a text claims for a product: named claims and bare letters.

    Letters inside a quoted range ("outside A/B/C") are not claims about the
    product, so they are removed before bare letters are read.
    """
    body = URL_RE.sub(" ", text or "")
    out = _classes_of(body)
    rest = CLASS_LIST_RE.sub(" ", CLASS_CLAIM_RE.sub(" ", body))
    if UNIT_RE.search(rest):
        out |= {found.group(1) for found in BARE_CLASS_RE.finditer(rest)}
    return out


def _reference_for(line: str, ledger: str) -> str:
    """The ledger lines an answer line is allowed to draw facts from.

    When the line names a model code, only the record(s) carrying that code are
    evidence: otherwise a class A copied from another (also rejected) model would
    validate a class-D Bosch. A line with no code is checked against the whole
    ledger body.
    """
    head = (ledger or "").split("\nQUESTION: ")[0]
    codes = set(MODEL_CODE_RE.findall(line or ""))
    if codes:
        picked = [ln for ln in head.splitlines()
                  if any(code in ln for code in codes)]
        if picked:
            return "\n".join(picked)
    return head


NO_PRICE_RE = re.compile(
    r"\b(?:no|senza|nessun[oa]?)\s+(?:prezzo|price)\b|\b(?:prezzo|price)\s+"
    r"(?:non|not|un|is\s+not)\w*", re.I)
NO_CLASS_RE = re.compile(
    r"\b(?:no|senza|nessun[oa]?)\s+(?:classe|class)\b|\b(?:classe|class)\s+"
    r"(?:non|not|un|is\s+not)\w*", re.I)
NO_DEPTH_RE = re.compile(
    r"\b(?:no|senza|nessun[oa]?)\s+(?:profondit[àa]|depth)\b|"
    r"\b(?:profondit[àa]|depth)\s+(?:non|not|un|is\s+not)\w*", re.I)


def _states_no(field: re.Pattern, text: str) -> bool:
    return bool(field.search(URL_RE.sub(" ", text or "")))


def _line_invented(line: str, ledger: str, urls=None, codes=None) -> list[str]:
    if urls is None or codes is None:
        urls, codes = _ledger_tokens(ledger)
    out = []
    for found in URL_RE.findall(line or ""):
        url = found.rstrip(".,;)")
        if url not in urls and not any(url in known for known in urls):
            out.append(url)
    line_codes = set(MODEL_CODE_RE.findall(line or ""))
    for found in line_codes:
        if found not in codes:
            out.append(found)
    reference = _reference_for(line, ledger)
    allowed = _numbers_of(reference)
    for value, raw in _numbers_of(line).items():
        if value not in allowed:
            out.append(raw)
    allowed_classes = _classes_of(reference)
    stated_classes = _class_claims(line)
    for value in sorted(stated_classes - allowed_classes):
        out.append("class %s" % value)
    # A line that names a record may not claim a field is missing when that
    # record carries it: the old dryers fallback said "no price" for a page whose
    # buy box said 759,08 €.
    if line_codes and any(code in reference for code in line_codes):
        body = URL_RE.sub(" ", reference)
        if _states_no(NO_PRICE_RE, line) and re.search(
                r"(?:€|EUR|eur|euro)\s*\d|\d\s*(?:€|EUR|eur|euro)", body):
            out.append("no price")
        if _states_no(NO_CLASS_RE, line) and allowed_classes:
            out.append("no class")
        if _states_no(NO_DEPTH_RE, line) and re.search(
                r"\d+(?:[.,]\d+)?\s*cm\b", body, re.I):
            out.append("no depth")
    return out


def _invented(answer: str, ledger: str) -> list[str]:
    """Values in the answer that the matching record does not contain, in order.

    Per line, and per record when the line names a model code: the guard must
    catch "Bosch ... class A, 648 cm deep, EUR 649" when the record says "class D,
    depth 64.8 cm, EUR 499" — even though another rejected model is class A and
    "648" sits in the product URL slug.
    """
    urls, codes = _ledger_tokens(ledger)
    out, seen = [], set()
    for line in (answer or "").splitlines():
        for item in _line_invented(line, ledger, urls, codes):
            if item not in seen:
                seen.add(item)
                out.append(item)
    return out


# "[S1] " is the ledger's own numbering and it is never part of an answer. Told not
# to print it, a 1.7B still emitted "[1] immagine inviata ..." (measured 1 Dec
# 2026), so the marker is stripped instead of asked away. A marker at the END of
# a line survived the anchored pattern: asked "19*23", the grounded answer
# reached Open WebUI as "437[S1]" (measured 7 Dec 2026). Only the S# form is
# removed inline, so a bracketed number in the answer itself stays.
LEDGER_ID_RE = re.compile(r"^\s*(?:[-*•]\s*)?\[(?:S\d+|\d+)\]\s*", re.I)
LEDGER_CITE_RE = re.compile(r"\s*\[S\d{1,3}\]")


FALLBACK_HEADER = {
    "it": ("Non ho potuto verificare la risposta contro i dati, quindi ecco i "
           "record esattamente come sono stati recuperati:"),
    "en": ("The answer could not be verified against the data, so here are the "
           "records exactly as they were retrieved:"),
}


def ledger_fallback(ledger: str, language: str = "") -> str:
    """The verified records as they are, when no wording could be verified.

    The internal `request:` line is not a record (it restates the constraint in
    field syntax) and the [S#] ids are machine numbering: neither belongs in an
    answer. The header follows the question's language when the deterministic
    hint can name it, so a fallback is never half English to an Italian user.
    """
    head, _, question = (ledger or "").partition("\nQUESTION: ")
    records = []
    for line in head.splitlines():
        line = LEDGER_CITE_RE.sub("", line).strip()
        if line and not line.lower().startswith("request:"):
            records.append(line)
    if not records:
        return ""
    code = language or POLICY.language_guess(question)
    header = FALLBACK_HEADER.get(code, FALLBACK_HEADER["en"])
    return header + "\n" + "\n".join("- " + line for line in records)


def drop_repeated_lines(answer: str) -> str:
    """Remove a line whose text already appeared earlier in the same answer.

    A 1.7B writing from a compact ledger degenerates into repeating an evidence
    sentence: measured on the smartwatch turn (7 Dec 2026) the answer carried the
    same paragraph twice and the client read it as two different claims. A line
    that is identical to one already emitted is never information, so it is
    dropped deterministically instead of asking the model not to do it. Short
    lines (< 40 chars after whitespace collapse) are left alone: a repeated
    header or a bullet label is not the failure.
    """
    out, seen = [], set()
    for line in (answer or "").splitlines():
        key = " ".join(line.split())
        if len(key) >= 40:
            if key in seen:
                continue
            seen.add(key)
        out.append(line)
    return "\n".join(out)


def strip_ids(answer: str) -> str:
    out = []
    for line in (answer or "").splitlines():
        out.append(LEDGER_CITE_RE.sub("", LEDGER_ID_RE.sub("", line)))
    return drop_repeated_lines("\n".join(out).strip())


def _record_ledger(ledger: str) -> bool:
    """True when the ledger carries candidates, not one narrative sentence."""
    head = (ledger or "").split("\nQUESTION: ")[0]
    return any(("fits:" in line or "rejected (" in line or "partial (" in line)
               for line in head.splitlines())


def _cites_record(answer: str, ledger: str) -> bool:
    urls, codes = _ledger_tokens(ledger)
    text = answer or ""
    return (any(url and url in text for url in urls)
            or any(code in text for code in codes))


def _needs_records(answer: str, ledger: str) -> bool:
    """A candidate ledger answered without citing a single candidate."""
    if not _record_ledger(ledger):
        return False
    urls, codes = _ledger_tokens(ledger)
    return bool(urls or codes) and not _cites_record(answer, ledger)


def _drop_invented_lines(answer: str, ledger: str) -> tuple[str, int]:
    """Remove every line that states a value its record does not contain."""
    urls, codes = _ledger_tokens(ledger)
    kept, dropped = [], 0
    for line in (answer or "").splitlines():
        if _line_invented(line, ledger, urls, codes):
            dropped += 1
            continue
        kept.append(line)
    return "\n".join(kept).strip(), dropped


def add_stop_markers(body: dict) -> dict:
    """Append the model's own end-of-turn markers to whatever stop list exists."""
    stops = body.get("stop")
    if isinstance(stops, str):
        stops = [stops]
    elif not isinstance(stops, list):
        stops = []
    added = [m for m in STOP_MARKERS if m not in stops]
    if added:
        body["stop"] = stops + added
    return body


def awaiting_tool_answer(messages: list[dict]) -> bool:
    """The last turn handed back tool output: this turn writes the answer."""
    for m in reversed(messages):
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role in ("tool", "function"):
            return True
        content = m.get("content")
        if role == "user" and isinstance(content, list):
            for chunk in content:
                if isinstance(chunk, dict) and str(chunk.get("type", "")).startswith("tool"):
                    return True
        return False
    return False


def tool_result_count(messages: list[dict]) -> int:
    """How many tool answers this turn already carries.

    Three shapes reach this router: `role: tool` (Open WebUI chat completions),
    `role: function` (legacy) and a Responses-style user message carrying
    `function_call_output` items. All of them mean "a tool has already run".
    """
    total = 0
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role in ("tool", "function"):
            total += 1
            continue
        content = m.get("content")
        if isinstance(content, list):
            for chunk in content:
                if not isinstance(chunk, dict):
                    continue
                kind = str(chunk.get("type", ""))
                if kind.startswith("tool") or kind == "function_call_output":
                    total += 1
    return total


def compact_browser_result(value: str) -> str | None:
    """A `browser_evaluate` reply reduced to the fields the plan reads, still JSON.

    The eval script returns the page title, the DOM price list, up to eight JSON-LD
    blobs and 4 000 chars of body text: 13-17 kB on a MediaWorld product page.
    A head/tail cut at RESEARCH_RESULT_CHARS lands in the middle of that JSON, so
    `research._json_part` decoded nothing and every spec (class, depth, price) was
    lost — the synthesizer then filled them from the URL slug ("classe-a", "690-mm").
    Compacting keeps the payload parseable: url, title, the price block and the
    body text. `ld` is kept only when there is no DOM price to fall back on, and
    truncated because `parse_ld` reads offers, not the review array.
    """
    if not isinstance(value, str) or "### Result" not in value[:80]:
        return None
    try:
        payload = RESEARCH._json_part(value)
    except Exception:
        return None
    if not isinstance(payload, dict) or not payload.get("url"):
        return None
    prices = [str(p)[:200] for p in (payload.get("prices") or [])[:12] if p]
    small = {
        "url": str(payload.get("url") or "")[:500],
        "title": str(payload.get("title") or "")[:300],
        "prices": prices,
        "text": str(payload.get("text") or "")[:4000],
    }
    if not prices:
        ld = payload.get("ld") or []
        if ld:
            small["ld"] = [str(ld[0])[:8000]]
    return "### Result\n%s" % json.dumps(small, ensure_ascii=False)


# A page read is the payload the answer is built from, a search hit is a pointer.
# Capped at the same 1500 chars a listing needed, the smartwatch answer truncated
# the very guide it had found and then refused for lack of names.
READ_RESULT_MAX_CHARS = int(os.environ.get("ROUTER_READ_RESULT_MAX_CHARS", "40000"))
# A guide puts its models 39 000 characters in: the Aranzulla smartwatch page named
# no product in its first 9000 chars (measured 10 Dec 2026). So the reader is asked
# for the whole article and the model is sent only the paragraphs that answer the
# question - same rule as the ledger, applied to one page.
PAGE_EXCERPT_CHARS = int(os.environ.get("ROUTER_PAGE_EXCERPT_CHARS", "2500"))




_WORD_RE = re.compile(r"[a-zàèéìòùA-ZÀÈÉÌÒÙ0-9]{4,}")


def _overlap(question: str, text: str) -> int:
    """How many content words of `question` appear in `text` (cheap, no model)."""
    words = {w.lower() for w in _WORD_RE.findall(question or "")}
    if not words:
        return 0
    seen = {w.lower() for w in _WORD_RE.findall(text[:4000] or "")}
    return len(words & seen)


def select_excerpt(text: str, question: str, budget: int = PAGE_EXCERPT_CHARS) -> str:
    """The part of a long page that answers `question`, in page order.

    A guide's answer sits tens of thousands of characters in, behind an intro and an
    index: a head slice of exactly this page produced "il contesto non elenca i nomi"
    while the names were in the reply the router already had (measured 10 Dec 2026,
    the Aranzulla page, first product at character 39692).

    Two deterministic passes, no embedder: the page's own section headings first -
    a guide names its products in them ("### Popglory Smartwatch Uomo Donna") and in
    the list item under the index heading - then the prose that shares the most words
    with the question. Ranking all 90 paragraphs through the embedding lane timed out
    twice in a row on the board, and a timeout here is a worse answer, not a slower
    one.
    """
    if not text or len(text) <= budget or budget <= 0:
        return text
    paras = [p.strip() for p in re.split(r"\n{2,}", text) if len(p.strip()) >= 40]
    if len(paras) < 3:
        return text[:budget * 2]
    chunks, i = [], 0
    while i < len(paras):
        if paras[i].startswith("#") and i + 1 < len(paras):
            chunks.append(paras[i] + "\n\n" + paras[i + 1])
            i += 2
        else:
            chunks.append(paras[i])
            i += 1
    picked, used = [], 0
    heads = [k for k, c in enumerate(chunks) if c.startswith("#")]
    body = sorted((k for k in range(len(chunks)) if k not in heads),
                  key=lambda k: -_overlap(question, chunks[k]))
    for k in heads + body:
        if used + len(chunks[k]) > budget:
            continue
        picked.append(k)
        used += len(chunks[k])
        if used >= budget * 0.9:
            break
    if not picked:
        return text[:budget]
    return "\n\n".join(chunks[k] for k in sorted(picked))


def compact_pages(messages: list[dict], question: str, limit: int = PAGE_EXCERPT_CHARS) -> int:
    """Replace every oversized page read with its relevant excerpt, in place."""
    ids = set()
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "assistant":
            for cid, name in WR.names_of(m).items():
                if any(name.endswith(r[0]) for r in WR.READERS):
                    ids.add(cid)
    if not ids or limit <= 0:
        return 0
    done = 0
    for m in messages:
        if not isinstance(m, dict) or str(m.get("tool_call_id")) not in ids:
            continue
        content = m.get("content")
        if not isinstance(content, str) or len(content) <= limit * 2:
            continue
        chosen = select_excerpt(content, question, limit)
        if chosen and len(chosen) < len(content):
            m["content"] = chosen
            done += 1
    return done


# --------------------------------------------------------- query expansion (web) ---
# Measured on the board, 10 Dec 2026: "quale smartwatch nel 2026 misura anche la
# pressione del sangue?" returns six no-name models from an Italian affiliate guide,
# while the same question asked in English returns the international coverage that
# names Huawei. The 4B writes the two queries in 12-14 s and the router emits the
# searches itself, which also removes the tool model's own 24 s tool turn.
EXPAND = os.environ.get("ROUTER_QUERY_EXPAND", "1") == "1"
# The expansion runs before any search, so a cold `tool` tier would make the question
# pay a model load (~40-60 s on the board) to save a query. Past this bound the turn
# falls back to the model's own tool call, which is what it did before the expansion.
EXPAND_TIMEOUT = float(os.environ.get("ROUTER_EXPAND_TIMEOUT", "25"))
EXPAND_PROMPT = (
    "Sei un motore di ricerca. Scrivi 2 query di ricerca brevi e diverse fra loro per "
    "rispondere alla domanda: una in italiano e una in inglese. Scrivi solo le query, "
    "una per riga, senza numeri e senza spiegazioni.\n\nDomanda: %s"
)


def expand_queries(question: str, n: int = 2) -> list[str]:
    """Up to `n` search queries written by the tool tier, or [] when it cannot."""
    payload = {"model": "tool", "max_tokens": 80, "temperature": 0.3,
               "messages": [{"role": "user", "content": EXPAND_PROMPT % question[:400]}],
               "chat_template_kwargs": {"enable_thinking": False}}
    try:
        out = upstream_json("/v1/chat/completions", payload, timeout=EXPAND_TIMEOUT)
        text = out["choices"][0]["message"].get("content") or ""
    except Exception as exc:
        log("expand: query generation failed after %.0fs (%s), using the model's own turn"
            % (EXPAND_TIMEOUT, exc))
        return []
    queries = []
    for line in text.splitlines():
        line = line.strip(" -*\t\"'")
        if len(line) < 8 or line.lower().startswith(("query", "domanda")):
            continue
        if line.lower() in [q.lower() for q in queries]:
            continue
        queries.append(line[:120])
    if len(queries) < n:
        log("expand: only %d usable query/queries, using the model's own turn"
            % len(queries))
        return []
    log("expand: %r" % (queries[:n],))
    return queries[:n]


def cap_tool_results(messages: list[dict], limit: int = TOOL_RESULT_MAX_CHARS,
                     keep_ids: set | None = None,
                     read_limit: int = 0) -> int:
    """Trim `role: tool` payloads in place; returns how many were cut.

    Nothing is invented: a head/tail excerpt plus an explicit marker, so the model
    knows text is missing and can ask the tool again with a narrower query.
    `keep_ids` are replies the router itself has to parse (find_tool returns
    JSON schemas): a cut there is not a narrower prompt, it is an unparsable one.
    A `browser_evaluate` reply is compacted instead of cut: a cut destroys the JSON
    the research plan extracts products from (see `compact_browser_result`).
    """
    if limit <= 0:
        return 0
    keep_ids = keep_ids or set()
    cut = 0

    def _cap(value):
        nonlocal cut
        if not isinstance(value, str) or len(value) <= limit:
            return value
        compact = compact_browser_result(value)
        if compact is not None:
            cut += 1
            return compact
        head = int(limit * 0.8)
        tail = limit - head
        cut += 1
        return ("%s\n\n[... %d characters cut by the router: re-run the tool with a "
                "narrower query if the missing part matters ...]\n\n%s"
                % (value[:head], len(value) - limit, value[-tail:]))

    # Which reply came from a reader: tool messages carry only the call id, so the
    # names come from the assistant turns that requested them.
    reader_ids = set()
    if read_limit > 0:
        for m in messages:
            if isinstance(m, dict) and m.get("role") == "assistant":
                for cid, name in WR.names_of(m).items():
                    if any(name.endswith(r[0]) for r in WR.READERS):
                        reader_ids.add(cid)

    base = limit
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ("tool", "function"):
            continue
        if str(m.get("tool_call_id")) in keep_ids:
            continue
        if read_limit > 0 and str(m.get("tool_call_id")) in reader_ids:
            limit = max(limit, read_limit)
        content = m.get("content")
        if isinstance(content, str):
            m["content"] = _cap(content)
        elif isinstance(content, list):
            for chunk in content:
                if isinstance(chunk, dict) and chunk.get("type") == "text":
                    chunk["text"] = _cap(chunk.get("text"))
        limit = min(limit, base)
    return cut


# ------------------------------------------------- tool-call history hygiene ---
# llama.cpp re-renders the WHOLE conversation through the model's chat template on
# every request (`--jinja`), and that render parses `arguments` of every assistant
# tool_call already in the history. A call left truncated by a turn that hit
# max_tokens (`finish_reason: "length"`) therefore does not fail once: it fails on
# every later request, in milliseconds and before any token is generated, with
# `json.exception.parse_error.101` coming straight from the C++ side (measured on
# 29 Nov 2026 with `{"query":"Candy asciugatrice a pompa di calore ... 50 cm 202`:
# HTTP 500 at 13-66 ms, identical on all 3 retries; the same history with `{}`
# answered normally). llama.cpp hands that broken call back with a 200 on the turn
# that produced it, so the client stores it and the conversation is dead from the
# next turn on. The client cannot be expected to notice; closing the string here is
# the last chance, and it also heals sessions already broken.
_ARG_CLOSERS = ('"}]}', '"]}', '"}}', '"}', ']}', '}}', "}")


def arguments_ok(args) -> bool:
    """True when `arguments` is the JSON object llama.cpp can re-render."""
    try:
        return isinstance(json.loads(args), dict)
    except Exception:
        return False


def close_arguments(raw: str) -> str | None:
    """Finish an object the model cut short; None when nothing sensible closes it.

    Only the delimiters are added — the last value stays exactly what the model
    wrote (a truncated query is still a query), nothing is invented.
    """
    text = raw.strip()
    if not text.startswith("{"):
        return None
    for suffix in _ARG_CLOSERS:
        try:
            json.loads(text + suffix)
            return text + suffix
        except Exception:
            continue
    return None


def sanitize_tool_calls(messages: list[dict]) -> int:
    """Give every `tool_calls[i].function.arguments` valid JSON, in place.

    Returns how many were changed. Covers the legacy `function_call` shape too
    (some templates render it the same way) and an `arguments` sent as an object
    instead of a string, which clients do produce.
    """
    fixed = 0
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        calls = []
        if isinstance(m.get("tool_calls"), list):
            calls.extend(m["tool_calls"])
        if isinstance(m.get("function_call"), dict):
            calls.append({"function": m["function_call"]})
        for call in calls:
            fn = call.get("function") if isinstance(call, dict) else None
            if not isinstance(fn, dict) or "arguments" not in fn:
                continue
            args = fn.get("arguments")
            if isinstance(args, dict):
                fn["arguments"] = json.dumps(args, ensure_ascii=False)
                fixed += 1
                continue
            if isinstance(args, str) and arguments_ok(args):
                continue
            repaired = close_arguments(args) if isinstance(args, str) else None
            fn["arguments"] = repaired if repaired else "{}"
            fixed += 1
            if repaired:
                log("closed the truncated arguments of %r in the history (%d chars)"
                    % (fn.get("name") or "?", len(args)))
            else:
                log("blanked unparseable arguments of %r in the history"
                    % (fn.get("name") or "?"))
    return fixed


# ------------------------------------------------------ text tool-call repair ---
# A client can strip `tools` on its own synthesis turn, and a chat template can
# regress; llama.cpp then passes the model's native
# `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>` block
# through as ordinary `content`. Measured on Open WebUI 28 Nov: it is shown as
# text, nothing is executed, the run dies with usage.incomplete. The router knows
# which tools the conversation is allowed to call, so it can turn that dead end
# back into a real call — streaming included, where the markup arrives as ordinary
# content deltas and the first chars have to be held back until it is decided.
REPAIR_TEXT_CALLS = os.environ.get("ROUTER_REPAIR_TEXT_CALLS", "1") == "1"
TEXT_CALL_RE = re.compile(r"<tool_call>\s*([^\s<]+)\s*(.*?)</tool_call>", re.S)
TEXT_ARG_RE = re.compile(
    r"<arg_key>\s*(.*?)\s*</arg_key>\s*<arg_value>\s*(.*?)\s*</arg_value>", re.S)


def tool_names_used(messages: list[dict]) -> set:
    """Tool names already called in this conversation (native or legacy shape)."""
    names = set()
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        for call in message.get("tool_calls") or []:
            if isinstance(call, dict):
                fn = call.get("function") or {}
                if fn.get("name"):
                    names.add(str(fn["name"]))
        if message.get("role") == "function" and message.get("name"):
            names.add(str(message["name"]))
    return names


# The one sentence the tool turn gets when the router has already decided a tool
# is needed. The 1.2B obeys `tool_choice=function` for most phrasings but refuses
# some (measured 8 Dec 2026: "Qual è il prezzo attuale del Bitcoin in euro?" ->
# 192 tokens of "I don't have access to real-time data" and no call, while the
# same model calls web_search for "Cerca il prezzo…" or the English form). The
# chat template accepts exactly one system turn (two -> HTTP 400), so the line is
# MERGED into the leading system message, never appended as a second turn and
# never added after the user turn (both derail this template, 0/5 measured).
FORCE_NUDGE = ("Use the provided tool to answer this request; do not answer from "
               "memory. Emit the tool call now.")


def force_nudge(messages: list) -> list:
    """Lead the conversation with FORCE_NUDGE, keeping a single system turn."""
    out = list(messages or [])
    if out and isinstance(out[0], dict) and out[0].get("role") == "system":
        first = dict(out[0])
        content = first.get("content")
        text = content if isinstance(content, str) else ""
        if FORCE_NUDGE not in text:
            first["content"] = (FORCE_NUDGE + " " + text).strip()
            out[0] = first
        return out
    return [{"role": "system", "content": FORCE_NUDGE}] + out


# Intents where exactly one tool is right. The policy layer picks the tool, the
# 1.2B model only fills the arguments — measured on our 9-case battery, a 1.2B
# tool model asked for the weather calls `telegram_send_message` when both
# schemas are visible, and a memory instruction emits no call at all.
FORCE_RULES = (
    (re.compile(r"\b(ricordat\w*|ricordati|memorizz\w*|salva (?:pure |questo |che )?)\b", re.I),
     ("save_memory", "memory", "add_memory", "chroma_add_documents")),
    (re.compile(r"\b(meteo|tempo (?:fa|previsto)|che tempo|temperatura|piove|nevica)\b", re.I),
     ("get_weather", "weather", "forecast")),
    # The vector store wins over a generic "cerca": "cerca nel vector db" is a
    # memory query, and on the 9-case battery the generic rule sent it to the web.
    (re.compile(r"\b(vector(?:\s*db| store)?|vettoriale|chroma|memoria semantica|"
                r"embeddings?|indice semantico|collection|collezione)\b", re.I),
     ("query_vector_db", "query_documents", "chroma_query_documents", "search_memory")),
    (re.compile(r"\b(leggi (?:la pagina|il link|questo url)|apri https?://)\b", re.I),
     ("web_url_read", "read_url", "fetch_url")),
    # Fresh facts (price, news, "who is") belong to the web, never to memory.
    (re.compile(r"\b(cerca|cercami|search|trova (?:sul web|online)|chi è|cos'è|"
                r"prezzo|quotazione|notizie|ultime|news|attuale)\b", re.I),
     ("web_search", "search_web", "search")),
    # A buying question without the word "cerca" is still a web question, and the
    # 4B reads it as one often enough to be unpredictable. Measured on Open WebUI,
    # 10 Dec 2026: "quale smartwatch nel 2026 misura anche la pressione del sangue?"
    # called web_search on one run and answered in prose (-> refusal) on the next.
    # The nouns are listed because "il migliore approccio" is not a purchase.
    (re.compile(r"\b(?:quale|quali|miglior[ei])\b[^.?!]{0,60}\b(?:nel|per il|del)\s+20[2-9]\d\b", re.I),
     ("web_search", "search_web", "search")),
    (re.compile(r"\b(miglior[ei]?\s+(?:smartwatch|telefon\w*|tablet|tv|notebook|"
                r"frigorifer\w*|lavatric\w*|asciugatric\w*|lavastoviglie|cuffie|auto)|"
                r"quale\s+(?:smartwatch|modello|telefon\w*|tablet|tv|notebook|"
                r"frigorifer\w*|lavatric\w*|asciugatric\w*|cuffie)|"
                r"sul mercato|consigli[oi]?\s+(?:per\s+)?(?:l'acquisto|un[ao]?\s+\w+)|"
                r"conviene\s+(?:comprare|prendere))\b", re.I),
     ("web_search", "search_web", "search")),
)


def force_tool(tools: list, text: str) -> str | None:
    """Return the name of the one tool this intent is known to need, if present.

    Matching is done on the suffix so it works with the MCP gateway's prefixed
    names (`mcp-tools-lite_web_search`) as well as a client's bare ones.
    """
    if not text:
        return None
    for pattern, suffixes in FORCE_RULES:
        if not pattern.search(text):
            continue
        for tool in tools or []:
            fn = tool.get("function") or tool
            name = str(fn.get("name") or "")
            if any(name == s or name.endswith("_" + s) for s in suffixes):
                return name
    return None


def schema_tools(body: dict) -> set:
    """Tool names the client can execute *right now* (the schema only, no history).

    `known_tools` also includes names seen in the history, which is right for
    repairing a text call but wrong for judging a call: a hallucinated name that
    already sits in the history would otherwise validate itself.
    """
    names = set()
    for entry in body.get("tools") or []:
        fn = (entry or {}).get("function") or {}
        if isinstance(fn.get("name"), str):
            names.add(fn["name"])
    for entry in body.get("functions") or []:
        if isinstance(entry, dict) and isinstance(entry.get("name"), str):
            names.add(entry["name"])
    return names


def known_tools(body: dict) -> set:
    """Tool names this conversation may call: the schema, plus what it already did."""
    names = set()
    for entry in body.get("tools") or []:
        fn = (entry or {}).get("function") or {}
        if isinstance(fn.get("name"), str):
            names.add(fn["name"])
    for entry in body.get("functions") or []:
        if isinstance(entry, dict) and isinstance(entry.get("name"), str):
            names.add(entry["name"])
    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            continue
        for call in m.get("tool_calls") or []:
            fn = (call or {}).get("function") or {}
            if isinstance(fn.get("name"), str):
                names.add(fn["name"])
    return names


# A 1.2B invents plausible tool names even under `tool_choice=function` (measured
# 30 Nov 2026: the daily-dryers automation emitted `research` for a forced
# `mcp-tools-lite_web_search`, Open WebUI answered "Tool research not found", and
# the synthesis turn then wrote a manual guide instead of searching). The names
# below are the ones this model actually reaches for; each maps to the real tool
# it means, and the remap only happens when the arguments fit that tool's schema.
ALIASES = {
    "research": ("search_and_read", "web_search", "search_web"),
    "websearch": ("web_search", "search_and_read"),
    "search": ("web_search", "search_and_read"),
    "google": ("web_search",),
    "fetch": ("web_url_read", "read_url"),
    "read_url": ("web_url_read",),
    "open_url": ("web_url_read",),
    "browse": ("web_url_read", "navigate_page"),
    "calculator": ("math_eval", "calculate"),
    "calc": ("math_eval", "calculate"),
    "compute": ("math_eval",),
    "telegram": ("send_message",),
    "send": ("send_message",),
    "message": ("send_message",),
    "memory": ("chroma_query_documents", "query_vector_db"),
    "vector": ("chroma_query_documents", "query_vector_db"),
    "recall": ("chroma_query_documents",),
    "shell": ("openterminal_run", "terminal_run"),
    "terminal": ("openterminal_run", "terminal_run"),
    "run_command": ("openterminal_run", "terminal_run"),
    "file": ("openterminal_file", "terminal_file"),
    "image": ("read_image",),
    "ocr": ("read_image",),
}
NOT_FOUND_RE = re.compile(r'Tool\s+["`\']?([\w.:-]+)["`\']?\s+not found', re.I)


def schemas_of(tools: list) -> dict:
    """{name: parameters schema} for the client's tool surface."""
    out = {}
    for entry in tools or []:
        fn = (entry or {}).get("function") or entry or {}
        name = fn.get("name")
        if isinstance(name, str):
            params = fn.get("parameters") or fn.get("inputSchema") or {}
            out[name] = params if isinstance(params, dict) else {}
    return out


def metatool_pair(tools: list, names: set) -> set:
    """`names`, plus the other half of the meta-tool pair when one half is in it.

    `find_tool` discovers a capability and `run_tool` executes it: the surface
    the router drives needs BOTH, and they are picked by the same short list.
    Measured on the board, 8 Dec 2026: with the embedder timing out, the tool
    ranking went lexical, the forced schema was `find_tool` and the single
    companion slot went to a flat tool — the model asked `find_tool`, got the
    capability back, had no `run_tool` to call it with, and answered in prose.
    Three math cases of the MCP battery read 0/4 with numerically right answers.
    One half of a pair is never a surface.
    """
    keep = set(names or ())
    find = MT.suffix_name(tools, "find_tool")
    run = MT.suffix_name(tools, "run_tool")
    if find in keep and run:
        keep.add(run)
    if run in keep and find:
        keep.add(find)
    return keep


def _base(name: str) -> str:
    """`mcp-tools-lite_web_search` -> `web_search` (the client prefix is arbitrary)."""
    low = name.lower()
    for known in ALIASES:
        if low == known or low.endswith("_" + known):
            return known
    return name.rsplit("_", 1)[-1] if "_" in name else name


def resolve_name(name: str, schemas: dict) -> str | None:
    """The real schema name this (possibly invented) name refers to."""
    if name in schemas:
        return name
    base = _base(name)
    for real in schemas:
        if real == base or real.endswith("_" + base) or base.endswith("_" + real.rsplit("_", 1)[-1]):
            return real
    for candidate in ALIASES.get(base, ()):
        for real in schemas:
            if real == candidate or real.endswith("_" + candidate):
                return real
    return None


def strip_failed_calls(messages: list, allowed: set) -> int:
    """Drop calls that name a tool the client cannot execute, and their replies.

    Two shapes: a name absent from the schema (`research`) and a client error
    message (`Tool "research" not found.`). Keeping either poisons the next turn:
    the history then "proves" a tool exists, and the synthesizer describes the
    failure instead of doing the work.
    """
    if not allowed:
        return 0
    failed = set()
    # Pass 1: a client that answered "Tool X not found" names the call to drop.
    for message in messages or []:
        if isinstance(message, dict) and message.get("role") == "tool":
            text = message.get("content") if isinstance(message.get("content"), str) else ""
            if NOT_FOUND_RE.search(text or ""):
                failed.add(str(message.get("tool_call_id")))
    # Pass 2: names no schema can execute.
    for message in messages or []:
        if isinstance(message, dict):
            for call in message.get("tool_calls") or []:
                if isinstance(call, dict) and \
                        ((call.get("function") or {}).get("name") or "") not in allowed:
                    failed.add(str(call.get("id")))
    if not failed:
        return 0
    kept, removed = [], 0
    for message in messages or []:
        if not isinstance(message, dict):
            kept.append(message)
            continue
        if message.get("role") == "tool" and str(message.get("tool_call_id")) in failed:
            removed += 1
            continue
        calls = [c for c in (message.get("tool_calls") or []) if isinstance(c, dict)]
        if calls:
            good = [c for c in calls if str(c.get("id")) not in failed]
            if not good:
                removed += 1
                continue
            if len(good) != len(calls):
                # A call left without its reply breaks the template, so both go.
                removed += 1
                message["tool_calls"] = good
        kept.append(message)
    if removed:
        messages[:] = kept
    return removed


def coerce_calls(message: dict, schemas: dict, forced: str | None) -> int:
    """Rename or drop the tool calls of one assistant message, in place.

    Returns the number of calls changed. A call whose arguments fit a real
    schema (the forced one, or the tool its name maps to) is renamed; anything
    else is dropped, because forwarding it ends with the client refusing to run
    it and the whole turn degrading to prose.
    """
    calls = message.get("tool_calls")
    if not isinstance(calls, list) or not calls:
        return 0
    changed, keep = 0, []
    for call in calls:
        if not isinstance(call, dict):
            continue
        fn = call.get("function") or {}
        name = str(fn.get("name") or "")
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except Exception:
            args = None
        target = resolve_name(name, schemas) if name else None
        if target is None and forced and forced in schemas:
            target = forced
        clean = MT.validate_args(schemas.get(target) or {}, args) if target else None
        if target is None or clean is None:
            log("dropped tool call %r: no schema among %s accepts its arguments"
                % (name or "?", ", ".join(sorted(schemas)[:6])))
            changed += 1
            continue
        if target != name:
            log("remapped tool call %r -> %r" % (name, target))
            fn["name"] = target
            changed += 1
        # A client path (`/app/backend/data/uploads/...`) exists only inside the
        # client container: rewrite it to the shared tree the MCP children
        # mount, or `read_image` answers "File not found" (measured).
        mapped = FILES.rewrite_args(str(target or name), clean)
        if mapped != clean:
            log("rewrote file path(s) in %s: %s" % (target or name,
                  json.dumps(mapped, ensure_ascii=False)[:200]))
            clean = mapped
            changed += 1
        if clean != args:
            fn["arguments"] = json.dumps(clean, ensure_ascii=False)
            changed += 1
        call["function"] = fn
        keep.append(call)
    if keep:
        message["tool_calls"] = keep
    else:
        message.pop("tool_calls", None)
        if not str(message.get("content") or "").strip():
            message["content"] = ""
    return changed


def _arg_value(raw: str):
    """`<arg_value>10</arg_value>` is the number 10; anything else stays a string."""
    try:
        return json.loads(raw)
    except Exception:
        return raw


def parse_text_calls(text: str, allowed: set):
    """(calls, leftover) out of the model markup; calls is None when there is none.

    Only names the conversation already knows are accepted: the point is to
    rescue a call the server failed to parse, not to invent one for a chat that
    never had tools.
    """
    if not isinstance(text, str) or "<tool_call>" not in text:
        return None, text
    calls = []
    for match in TEXT_CALL_RE.finditer(text):
        name = match.group(1).strip()
        if not name or name not in allowed:
            continue
        args = {}
        for key, value in TEXT_ARG_RE.findall(match.group(2) or ""):
            args[key.strip()] = _arg_value(value.strip())
        digest = hashlib.sha1(("%s:%s" % (name, json.dumps(args, sort_keys=True)))
                              .encode()).hexdigest()[:24]
        calls.append({"id": "call_" + digest, "type": "function",
                      "function": {"name": name,
                                   "arguments": json.dumps(args, ensure_ascii=False)}})
    if not calls:
        return None, text
    return calls, TEXT_CALL_RE.sub("", text).strip()


def repair_message(message: dict, allowed: set) -> bool:
    """Rewrite `content` markup into `tool_calls` in place. True if it fired."""
    if not isinstance(message, dict) or message.get("tool_calls"):
        return False
    calls, leftover = parse_text_calls(message.get("content"), allowed)
    if not calls:
        return False
    message["tool_calls"] = calls
    message["content"] = leftover
    return True


class TextCallSniffer:
    """Holds the first content chars of an SSE message until it knows what they are.

    A leaked call starts at the very beginning of `content` and arrives as many
    ordinary deltas, so those deltas cannot be forwarded while they may still
    turn out to be a call. The hold is one short prefix, once per message.
    """

    MARK = "<tool_call>"

    def __init__(self, allowed: set):
        self.allowed = allowed
        self.state = "sniff"       # sniff -> pass, or sniff -> collect -> pass
        self.held = ""
        self.calls = None

    def feed(self, text: str) -> str:
        """The part of `text` that may go out now."""
        if self.state == "pass":
            return text
        self.held += text
        while True:
            if self.state == "sniff":
                probe = self.held.lstrip()
                if not probe:
                    return ""
                if probe.startswith(self.MARK):
                    self.state = "collect"
                    continue
                if len(probe) <= len(self.MARK) and self.MARK.startswith(probe):
                    return ""
                out, self.held, self.state = self.held, "", "pass"
                return out
            if self.state == "collect":
                if "</tool_call>" not in self.held:
                    return ""
                calls, leftover = parse_text_calls(self.held, self.allowed)
                if not calls:
                    out, self.held, self.state = self.held, "", "pass"
                    return out
                self.calls, self.held, self.state = calls, "", "pass"
                return leftover
            return text

    def pending(self) -> str:
        """Whatever is still held (a truncated markup) — flush at end of message."""
        out, self.held = self.held, ""
        return out

    def take(self):
        calls, self.calls = self.calls, None
        return calls


def answer_ceiling(body: dict, route: str) -> None:
    """Give a route a ceiling on the answer when the client named none.

    llama.cpp reads a missing `max_tokens` as -1, i.e. generate until the
    context is full. On a shared two-core board a looping 1.7B then holds the
    only slot for minutes (measured: 2359 tokens, 262 s, one question). The
    client's own cap always wins; this only fills a hole.
    """
    if any(isinstance(body.get(f), int) for f in ("max_tokens", "max_completion_tokens")):
        return
    cap = ANSWER_MAX_TOKENS.get(route)
    if cap:
        body["max_tokens"] = cap


def apply_route_knobs(body: dict, route: str, why: str = "") -> dict:
    """Per-route sampling knobs: thinking budget, a token floor, a temperature floor."""
    msgs = body.get("messages") or []
    # Qwen3.5 thinks by default. Every route except `reason` wants the answer,
    # not the monologue, so the template switch is set here (before the early
    # returns) and `normalize_reasoning` is told to preserve it.
    if route != "reason" and str(body.get("model", "")).strip().lower() in QWEN35_MODELS:
        body.setdefault("chat_template_kwargs", {})["enable_thinking"] = False
    if wants_json(body):
        # A JSON value shares max_tokens with the thought block; see
        # JSON_MIN_MAX_TOKENS. Applied before the per-route branches because
        # every one of them can return early.
        fields = ([f for f in ("max_tokens", "max_completion_tokens") if f in body]
                  or ["max_tokens"])
        for field in fields:
            value = body.get(field)
            if not isinstance(value, int) or value < JSON_MIN_MAX_TOKENS:
                body[field] = JSON_MIN_MAX_TOKENS
    if route == "synth":
        # The synthesis turn is a fidelity job. The RAG model was trained on
        # question + context, is not a tool caller and has no thinking mode, so
        # the schemas go away (they are 600-7600 prompt tokens of noise here) and
        # the sampling is cold. The token floor matters: a client that capped the
        # answer at 120 tokens would cut the evidence walk in half.
        body.pop("tools", None)
        body.pop("tool_choice", None)
        body["temperature"] = SYNTH_TEMPERATURE
        # Qwen3 thinks by default; with a 400-token cap the whole budget went into
        # the thought block and the answer came back empty (measured).
        body["reasoning_budget_tokens"] = 0
        body.setdefault("chat_template_kwargs", {})["enable_thinking"] = False
        fields = [f for f in ("max_tokens", "max_completion_tokens") if f in body] or ["max_tokens"]
        for field in fields:
            value = body.get(field)
            if not isinstance(value, int) or value < SYNTH_MIN_TOKENS:
                body[field] = SYNTH_MIN_TOKENS
        return body
    if route == "extract":
        body["temperature"] = 0
        # This branch returns early, so it cannot wait for the shared budget block
        # below: an extractor that inherited the assistant ceiling (96) would spend
        # its 4 k window thinking instead of copying fields.
        if "reasoning_budget_tokens" not in body and "thinking_budget_tokens" not in body:
            body["reasoning_budget_tokens"] = ROUTE_BUDGET["extract"]
        answer_ceiling(body, route)
        return body
    if route == "reason":
        # The reasoning route turns thinking on per request. Without it a small
        # model asked to prove something guesses, which is the "inventa le
        # cose" complaint verbatim. Budget 256 stays the measured default.
        body.setdefault("chat_template_kwargs", {})["enable_thinking"] = True
        fields = [f for f in ("max_tokens", "max_completion_tokens") if f in body] or ["max_tokens"]
        for field in fields:
            value = body.get(field)
            if not isinstance(value, int) or value < REASON_MIN_MAX_TOKENS:
                body[field] = REASON_MIN_MAX_TOKENS
    guarded = False
    if route in ("tools", "deep") and body.get("tools") and TOOL_LOOP_MAX_RESULTS > 0:
        used = tool_result_count(msgs)
        if used >= TOOL_LOOP_MAX_RESULTS:
            # Enough evidence: answer with it — but keep the schemas. Dropping
            # them (or tool_choice:"none", which the server turns into the same
            # thing) is what leaks the native `<tool_call>` markup into `content`
            # and kills the client's run; see TOOL_LOOP_MAX_RESULTS. The ask goes
            # in a message at the END of the conversation, so the cached prefix
            # stays byte-identical and only the new line is prefilled.
            note = LOOP_GUARD_NOTE % used if "%d" in LOOP_GUARD_NOTE else LOOP_GUARD_NOTE
            body["messages"] = list(msgs) + [{"role": "user", "content": note}]
            if body.get("tool_choice") in ("required", "any"):
                body["tool_choice"] = "auto"
            guarded = True
            log("loop guard: %d tool results already, answering with the schemas kept" % used)
    synth = route == "tools" and (guarded or awaiting_tool_answer(msgs))
    if synth:
        # Budget is only injected when the client has not chosen one, same rule as
        # every other route.
        if "reasoning_budget_tokens" not in body and "thinking_budget_tokens" not in body:
            body["reasoning_budget_tokens"] = TOOLS_SYNTH_BUDGET
    if synth and TOOLS_GROUNDING and not guarded:
        # Measured with scripts/factcheck.py on 28 Nov (replayed web_search turns): the
        # incumbent MoE called the tool AGAIN in 3 of 7 grounded items instead of
        # answering from the result it already had, and when it did answer it overrode
        # the result with its memory ("nel 1991 conduceva La ruota della fortuna",
        # contradicted by the snippet in the same turn). One appended user message —
        # the mechanism the loop guard already uses, so the cached prefix survives —
        # is the cheapest lever that does not cost a bigger model.
        if not (msgs and str(msgs[-1].get("content", "")).strip() == TOOLS_GROUNDING_NOTE):
            body["messages"] = list(msgs) + [{"role": "user", "content": TOOLS_GROUNDING_NOTE}]
            log("grounding note appended on the synthesis turn")
    if route == "tools" or (route == "deep" and body.get("tools")):
        # A cold sampler (0.2, the usual client default) collapses this model onto the
        # prose continuation instead of the tool-call branch: measured on the 7-case
        # battery at seed 1234, temperature 0.2 scored 5/7 identically on budgets
        # 32/64/96/192, while 0.6 scored 7/7 at budget 32 — the Telegram case emitted
        # no call at all and the joke case called web_search. So raise, never lower:
        # a client that asks for 0.8 or 1.0 keeps it.
        #
        # The synthesis turn is the opposite job. There the call is already made and
        # what is being graded is fidelity to the evidence, and 0.6 is exactly what
        # makes a small model drift off the snippet (scripts/factcheck.py, 28 Nov:
        # the same items at 0.2 vs 0.6). So the floor stays on the CALL turn only, and
        # the answer turn gets a ceiling instead — 0 disables it.
        temp = body.get("temperature")
        if synth and TOOLS_ANSWER_TEMPERATURE > 0:
            if isinstance(temp, (int, float)) and temp > TOOLS_ANSWER_TEMPERATURE:
                body["temperature"] = TOOLS_ANSWER_TEMPERATURE
                log("lowered temperature %.2f -> %.2f on the answer turn"
                    % (float(temp), TOOLS_ANSWER_TEMPERATURE))
            elif temp is None:
                # A client that sends no temperature (Open WebUI does exactly that
                # unless the user moved the slider) would otherwise be sampled at the
                # server default, i.e. the 0.6-0.8 this turn is being protected from.
                body["temperature"] = TOOLS_ANSWER_TEMPERATURE
                log("set temperature %.2f on the answer turn (client sent none)"
                    % TOOLS_ANSWER_TEMPERATURE)
        elif isinstance(temp, (int, float)) and temp < TOOLS_MIN_TEMPERATURE:
            body["temperature"] = TOOLS_MIN_TEMPERATURE
            log("raised temperature %.2f -> %.2f on a tool turn"
                % (float(temp), TOOLS_MIN_TEMPERATURE))
        # Only raise a ceiling the client actually set; never introduce a second
        # token-limit field next to one that is already there.
        fields = [f for f in ("max_tokens", "max_completion_tokens") if f in body] or ["max_tokens"]
        for field in fields:
            value = body.get(field)
            if not isinstance(value, int) or value < TOOLS_MIN_MAX_TOKENS:
                body[field] = TOOLS_MIN_MAX_TOKENS
    # The answer ceiling comes before the budget block: the tight-cap rule reads
    # the caps that are on the body, and this is where the body gets one.
    answer_ceiling(body, route)
    # One explicit thinking ceiling for every route. A missing entry used to mean
    # "send nothing", which llama.cpp reads as unrestricted (-1): that is how a
    # greeting came to spend 136 tokens of thought and a 30-token client cap came
    # back empty (see DEFAULT_ROUTE_BUDGET). The client's max_tokens stays the
    # contract: when it cannot hold the thought plus a one-liner, the thought is
    # what gives way, down to TIGHT_CAP_BUDGET -- never to 0, which the chat model
    # answers with a rambling monologue instead of a refusal or a short answer.
    if "reasoning_budget_tokens" not in body and "thinking_budget_tokens" not in body:
        budget = reason_budget(why)
        if budget is None and route == "reason" and complexity_of(why) == "low":
            budget = LOW_COMPLEXITY_BUDGET
        # A summarization is a restatement, not a deduction: 96 tokens of
        # thought on `assistant` buy a plan the answer does not use. The turn
        # still thinks (32 keeps the chat model from leaking its monologue into
        # `content`), it just does not think for a minute first.
        if budget is None and why == "summarize-long":
            budget = LOW_COMPLEXITY_BUDGET
        if budget is None:
            budget = ROUTE_BUDGET.get(route, DEFAULT_ROUTE_BUDGET)
        caps = [body[f] for f in ("max_tokens", "max_completion_tokens")
                if isinstance(body.get(f), int)]
        if caps and min(caps) < budget + ASSISTANT_ANSWER_MIN:
            tight = min(budget, TIGHT_CAP_BUDGET)
            if tight < budget:
                log("tight cap %d leaves no room for thought %d: budget %d (route=%s)"
                    % (min(caps), budget, tight, route))
            budget = tight
        body["reasoning_budget_tokens"] = budget
    return body


def session_key(headers, body: dict, client_ip: str) -> str:
    sid = headers.get("X-Session-Id")
    if sid:
        return "sid:" + sid
    msgs = body.get("messages") or []
    first_user = ""
    for m in msgs:
        if m.get("role") == "user":
            first_user = message_text([m])[:400]
            break
    seed = (first_user or "") + "\x00" + client_ip
    return "h:" + hashlib.sha1(seed.encode()).hexdigest()[:16]


def looks_deep(text: str) -> bool:
    """A request worth 3.5x the latency: long *and* asking for reasoning.

    Dormant with a single text model (DEEP_ENABLED=0): it exists so a future
    second tier can be reached without a code change. Short prompts would never
    be escalated anyway — at 2.8 tok/s a thinking pass costs 40 s before the first
    word, and a one-liner does not need it. The thresholds match the `deep` rule
    in _decide_cold.
    """
    if not DEEP_ENABLED or not text:
        return False
    if not (REASON_RE.search(text) or TECH_RE.search(text)):
        return False
    return len(text) > DEEP_MIN_CHARS or len(text.split()) >= DEEP_MIN_WORDS


def decide(body: dict, headers, client_ip: str) -> tuple[str, str]:
    """Return (route, reason)."""
    msgs = body.get("messages") or []
    text = message_text(msgs)
    key = session_key(headers, body, client_ip)

    # A session that already went deep stays there. With one text model this is
    # just a remembered route; if a second tier returns, a switch would cost
    # ~100 s of reload plus the prompt cache, and a follow-up ("ok, e il caso
    # n=3?") is the same job as the turn before it.
    ask = last_user_text(msgs)

    # Open WebUI's background jobs (title, tags, follow-ups) are not a
    # conversation: they are a `### Task:` block over a transcript. The router
    # used to answer them with its anti-hallucination refusal (measured: HTTP
    # 200 + X-Verify: refused on a title request), which broke titles and burned
    # a turn. Let them through untouched.
    if POLICY.is_task_prompt(ask):
        return "assistant", "task"

    # A question about the thread itself is answered from the thread. Sticky is
    # a model choice; this is an instruction the answer needs (what the user
    # said, not who the assistant is), and `assistant` is where the notes live.
    # Measured 8 Dec 2026: turn five of a real thread ended "Sono un LFM
    # (Liquid Foundation Model) costruito da Liquid AI" on the sticky `fast`
    # route. Both routes run the same model, so this costs no reload.
    if POLICY.is_about_memory(ask):
        return "assistant", "memory"

    sticky = sticky_get(key)
    if sticky and not route_available(sticky):
        log("dropping sticky route %r for session %s: unreachable in this config"
            % (sticky, key[:12]))
        sticky_drop(key)
        sticky = None
    if sticky == "deep":
        return "deep", "sticky-deep"

    # 0a. an image turn goes to the vision tier even when the client attached
    #     tools: LFM3-VL handles tools (6/7 on the battery), while `rag` cannot see
    #     the picture at all -- before this branch Open WebUI's global tool
    #     injection sent every image to the text model, blind. A session
    #     that already ran tools stays where it is -- as long as it is text-only;
    #     once the transcript carries an image, only the VLM can read the turn,
    #     see 0b.
    if has_image(msgs) and not has_tool_history(msgs):
        route, reason = _decide_cold(msgs, text, body)
        sticky_put(key, route)
        return route, reason

    # 0b. agent turns win over everything else, including stickiness: a conversation
    #    that started as chitchat and now carries tools must not stay on the fast tier,
    #    and a tool loop must keep hitting the model that issued the call (it is the
    #    model that has to interpret its own tool results, and the one whose prompt
    #    cache holds the tool schema block).
    if has_tools(body) or has_tool_history(msgs):
        # An image in the transcript belongs to the only model that can see it.
        # `vision` is the one tier kept with schemas (the VLM emits calls itself),
        # so an image-bearing loop runs on the VLM end to end: the turn that
        # carries both the picture and a tool result used to fall through to
        # `synth`, and llama.cpp answered the image part with
        # `400 unsupported content[].type` (measured on the board, 2 Dec 2026).
        if has_image(msgs):
            return "vision", "image+tool-loop"
        # 0c. a tool result is in flight: this is the synthesis turn, not another
        #     planning turn. It goes to the RAG model with the evidence ledger and
        #     WITHOUT the schemas — a model trained to answer from context does not
        #     need a tool surface, and the 1.2B tool model was measured answering a
        #     weather question with `telegram_send_message` when both were visible.
        if awaiting_tool_answer(msgs) or (SYNTH_AFTER and tool_result_count(msgs) >= SYNTH_AFTER):
            return "synth", "tool-result"
        # The client stopped offering schemas but the conversation used tools:
        # nothing can be called any more, so answer with what is already known.
        if not has_tools(body):
            return "assistant", "no-tools-offered"
        # An explicit `tool_choice` outranks intent: "none" already removed the
        # schemas upstream of this call, while "required" or a named function
        # means the turn IS a call whether or not the words look like one.
        # Measured on the board, 8 Dec 2026: `tool_choice: "required"` on
        # "spiega cosa sono i gatti" was routed `assistant/llm:explain`, the
        # schemas were popped and the client got prose — its contract broken.
        if has_tools(body) and (tool_choice_required(body) or chosen_tool(body)):
            sticky_put(key, "tools")
            return "tools", "tool-choice"
        # Intent first, surface second. A schema in the request does not mean
        # this turn needs a tool: Open WebUI attaches its MCP surface to every
        # message, and the 1.2B asked "cosa sai fare?" answered with a web
        # search for "things to do at home". Meta questions, chit-chat, task
        # prompts and pure rewriting go to a text route with the schemas gone
        # (the caller pops them, see Handler.do_POST).
        if not POLICY.needs_tools(ask, msgs, body):
            route, reason = _decide_cold(msgs, text, body)
            sticky_put(key, route)
            return route, reason
        # The deep gate is judged on the last user turn, not on the concatenation:
        # Open WebUI sends a long system prompt with the tool surface on every turn,
        # so `text` is always over any length threshold and always mentions HTTP,
        # docker and tokens. That made the gate depend on how wordy the client's
        # system prompt was instead of on the question.
        ask = last_user_text(msgs)
        # A loop that has already issued a call is not re-homed. The decision is
        # made once, at the front of the loop; after that a switch is the most
        # expensive thing this router can do. `tool` is core/persistent so it is
        # not reloaded, but switching still throws away the prompt cache that
        # holds the tool-schema block: the next turn re-reads ~1.5 k tokens at
        # 14 tok/s (~107 s) instead of continuing warm. The model that wrote the
        # call is the one that has to read its result back. `deep` has no `tools`
        # capability, so a planning turn is never routed there: the precision
        # tier is reached from `_decide_cold`, i.e. only for a turn that needs no
        # tool at all.
        if sticky and has_tool_history(msgs):
            return sticky, "sticky-loop"
        # Mid-chat escalation, off unless ROUTER_DEEP_ESCALATE=1. If it is turned
        # on it must stay guarded on all four sides: the front of a turn (no tool
        # result in flight -- that model has to read its own result back), no
        # image (`deep` has no vision), the last user message itself must be the
        # deep one, and one escalation per session so a TTL expiry cannot start a
        # swap loop.
        if (DEEP_ESCALATE and sticky != "deep" and not has_tool_history(msgs)
                and not has_image(msgs) and looks_deep(ask) and not deep_seen(key)):
            sticky_put(key, "deep")
            deep_mark(key)
            log("escalating session %s: %s -> deep for this turn (3.4 tok/s here)"
                % (key[:12], sticky or "cold"))
            return "deep", "deep-escalation"
        if sticky and sticky != "tools":
            # First tool turn of a session that started elsewhere: this switch is
            # paid once per session, and it is the last one (sticky-loop holds).
            log("switching session %s: %s -> tools (tool is already resident; the "
                "prompt cache is lost)" % (key[:12], sticky))
        sticky_put(key, "tools")
        return "tools", "tools"

    if sticky:
        # A remembered route belongs to the *thread*, not to the session. It is
        # right for a turn that leans on the thread ("e quanto costa?"), wrong
        # for a fresh question that merely happens to arrive in the same one.
        # Measured on the board, 8 Dec 2026: `ciao!` put a session on `fast`
        # (budget 0), and the next, unrelated question — the three longest
        # rivers in Europe — ran there with the 16-token thought of a trivial
        # turn: 2359 tokens of self-correcting monologue in 262 s, on a question
        # the cold decision answers on `assistant` in 52 s.
        #
        # Only `fast` is re-decided. It is the chit-chat/trivia tier and the
        # cheapest place to be wrong; `assistant` and `reason` are the general
        # tiers, where a switch throws away the prompt cache of a live thread
        # for no gain, and a cold `reason` for a short follow-up is worse than
        # the tier already holding it. The cold path is free when a rule
        # decides (a greeting, a code block); it costs one classifier call only
        # when the turn is genuinely ambiguous.
        if sticky == "fast" and not POLICY.is_continuation(ask):
            route, reason = _decide_cold(msgs, text, body)
            if route != sticky:
                log("re-deciding session %s: sticky %s -> %s (%s)"
                    % (key[:12], sticky, route, reason))
                sticky_put(key, route)
                return route, reason
            return sticky, "sticky-" + reason
        return sticky, "sticky"

    route, reason = _decide_cold(msgs, text, body)
    sticky_put(key, route)
    return route, reason


def extraction_has_source(ask: str) -> bool:
    """True when the last user turn carries text to extract fields from.

    A short "json con le chiavi ..." is an answer request in JSON format, not an
    extraction: the 350M specialist invents the keys when there is nothing in
    the prompt to read (see EXTRACT_SOURCE_RE above). Long input is a document.
    """
    ask = ask or ""
    return len(ask) > EXTRACT_SOURCE_CHARS or bool(EXTRACT_SOURCE_RE.search(ask))


def _decide_cold(msgs: list[dict], text: str, body: dict) -> tuple[str, str]:
    low = text.lower().strip()
    words = len(low.split())
    # The last user turn, for the decisions that must not be made by the client's
    # system prompt: Open WebUI sends a long one on every request (it mentions
    # HTTP, docker, tokens, "optimize"), so a length or vocabulary rule read from
    # `text` would fire on the wrapper instead of on the question.
    ask = last_user_text(msgs) or text
    ask_low = (ask or "").lower().strip()
    ask_words = len(ask_low.split())

    # 1. images
    if has_image(msgs):
        if OCR_RE.search(text) or OCR_RE.search(json.dumps(msgs)[:4000]):
            return "vision-docs", "image+ocr-hint"
        return "vision", "image"

    # 2. code — judged on the turn, like rules 5 and 6 below. `text` carries
    # every earlier message, so a code block once posted kept promoting each
    # later sentence to the thinking tier: measured on the board, 8 Dec 2026,
    # "grazie mille, chiarissimo" in a thread that had a Python block left the
    # 1.7B to think for 200+ tokens and took minutes. A live code thread does
    # not need this rule to stay on `reason`: the sticky route already holds it
    # for 30 minutes, and this branch only runs when there is no remembered
    # route. The code to *answer about* is still in the prompt either way.
    if CODE_RE.search(ask):
        # asking *about* a two-line snippet is a fine job for the tiny tier; asking
        # it to *write* code is not, no matter how short the sentence is.
        tiny_ok = ask_words < 12 and len(ask) < 160 and not GENERATE_RE.search(ask)
        return ("fast", "code-short") if tiny_ok else ("reason", "code")

    # 3. reasoning / design
    # 18 words / 160 chars, not 25/200: "Spiega passo per passo come funziona il
    # protocollo TCP e perché il three-way handshake è necessario, con un esempio
    # concreto di connessione." is 24 words / 145 chars and fell through to the
    # default route, where the chat budget cut its thought and leaked it into content.
    # The length is the turn's, not the thread's: on the concatenation it is true
    # for every message after the first long one, so the threshold decided nothing.
    if (DEEP_ENABLED and REASON_RE.search(ask)
            and (ask_words >= DEEP_MIN_WORDS or len(ask) > DEEP_MIN_CHARS)):
        return "deep", "reasoning-deep"
    if REASON_RE.search(ask) and (ask_words > 18 or len(ask) > 160):
        return "reason", "reasoning"

    # 4. schema-shaped extraction -> the 350M specialist (42 tok/s, on demand),
    #    but only when the turn carries the text to extract from. A JSON output
    #    format on a question is answered by a model that has world knowledge.
    if (EXTRACT_RE.search(text) and not has_image(msgs) and "json" in text.lower()
            and extraction_has_source(ask)):
        return "extract", "extract-json"

    # 4b. summarization of a long input. Judged on the last user turn, never on
    # the concatenation: Open WebUI sends a ~1.5-3 kB system prompt on every
    # turn, so "riassumi questa frase" with a one-line body was routed to
    # `reason` (the slow thinking tier) merely because the wrapper was long.
    # Measured 7 Dec 2026: the same short request went `assistant`/default
    # without a system prompt and `reason`/summarize-long with a neutral 3.7 kB
    # one. `ask` is what the user actually wrote; a genuinely long pasted
    # document still clears the threshold on its own, and a multi-turn
    # conversation never reaches here cold (a sticky route holds it).
    # It lands on `assistant`, not `reason`: a summary is not a reasoning job,
    # and the tier is what the turn pays for. Measured on the board, 8 Dec
    # 2026, the same ~26 kB document with "riassumi": `reason` (Qwen3-1.7B,
    # thinking on, 768-token ceiling) took 428.4 s for 340 tokens, while the
    # same tier family on `chat` decodes 3-4x faster and does not spend a
    # 256-token thought on restating a document (see README, measured table).
    # The classifier already sends `summarize` to `assistant` (CLASS_ROUTES);
    # this rule was the only place that promoted it to the thinking tier.
    if SUMMARY_RE.search(ask) and (len(ask) > 2500 or len(ask.split()) > 400):
        return "assistant", "summarize-long"

    # Rules 5 and 6 are about the *current turn*, so they read `ask` and not the
    # thread: `text` is the concatenation of every message, and judged on it a
    # thread that once said "ciao" is chit-chat forever. Measured on the board,
    # 8 Dec 2026: `ciao!` followed by "Quali sono i tre fiumi più lunghi
    # d'Europa?" reached step 5a through the greeting in the history and left
    # the 1.7B with a 16-token thought — 2359 tokens of self-correcting
    # monologue, 262 s, where the same question alone is `assistant` in 52 s.
    # (Rules 2 and 3 read `ask` for the same reason; see above.)

    # 5a. small talk: greetings, thanks, "are you there"
    if ask_words <= 10 and CHITCHAT_RE.search(ask_low) and not EXPLAIN_RE.search(ask):
        return "fast", "chitchat"

    # 5b. trivial / short factual
    if (
        ask_words <= 12
        and len(ask) <= 90
        and SHORT_HINT_RE.search(ask_low)
        and not EXPLAIN_RE.search(ask)
        and not TECH_RE.search(ask)
        # facts and named entities are not trivia: a 1.7B gets them wrong
        and not FACTUAL_RE.search(ask)
        and not has_proper_noun(ask)
    ):
        return "fast", "trivial"

    # 6. translate of short strings -> fast tier is enough
    if TRANSLATE_RE.search(ask) and ask_words <= 40:
        return "fast", "translate-short"

    # 7. the model reads the request. Everything above is a case where a rule is
    #    provably better than a classification (an image is an image, a code
    #    block is code); everything here is the ambiguous middle, which is what
    #    the classifier is for. Cached per question, so a session pays ~3 s once.
    verdict = classify(ask)
    route = route_for(verdict)
    if route == "extract" and not extraction_has_source(ask):
        # Same rule as step 4 for the classifier's reading: intent `extract` with
        # no document in the turn is a request for a JSON answer, and a 350M
        # extractor would invent the fields.
        route = "assistant"
    if route:
        return route, "llm:%s/%s" % (verdict.get("intent"),
                                     verdict.get("complexity") or "-")

    # 8. embeddings are the fallback when the classifier is off or silent
    sem_route, score, margin = PROTO.best_route(text)
    if sem_route == "fast" and (words > 12 or EXPLAIN_RE.search(text) or TECH_RE.search(text)):
        # a short-answer prototype must not capture an explanation request
        return DEFAULT_ROUTE, "semantic-fast-rejected"
    if sem_route and score >= SEM_THRESHOLD and margin >= SEM_MIN_MARGIN:
        return sem_route, "semantic(%.2f/%.2f)" % (score, margin)

    # 8. default: the chat model (LFM3-1.7B, 10 tok/s, resident in `core`)
    return DEFAULT_ROUTE, "default"


# -------------------------------------------------------------------- choices ---
# OpenAI's `n` asks for n sampled completions in one response. This deployment
# runs one llama-server slot per tier (`--parallel 1`), so llama.cpp validates
# `n` against 1 and a real client asking for best-of-2 got
#
#     HTTP 400 Field 'n': Value must be between 1 <= value <= 1, but got 2
#
# (measured on the board, 8 Dec 2026). A choice is a full generation on a 2-core
# CPU, so the router draws them one after the other through the same pipeline
# (routing, budget, verification) and merges the bodies. The cap is a latency
# bound, not a capacity one: four 1.7B answers are already ~40 s of decode.
MAX_CHOICES = int(os.environ.get("ROUTER_MAX_CHOICES", "4"))


def included_samples(raw: bytes) -> int:
    """How many completions the body asks for, bounded (`n` > 1 only)."""
    try:
        body = json.loads(raw or b"{}")
    except Exception:
        return 1
    value = body.get("n") if isinstance(body, dict) else None
    if isinstance(value, int) and not isinstance(value, bool) and value > 1:
        return min(value, MAX_CHOICES)
    return 1


def merge_choice_payloads(payloads: list[dict]) -> dict:
    """One completion body out of n, choices re-indexed and usage summed.

    The first body supplies the envelope (id, object, created, model — the
    router rewrites the model id anyway), every `choices` entry is appended
    with its index set to its position, and the token counts add up because
    the client pays for all of them.
    """
    if not payloads:
        return {}
    merged = dict(payloads[0])
    choices = []
    for payload in payloads:
        for choice in (payload.get("choices") or []):
            if not isinstance(choice, dict):
                continue
            choice = dict(choice)
            choice["index"] = len(choices)
            choices.append(choice)
    merged["choices"] = choices
    usage = {}
    for payload in payloads:
        for key, value in (payload.get("usage") or {}).items():
            if isinstance(value, int) and not isinstance(value, bool):
                usage[key] = usage.get(key, 0) + value
    if usage:
        merged["usage"] = usage
    return merged


class CapturedReply:
    """The reply half of the handler, captured instead of written.

    `n > 1` runs the whole pipeline once per choice; a choice's reply has to be
    read before it can be merged, so `send_response`, `send_header`,
    `end_headers` and `wfile` are shadowed for the duration of one sample and
    restored afterwards, including on an exception.
    """

    def __init__(self, handler):
        self.handler = handler
        self.status = 0
        self.headers = []
        self.chunks = []
        self._saved = {}

    def __enter__(self):
        handler = self.handler
        for name in ("send_response", "send_header", "end_headers", "wfile"):
            if name in handler.__dict__:
                self._saved[name] = handler.__dict__[name]
        handler.send_response = self._status
        handler.send_header = self._header
        handler.end_headers = lambda: None
        handler.wfile = self
        return self

    def __exit__(self, *_exc):
        handler = self.handler
        for name in ("send_response", "send_header", "end_headers", "wfile"):
            handler.__dict__.pop(name, None)
        handler.__dict__.update(self._saved)
        return False

    def _status(self, code, message=None):
        self.status = code

    def _header(self, key, value):
        self.headers.append((str(key), str(value)))

    def write(self, data):
        if data:
            self.chunks.append(data)

    @property
    def body(self) -> bytes:
        return b"".join(self.chunks)


# -------------------------------------------------------------------- server ---
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "llm-router/1.0"

    def log_message(self, fmt, *args):  # quieter than the default access log
        sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

    def send_response(self, code, message=None):
        # Remember that the status line is on the wire: from then on an error
        # can no longer be reported as an HTTP status (see `_fail`).
        self._head_sent = True
        return BaseHTTPRequestHandler.send_response(self, code, message)

    def send_header(self, key, value):
        if str(key).lower() == "content-type" and "text/event-stream" in str(value):
            self._sse_head = True
        return BaseHTTPRequestHandler.send_header(self, key, value)

    def _guarded(self, work) -> None:
        """Run one endpoint; a request never ends as a socket closed in silence.

        `http.server` treats a TimeoutError raised inside a handler as a dead
        client: `handle_one_request` catches it, logs `Request timed out` and
        returns before any status line is written. Every other exception prints
        a traceback and closes the connection the same way, because the dispatch
        had no guard at all. Measured on the board, 8 Dec 2026: a `synth` turn
        died that way after 120 s and the client read `Remote end closed
        connection without response` — no status, no error object, and nothing
        in the journal beyond the timeout, indistinguishable from a crash of the
        router. A request that fails inside the router answers 504 (a dependency
        timed out) or 500, on the OpenAI shape every other error uses.
        """
        # Both flags describe THIS request, not the connection: a keep-alive
        # client sends the next one through the same handler instance.
        self._head_sent = False
        self._sse_head = False
        try:
            return work()
        except (BrokenPipeError, ConnectionResetError):
            # The client is gone; there is nobody to answer. The endpoint has
            # already closed its upstream connection.
            log("%s: client went away" % self.path)
            self.close_connection = True
        except Exception as exc:
            self._fail(exc)

    def _fail(self, exc: Exception) -> None:
        """The last-resort answer for an exception no endpoint expected."""
        timed_out = isinstance(exc, TimeoutError)
        log("%s: %s: %s\n%s" % (self.path, type(exc).__name__, exc,
                                traceback.format_exc().rstrip()))
        self.close_connection = True
        if not self._head_sent:
            # Nothing has gone out yet: the error is a whole, honest response.
            try:
                self._json(504 if timed_out else 500, {"error": {
                    "message": ("the model did not answer in time" if timed_out
                                else "the router could not answer this request"),
                    "type": "timeout_error" if timed_out else "server_error"}})
            except Exception:
                pass
            return
        if self._sse_head:
            # A stream is already open: the client's read loop needs a terminal
            # event, the same shape `_sse_bytes` emits for an empty upstream.
            # A buffered JSON body cannot be retaken, so it is only closed.
            try:
                self.wfile.write(b'data: {"error": {"message": "the router '
                                 b'stopped this turn", "type": "server_error"}}'
                                 b"\n\ndata: [DONE]\n\n")
                self.wfile.flush()
            except Exception:
                pass

    # -- helpers ---------------------------------------------------------------
    def _invalid(self, message: str, param: str = "") -> None:
        """The OpenAI-shaped 400 for a body that cannot be understood."""
        return self._json(400, {"error": {"message": message,
                                          "type": "invalid_request_error",
                                          "param": param,
                                          "code": "invalid_request"}})

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length else b""

    def _upstream(self, method: str, path: str):
        # One request-scoped count of the model calls it took to answer. At
        # 3 tok/s each call is 10-60 s, and a turn is call -> synth -> verify ->
        # judge -> rewrite: the number is the first thing to look at when a turn
        # is slow, and nothing else reports it.
        self._model_calls = getattr(self, "_model_calls", 0) + 1
        conn = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=UPSTREAM_TIMEOUT)
        fwd = {"Content-Type": self.headers.get("Content-Type", "application/json")}
        for h in ("Accept", "Authorization"):
            if self.headers.get(h):
                fwd[h] = self.headers[h]
        return conn, fwd

    # -- endpoints -------------------------------------------------------------
    def do_GET(self):
        self._guarded(self._get)

    def _get(self):
        if self.path.split("?")[0] in ("/v1/models", "/models"):
            return self._models()
        if self.path.startswith(("/props", "/slots", "/metrics")):
            return self._passthrough("GET", self.path)
        if self.path == "/health":
            body = {"status": "ok", "upstream": "http://%s:%d" % (UPSTREAM_HOST, UPSTREAM_PORT),
                    "routes": ROUTE_MODEL, "budgets": ROUTE_BUDGET,
                    "tools_synth_budget": TOOLS_SYNTH_BUDGET,
                    "tool_result_max_chars": TOOL_RESULT_MAX_CHARS,
                    "tool_loop_max_results": TOOL_LOOP_MAX_RESULTS,
                    "repair_text_calls": REPAIR_TEXT_CALLS,
                    "deep_tier": DEEP_ENABLED,
                    "deep_min_chars": DEEP_MIN_CHARS,
                    "deep_min_words": DEEP_MIN_WORDS,
                    "deep_escalate": DEEP_ESCALATE,
                    "classifier": {"enabled": CLASSIFIER, "model": CLASSIFIER_MODEL,
                                   "cached": len(_class_cache)},
                    "context_length": CONTEXT_LENGTH,
                    "prompt_budget": BUDGET.config(),
                    "upstream_timeout": UPSTREAM_TIMEOUT,
                    "prototypes_ready": PROTO.ready.is_set()}
            if not upstream_ok("/health"):
                body["status"] = "degraded"
                body["upstream_error"] = "llama-swap did not answer /health"
            return self._json(200 if body["status"] == "ok" else 503, body)
        if self.path == "/stats":
            with _stats_lock:
                return self._json(200, {"routes": dict(_stats), "sticky_sessions": len(_sticky),
                                        "prototypes_ready": PROTO.ready.is_set()})
        if self.path.split("?")[0].startswith("/v1/models/"):
            # OpenAI's `models.retrieve`: a client (and every SDK's type check)
            # calls GET /v1/models/{id} after reading the list. Only the two
            # public ids exist on this surface, and the answer is the same object
            # the list carries, never a tier id.
            return self._model_retrieve(self.path.split("?")[0].rsplit("/", 1)[-1])
        return self._json(404, {"error": {"message": "not found", "type": "not_found"}})

    # llama.cpp's tokenizer, exposed for the proxy above (LiteLLM's clamp).
    # tiktoken over-counts this stack's Italian/JSON tool results by 2-5%
    # (measured on a real SERP: 634 vs 603 tokens), and on a 16 k window those
    # tokens decide between "the request starts" and HTTP 413 — which is how
    # the 30 Nov automation died twice. The caller names the model it is about
    # to use (`model`), defaulting to the chat tier; anything unknown is
    # counted with `chat`, the largest tokenizer in the stack.
    TOKENIZE_MODELS = ("chat", "tool", "rag", "deep", "vision", "extract",
                       "embedding-model")

    def _tokenize(self, raw: bytes):
        try:
            body = json.loads(raw or b"{}")
        except Exception:
            return self._json(400, {"error": {"message": "invalid json"}})
        name = str(body.get("model") or "chat").split("/")[-1]
        if name in ("auto", "orchestrator", "router", ""):
            name = "chat"
        if name not in self.TOKENIZE_MODELS:
            name = "chat"
        payload = json.dumps({"content": body.get("content") or ""}).encode()
        try:
            conn, headers = self._upstream("POST", "/upstream/%s/tokenize" % name)
            conn.request("POST", "/upstream/%s/tokenize" % name, body=payload,
                         headers=headers)
            resp = conn.getresponse()
            data = resp.read()
            conn.close()
        except Exception as exc:
            return self._json(502, {"error": {"message": "tokenize: %s" % exc,
                                              "type": "upstream_error"}})
        self.send_response(resp.status)
        self.send_header("Content-Type", resp.getheader("Content-Type", "application/json"))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Tokenize-Model", name)
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        self._guarded(self._post)

    def _post(self):
        raw = self._read_body()
        path = self.path
        # OpenAI only sends a usage chunk when the client asked for it. The
        # native relay passes llama.cpp's own events through, but a buffered
        # turn is re-emitted by _sse_bytes; keep the flag on the handler so
        # every SSE path can honour it (see _forward and _emit_text).
        self._include_usage = False
        # A `response_format` request is checked before it leaves, so its
        # answer must be read whole: the contract is on the decoded value, not
        # on the token stream. Buffered here, re-emitted as SSE by _forward if
        # the client asked for one.
        self._json_wants = None
        self._json_stream = False
        self._json_question = ""
        if path.split("?")[0] in ("/tokenize", "/v1/tokenize"):
            return self._tokenize(raw)
        if path.startswith("/v1/embeddings"):
            # embeddings always go to the always-on embedding model
            try:
                body = json.loads(raw or b"{}")
            except Exception:
                return self._json(400, {"error": {"message": "invalid json"}})
            shape = body_shape_error(body, path)
            if shape:
                return self._invalid(shape)
            body["model"] = "embedding-model"
            # A client's own text is fitted like every other wire bound: llama.cpp
            # answers a single oversized input with 400 exceed_context_size_error
            # (measured on the board, 4 Dec 2026: 24 002 tokens against 4 096),
            # and the embedding model must still be the one that answers.
            fitted, cut = fit_embedding_input(body.get("input"))
            if cut:
                body["input"] = fitted
                log("embed input fitted: %d char(s)/token(s) over the %d-token window"
                    % (cut, BUDGET.CTX.get("embedding-model", BUDGET.CONTEXT_DEFAULT)))
            return self._forward(
                json.dumps(body).encode(), path, "embedding", "embedding", "forced", 0.0,
                post=lambda data: shape_embeddings(data, body.get("dimensions"),
                                                   body.get("encoding_format") or "float"))

        if path.startswith(("/v1/chat/completions", "/v1/completions", "/api/chat")):
            try:
                body = json.loads(raw or b"{}")
            except Exception:
                return self._json(400, {"error": {"message": "invalid json"}})
            # A body the router cannot read must be a 400 before anything looks
            # at it: `"messages": "ciao"` used to raise in the routing code and
            # the client got a closed connection with no response.
            shape = body_shape_error(body, path)
            if shape:
                return self._invalid(shape, "messages" if "messages" in shape else "")
            # "none" is an instruction the router used to override: it forced its
            # own tool and the turn ended in a `tool_calls` a user had switched
            # off. The schemas go before any of the tool machinery looks at them,
            # so the turn is routed and answered as text (see tools_disabled).
            if tools_disabled(body):
                body.pop("tools", None)
                body.pop("tool_choice", None)
                raw = json.dumps(body).encode()
                log("tool_choice=none: schemas dropped, the turn is answered as text")
            stream_options = body.get("stream_options")
            self._include_usage = bool(
                isinstance(stream_options, dict) and stream_options.get("include_usage"))
            self._json_wants = wants_json(body)
            self._json_question = last_user_text(body.get("messages") or [])
            if self._json_wants and body.get("stream"):
                self._json_stream = True
                body["stream"] = False
                raw = json.dumps(body).encode()
            # find_tool replies are JSON the router parses, not text the model
            # reads: a 1500-char cut turns the schema list into a broken object
            # and the run_tool hop can never be built.
            meta_ids = set()
            if METATOOLS:
                find_name = MT.suffix_name(body.get("tools") or [], "find_tool")
                if find_name:
                    for m in body.get("messages") or []:
                        if not isinstance(m, dict):
                            continue
                        for c in m.get("tool_calls") or []:
                            if isinstance(c, dict) and \
                                    ((c.get("function") or {}).get("name") == find_name):
                                meta_ids.add(str(c.get("id")))
            # An agent plan reads structured fields out of a product page, so it
            # needs the spec table that a 1500-char cut removes. Nothing here is
            # forwarded to a model: the plan extracts, then formats.
            agent_plan = RESEARCH.plan_for(body.get("messages") or []) if AGENT else None
            limit = RESEARCH_RESULT_CHARS if agent_plan else TOOL_RESULT_MAX_CHARS
            cut = cap_tool_results(body.get("messages") or [], limit=limit,
                                   keep_ids=meta_ids,
                                   read_limit=READ_RESULT_MAX_CHARS)
            if cut:
                log("capped %d tool result(s) at %d chars" % (cut, limit))
            # A page read is admitted whole and compacted to the paragraphs that
            # answer the question: doing it at admission means the ledger, the
            # verifier and the prompt all see the same text.
            admission_q = admission_question(body.get("messages") or [])
            pages = compact_pages(body.get("messages") or [], admission_q)
            if pages:
                log("page excerpt: %d read page(s) reduced to %d chars"
                    % (pages, PAGE_EXCERPT_CHARS))
            fixed = sanitize_tool_calls(body.get("messages") or [])
            if fixed:
                log("sanitized %d tool call argument(s) in the history" % fixed)
            # Names the answer may legitimately turn back into a call (see
            # parse_text_calls); empty means no repair for this request.
            allowed = known_tools(body) if REPAIR_TEXT_CALLS else set()
            # A call the client cannot execute ("research", or a reply that says
            # `Tool "research" not found`) is removed from the forwarded history.
            # Left in, it makes the next turn look like a loop with a valid tool,
            # and the synthesizer writes about the failure instead of retrying.
            dropped = 0
            if CALL_GUARD:
                dropped = strip_failed_calls(body.get("messages") or [], schema_tools(body))
                if dropped:
                    log("dropped %d unexecutable call(s) from the history" % dropped)
            # A concrete model id is normally forwarded byte-identical, but not
            # when any hygiene pass above has changed the body: dropping those
            # edits was why a chat pinned to one id kept failing even with the
            # cap/sanitizer in place.
            edited = json.dumps(body).encode() if (cut or fixed or dropped) else raw
            # A concrete id is normally forwarded byte-identical (that is how a
            # client debugs one tier). Two exceptions, both of them orchestration:
            #   * a route name (`fast`, `assistant`, `reason`, `tools`, `synth`,
            #     `extract`, `vision`, `vision-docs`, `deep`, `embedding`) is
            #     resolved here to its llama-swap id and that route's knobs —
            #     llama-swap carries no `aliases:` entries, so a route is a thing
            #     this router knows, not a second name for a model;
            #   * a tool request addressed to the chat tier is re-homed on `tool`:
            #     LFM3-1.7B does emit calls, but the tool model is trained for the
            #     call and is faster at the same prompt length.
            requested = str(body.get("model") or "auto")
            bare = bare_model(requested)
            if bare != requested:
                # A proxy prefix (`cheap/auto`) names the same id as `auto`.
                # llama-swap has no id with a slash, so the prefix has to go
                # before the request can be routed or forwarded.
                log("model id %s -> %s (proxy prefix stripped)" % (requested, bare))
                requested = bare
                body["model"] = requested
                edited = json.dumps(body).encode()
            asked = requested.lower()
            if not is_chat_model(asked):
                # The embedding model has no chat template: llama.cpp answers a
                # chat turn on it with 200 and degenerate text (measured on the
                # board, 8 Dec 2026: "user interface interface UIUIUI..."). A real
                # model answers a wrong endpoint with a clean 4xx, so this is a
                # 400 owned by the router, before any model is touched.
                log("chat/completions on embedding-model -> 400 (model_not_chat)")
                return self._json(400, {"error": {
                    "message": "`embedding-model` is an embedding model and does not "
                               "serve chat completions. Use POST /v1/embeddings, or "
                               "model `auto` for chat.",
                    "type": "invalid_request_error", "param": "model",
                    "code": "model_not_chat"}})
            if requested and asked not in ("auto", "router", "orchestrator"):
                if (asked in TINY_MODELS or ROUTE_MODEL.get(asked) == "chat") and (
                    has_tools(body) or has_tool_history(body.get("messages") or [])
                ):
                    model = ROUTE_MODEL["tools"]
                    body["model"] = model
                    body = apply_route_knobs(body, "tools", "tools-on-tiny")
                    body = add_stop_markers(normalize_reasoning(body))
                    bump("tools")
                    log("route=tools model=%s by=tools-on-tiny (client asked %s)"
                        % (model, requested))
                    return self._forward(json.dumps(body).encode(), path, model, "tools",
                                         "tools-on-tiny", 0.0,
                                         body.get("reasoning_budget_tokens"), allowed)
                by = "client-route"
                route = asked if ROUTE_MODEL.get(asked, asked) != asked else ""
                if asked in ROUTE_MODEL and not route_available(asked):
                    # A tier the configuration turned off (deep with
                    # ROUTER_DEEP_TIER=0). Forwarding the id verbatim would make
                    # llama-swap load the 4B model, and it does not fit next to
                    # the resident core set: measured on the board, 7 Dec 2026,
                    # deep reached 3.6 GB, zram hit 100 % (swap free 25 MB,
                    # MemAvailable 422 MB) and earlyoom SIGTERMed it, leaving the
                    # core models swapped out. The flag is authoritative for an
                    # explicit id too, not only for `auto`: re-home on `rag`.
                    route = "reason"
                    by = "tier-off"
                if route and route_available(route):
                    model = ROUTE_MODEL[route]
                    body["model"] = model
                    body = apply_route_knobs(body, route, by)
                    if route in SCHEMA_FREE_ROUTES:
                        body.pop("tools", None)
                        body.pop("tool_choice", None)
                    if route not in ("fast", "synth", "extract"):
                        body = add_stop_markers(normalize_reasoning(body))
                    if route == "fast":
                        body = keep_language(body)
                    bump(route)
                    log("route=%s model=%s by=%s (client asked %s)"
                        % (route, model, by, requested))
                    return self._forward(json.dumps(body).encode(), path, model, route,
                                         by, 0.0,
                                         body.get("reasoning_budget_tokens"), allowed)
                # Third exception: the id names a model with no `tools`
                # capability (`rag`, `deep`, `extract`). The schemas go even on the
                # verbatim path — the model cannot act on them, and on `extract`'s
                # 4 k window they can push the real prompt out.
                if asked in NO_TOOL_MODELS and (
                        body.get("tools") or body.get("tool_choice")):
                    body.pop("tools", None)
                    body.pop("tool_choice", None)
                    log("stripped tool schemas for %s (no tools capability)" % requested)
                    return self._forward(json.dumps(body).encode(), path, requested,
                                         "client", "client", 0.0, None, allowed)
                # An id this stack does not serve is a typo, not a request to a
                # model: answer it here. Forwarding it made llama-swap return its
                # own body — `"src":"llama-swap"`, "no router for requested model"
                # — which names the backend on the public wire (invariant 2). The
                # id is bounded so a kilobyte of junk cannot become the message.
                if not is_known_model(asked):
                    shown = " ".join(str(requested).split())[:64]
                    log("unknown model id %r -> 404 (router-owned)" % shown)
                    return self._json(404, {"error": {
                        "message": "The model `%s` does not exist. This endpoint "
                                   "serves `auto` and `embedding-model`." % shown,
                        "type": "invalid_request_error", "param": "model",
                        "code": "model_not_found"}})
                # `route` is a routing decision: a pinned id is not one, so the
                # header says `client` (the model id stays in the journal).
                return self._forward(edited, path, requested, "client", "client", 0.0, None,
                                     allowed)

            t0 = time.time()
            msgs = body.get("messages") or []
            question = last_user_text(msgs)
            client_stream = bool(body.get("stream")) or self._json_stream
            # A new turn after an answer, naming something the evidence never had, is
            # a request to look again - not a synthesis from the old ledger. This has
            # to run before routing: `awaiting_tool_answer` sends the turn straight to
            # `synth` (measured 10 Dec 2026, "So che esiste un Huawei che lo fa").
            again = WR.followup_search(msgs, ask_of(question), body.get("tools") or [])
            if again:
                log("web: the new turn names something the evidence never had")
                return self._emit_tool_call("tools", again["why"], again["name"],
                                            again["args"], client_stream, t0,
                                            body.get("tools") or [])
            # The board clock is evidence, not a model's memory: a calendar
            # question is answered here (it/en, 0 ms) instead of letting a 1.7B
            # recall a date it cannot know. Measured 7 Dec 2026: the chat tier
            # answered "2026-02-18" for "Che giorno è oggi?". A loop in flight,
            # an image turn, a background job and a JSON request keep their path.
            if CLOCK.ENABLED and not self._json_wants \
                    and not POLICY.is_task_prompt(question) \
                    and not has_tool_history(msgs) and not has_image(msgs):
                clock_text = CLOCK.answer(ask_of(question))
                if clock_text:
                    return self._emit_text("assistant", "clock", clock_text,
                                           client_stream, t0)
            # A literal operation in the question is arithmetic, not a fact and
            # not evidence: `quanto fa 12 per 12?` is answered here in 0 ms. The
            # fast tier read Italian "per" as division and answered 1 (board,
            # 8 Dec 2026: `27 per 3` -> 9 too), so the model is not asked. A
            # tool loop in flight, an image, a background job and a JSON request
            # keep their path: `CALC.plain` rejects anything that is not only
            # the expression.
            if CALC.ENABLED and not self._json_wants \
                    and not POLICY.is_task_prompt(question) \
                    and not has_tool_history(msgs) and not has_image(msgs):
                calc_text = CALC.plain(ask_of(question))
                if calc_text:
                    log("calc: literal operation answered locally (%r)"
                        % ask_of(question)[:60])
                    return self._emit_text("assistant", "calc", calc_text,
                                           client_stream, t0)
            client_tools = list(body.get("tools") or [])
            # A selection question ("quale X", "il miglior Y") is exactly where the
            # Italian result list is affiliate prose and the English one names the
            # product. Only then, only before the first search, only with a search
            # tool on the surface.
            if EXPAND and not has_tool_history(msgs) and not has_image(msgs) \
                    and not self._json_wants and POLICY.is_selection(ask_of(question)):
                search_name = force_tool(client_tools, ask_of(question))
                if search_name and any(
                        search_name.endswith(suf) or search_name == suf
                        for suf in ("web_search", "search_web", "search")):
                    queries = expand_queries(ask_of(question))
                    if queries:
                        return self._emit_tool_calls(
                            "tools", "web-expand",
                            [{"name": search_name, "args": {"query": q}}
                             for q in queries],
                            client_stream, t0, client_tools)
            forced_name = None
            # Agent plans run before any model: research over shops ("find the
            # best compact dryers at a price, today") and image requests ("send
            # me a picture of X"). The plan emits the calls, extracts the fields
            # and composes the answer, so the 1.2B is not asked to plan and the
            # 1.7B is not asked to invent a price.
            if agent_plan is not None:
                step = RESEARCH.state(msgs, body.get("tools") or [], agent_plan)
                if step and step.get("action") == "calls":
                    return self._emit_tool_calls("agent", "%s-%s" % (
                        agent_plan.mode, step.get("why") or "step"),
                        step["calls"], client_stream, t0, client_tools)
                if step and step.get("action") == "final":
                    # The plan hands over a ledger, not a sentence: the model
                    # writes the answer from the data, in the question's language.
                    if step.get("items"):
                        return self._synth_ledger(
                            step["items"], question, client_stream, t0,
                            "%s-%s" % (agent_plan.mode, step.get("why") or "final"),
                            shape=step.get("shape") or agent_plan.mode)
                    return self._emit_text("agent", "%s-%s" % (
                        agent_plan.mode, step.get("why") or "final"),
                        step.get("text") or "", client_stream, t0)
            # MCP meta-tools: when the capability the question needs is not in the
            # client's flat surface but find_tool/run_tool are, the router drives
            # the two hops itself. The tool model cannot (0/3 on both), the RAG
            # model can fill the JSON arguments (2/2). See router/metatools.py.
            if METATOOLS and not self._json_wants:
                # A document request is not a capability discovery: the two
                # hops (find_tool -> run_tool) answer with a tool call, which is
                # the opposite of the JSON value the client asked for.
                evidence = "\n".join(
                    m.get("content") for m in msgs[-4:]
                    if isinstance(m, dict) and m.get("role") == "tool"
                    and isinstance(m.get("content"), str))[:3000]
                meta = MT.state(msgs, body.get("tools") or [], question, evidence)
                if meta and meta["action"] == "discover":
                    return self._emit_tool_call("tools", "mcp-discover", meta["find"],
                                                {"query": meta["query"]},
                                                client_stream, t0, client_tools)
                if meta and meta["action"] == "invoke":
                    found = self._meta_arguments(meta, question)
                    if found:
                        name, args = found
                        return self._emit_tool_call("tools", "mcp-invoke", meta["run"],
                                                    {"name": name, "arguments": args},
                                                    client_stream, t0, client_tools)
                    log("meta: no valid arguments for %s, answering without a tool"
                        % ", ".join(i.get("name") or "?" for i in meta["matched"][:2]))
            hop = WR.state(msgs, question, body.get("tools") or [])
            if hop:
                log("web: search returned links, reading %s" % hop["url"])
                return self._emit_tool_call("tools", hop["why"], hop["name"],
                                            hop["args"], client_stream, t0,
                                            client_tools)
            if self._json_wants and not json_needs_tools(question, body, msgs):
                # See json_needs_tools: a document request is not a tool loop,
                # and the schemas alone are enough to derail the small tiers.
                if has_tools(body):
                    log("json: tool surface dropped (no action in the question)")
                body.pop("tools", None)
                body.pop("tool_choice", None)
            route, why = decide(body, self.headers, self.address_string())
            if self._json_wants and route in ("fast", "extract") \
                    and not extraction_has_source(question):
                # A document request is not small talk. The classifier reads a
                # JSON instruction with no question mark as chitchat/low, and the
                # fast prompt answered {"chiave": "Italia", "paese": "Italy"}
                # while the assistant turn answered the same object correctly
                # (measured through Open WebUI, 6 Dec 2026).
                #
                # `extract` is the same mistake one tier down, and here is the
                # choke point that also covers a sticky session pinned there by a
                # previous extraction: a JSON answer with no document to read is
                # answered by the assistant route, with the JSON contract intact.
                log("json: %s -> assistant (%s)" % (
                    route,
                    "a document is not chitchat" if route == "fast"
                    else "a JSON answer has no document to read"))
                route, why = "assistant", "json"
            model = ROUTE_MODEL.get(route, ROUTE_MODEL["assistant"])
            body["model"] = model
            # The synthesis turn was decided from the history before the knobs ran;
            # tell apply_route_knobs through the route itself (it strips the schemas).
            body = apply_route_knobs(body, route, why)
            # A chat turn that does not need a tool must not carry the schemas:
            # Open WebUI attaches its MCP surface to every message, and a model
            # offered a tool keeps looking for a reason to call it (measured:
            # "cosa sai fare?" -> web_search for "things to do at home").
            # SCHEMA_FREE_ROUTES: a chat turn that does not need a tool must not
            # carry the schemas, and the routes on `rag`/`deep`/`extract` cannot act
            # on them at all. `vision` keeps them on purpose — the VLM does emit
            # calls, which is what lets an agent attach an image and tools to the
            # same turn.
            if route in SCHEMA_FREE_ROUTES:
                body.pop("tools", None)
                body.pop("tool_choice", None)
            if route not in ("fast", "synth", "extract"):
                body = add_stop_markers(normalize_reasoning(body))
            if route == "fast":
                body = keep_language(body)
            # A turn whose answer depends on "today" gets the board date as a
            # system line; the calendar answer itself was handled above.
            if CLOCK.ENABLED and why != "task":
                body = with_clock_context(body, ask_of(question))

            # "What can you do?" is a question about this surface, not about the
            # world: answer it from the tools the client actually connected. Two
            # meta questions are not about the surface and must not reach the
            # ledger: identity ("who are you", answered by the product itself)
            # and a capability question with no tools recognised (nothing to
            # describe, so the model answers like any other turn).
            if AGENT and POLICY.is_meta(ask_of(question)):
                identity = POLICY.is_identity(ask_of(question))
                surface = [] if identity else POLICY.capability_items(client_tools)
                if not surface:
                    text = SELF_DESCRIPTION[POLICY.language(question)]
                    return self._emit_text("assistant",
                                           "identity" if identity else "no-surface",
                                           text, client_stream, t0)
                return self._synth_ledger(surface, question, client_stream, t0,
                                          "capability", system=CAPABILITY_SYSTEM)

            items = []
            if why == "task":
                # A title/tags job must emit JSON, not think: the chat model's
                # 32-token thought block ate the whole budget and the task
                # produced prose (measured on the refused title requests).
                body["reasoning_budget_tokens"] = 0
                body.setdefault("chat_template_kwargs", {})["enable_thinking"] = False
                body["temperature"] = 0
            if GROUNDING and route in ("synth", "tools", "assistant", "reason", "rag"):
                items = G.evidence_items(msgs, skip_ids=meta_ids)[:GROUNDING_MAX_ITEMS]
                if route == "synth" and items and CALC.ENABLED:
                    items = self._computed_items(question, items)
            # The closed-book gate belongs to the *question*, not to the route.
            # "Chi è il ministro dell'economia italiano?" is six words with no
            # capital letter in it: it matched the `trivial` shortcut, landed on
            # `fast`, where neither this note nor the refusal ran, and the chat
            # model answered **Giovanni Trebbiano** — a person who does not exist
            # (measured on the board, 8 Dec 2026). A fact with no source is now
            # refused wherever it lands; a definition, a request for advice and a
            # follow-up whose referent is in the thread are answered instead.
            closed_book = (GROUNDING and why != "task" and not items
                           and not has_tools(body) and not has_image(msgs))
            ask_q = ask_of(question)
            prior_turns = sum(1 for m in msgs if m.get("role") == "user") - 1
            # The same question with a surface attached lands on `tools`, where
            # the gate above cannot see it: the turn is a call, not an answer.
            # A call is allowed — the client runs the search and the synthesis
            # reads evidence. What is not allowed is the tool model declining the
            # call and answering from memory (measured on the board, 9 Dec 2026),
            # so the turn is decided here and checked after the model answered
            # (`_forward` below). Only the client's own surface counts: schemas
            # the router added are not a licence to answer.
            closed_book_tool = (GROUNDING and why != "task" and not items
                                and not has_image(msgs) and bool(client_tools)
                                and not has_tool_history(msgs) and STRICT_FACTS
                                and POLICY.refusal_allowed(ask_q)
                                and not POLICY.is_followup(ask_q, prior_turns))
            if closed_book and route in ("assistant", "reason", "fast"):
                followup = POLICY.is_followup(ask_q, prior_turns)
                # No tool surface and no evidence: this is the closed-book case that
                # produced the Gerry Scotti answers. A prompt note alone was not
                # enough (measured: the 1.7B invented "politico del PD, nato nel
                # 1885" with the note appended as a system message — this template
                # ignores a system turn after the user one). So the note goes FIRST,
                # and a question about a named entity with no tool surface is
                # answered with a deterministic refusal instead of a model call.
                if STRICT_FACTS and POLICY.refusal_allowed(ask_q) and not followup:
                    return self._refuse(path, model, route, why, elapsed=0.0,
                                        stream=bool(body.get("stream")),
                                        question=question, t0=t0)
                # A concept question is answered, not hedged: the old note made a
                # correct explanation of photosynthesis open with "I have no
                # documents or search results", which reads as a broken model
                # (measured on the board, 8 Dec 2026). The anti-invention floor
                # stays in both notes; only the frame changes.
                note = closed_book_note(ask_q, prior_turns, route)
                if note:
                    body["messages"] = [{"role": "system", "content": note}] + list(
                        body.get("messages") or [])
            if route == "synth" and items:
                # The RAG model was trained on "context + question" in ONE user
                # turn, not on a trailing system message: with the note appended
                # after the history it answered from its own memory (measured:
                # Gerry Scotti's birth town from training data, 3/12 claims
                # supported). Rebuild a compact turn instead of forwarding the
                # raw tool JSON — fewer tokens, less context rot, and the shape
                # the model actually saw during fine-tuning.
                #
                # The ledger is ranked before it is rendered: at ~17 tok/s of
                # prefill a 24-line web ledger is most of the turn, and the
                # verifier afterwards scores the answer against exactly what the
                # model was given, so what is cut here is cut from both.
                items, dropped_items = compact_items(items, question)
                if dropped_items:
                    log("synth: kept %d evidence line(s), dropped %d as off-question"
                        % (len(items), dropped_items))
                prior = [m for m in (body.get("messages") or [])
                         if m.get("role") == "user" and isinstance(m.get("content"), str)]
                follow = ""
                if len(prior) > 1:
                    follow = ("\nPrevious question: %s" % prior[-2]["content"][:400])
                # A computed item is the answer to a quantity question: say so,
                # because a 1.7B will otherwise quote the inputs and stop (the
                # measured `multihop` failure: both snippets, no product).
                computed = [i for i in items if str(i.get("text", "")).startswith(
                    "calculation result")]
                computed_rule = ""
                computed_hint = ""
                if computed:
                    # The rule lives in the system prompt and a 1.7B with thinking
                    # off does not reliably read it (measured: the computed item in
                    # the ledger, the answer still quoting both snippets). The same
                    # sentence after the question is what the model follows.
                    computed_rule = (" The context contains a calculation result "
                                     "([%s]): the requested quantity IS that number, "
                                     "report it as the answer and cite it."
                                     % computed[-1]["id"])
                    computed_hint = ("\n\nAnswer in one sentence: state the quantity "
                                     "the question asks for, taken from the calculation "
                                     "result [%s], and cite it." % computed[-1]["id"])
                body["messages"] = [
                    {"role": "system", "content": (
                        "Answer ONLY from the context provided. Every sentence that "
                        "states a fact, a number, a date or a name must end with the "
                        "[S#] citation of the evidence it comes from. Answer fully: "
                        "if the question asks for several data points and the context "
                        "has them, report them all; if the question asks for something "
                        "the context does not contain, say explicitly that it is not "
                        "stated. If a calculation is needed, do it on the numbers in "
                        "the context. One fact per sentence: no preamble, do not "
                        "restate the question, and do not summarise at the end. "
                        "Answer in the language of the question.") + computed_rule},
                    {"role": "user", "content": (
                        "Use the following context to answer the question.\n\n"
                        "%s\n\nQuestion: %s%s%s" % (G.evidence_block(items), question,
                                                    follow, computed_hint))},
                ]
                # Buffer the answer so the verifier can act on it; the client still
                # gets SSE (see _forward) if that is what it asked for.
                body["stream"] = False
                log("synth: %d evidence items, compact turn, verification on"
                    % len(items))
            elif route == "tools" and has_tools(body):
                # A closed-book fact on a turn the client gave a surface to: the
                # answer may only be a call. Buffer it so the prose can be
                # replaced by the refusal when no call comes back — the same
                # trade a forced call already makes (see CALL_GUARD), and it
                # costs the client real token streaming on these turns only.
                if closed_book_tool and body.get("stream"):
                    body["stream"] = False
                    client_stream = True
                # An explicit `tool_choice: {"type": "function", ...}` is the
                # client's decision and outranks the router's guess; forcing
                # replaced it, which is the same mistake `none` was.
                forced = chosen_tool(body)
                if forced and forced not in {
                        ((t.get("function") or t).get("name"))
                        for t in (body.get("tools") or []) if isinstance(t, dict)}:
                    log("tool_choice names %r, which is not in the surface" % forced)
                    forced = None
                if forced is None and tool_choice_required(body):
                    # The client demanded a call but named no tool: a 1.2B left
                    # to itself answers in prose and silently breaks the
                    # contract, so the name is decided here. `force_tool` knows
                    # the single-intent intents; the first schema is what this
                    # template calls anyway when the choice is ambiguous.
                    forced = (force_tool(body.get("tools") or [], question)
                              or first_tool_name(body.get("tools") or []))
                    log("tool_choice=required: calling %s" % (forced or "-"))
                if forced is None and TOOL_FORCE and not has_tool_history(msgs):
                    forced = force_tool(body.get("tools") or [], question)
                if forced:
                    # Measured on this board, 3 runs per case, temperature 0:
                    #   * four schemas + tool_choice=function -> wrong tool
                    #     (telegram for the weather), the forcing is advisory;
                    #   * the forced schema ALONE -> 5/5 on a single-intent
                    #     question, but 0/3 on "cerca e poi mandamelo", where the
                    #     model declines a job it cannot finish;
                    #   * forced schema + the one other relevant tool -> 3/3 on
                    #     weather, memory and vector, 3/3 web_search on the
                    #     two-step prompt.
                    # So: the forced tool plus its nearest neighbour, temperature
                    # 0 (the model card's setting for calls) and a 192-token cap.
                    # A system nudge was tried and is worse: appended after the
                    # user turn it derails this chat template (0/5).
                    tools_all = body.get("tools") or []
                    if TOOLS_DYNAMIC:
                        kept, _ = G.select_tools(tools_all, question, embed, 2,
                                                 metatool_pair(tools_all, {forced}))
                    else:
                        kept = tools_all
                    # Order is not cosmetic: this template emits a call for the
                    # FIRST tool when the choice is ambiguous. Measured, 3/3 vs
                    # 0/3 on the same weather question with the forced schema
                    # first or second.
                    kept = sorted(kept, key=lambda t: 0 if ((t.get("function") or t)
                                                            .get("name") == forced) else 1)
                    body["tools"] = kept
                    body["tool_choice"] = {"type": "function",
                                           "function": {"name": forced}}
                    body["temperature"] = 0
                    body["max_tokens"] = 192
                    body["max_completion_tokens"] = 192
                    body["messages"] = force_nudge(body.get("messages") or [])
                    forced_name = forced
                    log("forced tool_choice=%s, %d-schema surface, temp 0"
                        % (forced, len(kept)))
                    # Buffer the call so the name and the arguments can be checked
                    # against the schema before the client runs them (SSE is
                    # re-emitted below). A tool-call turn renders no text, so the
                    # user pays nothing for it — and an unknown name costs the
                    # whole turn, not a token.
                    if CALL_GUARD and body.get("stream"):
                        body["stream"] = False
                        client_stream = True
                elif TOOLS_DYNAMIC:
                    used = metatool_pair(body.get("tools") or [], tool_names_used(msgs))
                    kept, dropped = G.select_tools(body.get("tools") or [], question, embed,
                                                   TOOLS_MAX, used)
                    if dropped:
                        body["tools"] = kept
                        log("tool surface: kept %d/%d schemas, dropped %s"
                            % (len(kept), len(kept) + len(dropped), ", ".join(dropped[:6])))

            if self._json_wants:
                # The upstream ignores `response_format`, so without a word in
                # the prompt the only hint the model gets is the field it does
                # not read. Appended as a user turn — the mechanism the tool
                # loop already uses — so the cached prefix stays byte-identical.
                body["messages"] = list(body.get("messages") or []) + [
                    {"role": "user", "content": JSON_NOTE}]
            elapsed = (time.time() - t0) * 1000.0
            bump(route)
            log("route=%s model=%s by=%s budget=%s max_tokens=%s %.0fms"
                % (route, model, why, body.get("reasoning_budget_tokens"),
                   body.get("max_tokens") or body.get("max_completion_tokens"), elapsed))
            if DEBUG_BODY:
                log("forwarded: %s" % json.dumps(body, ensure_ascii=False)[:2000])
            return self._forward(json.dumps(body).encode(), path, model, route, why, elapsed,
                                 body.get("reasoning_budget_tokens"), allowed,
                                 verify_items=(items if (VERIFY and route == "synth") else None),
                                 question=question, client_stream=client_stream,
                                 schemas=(schemas_of(body.get("tools") or [])
                                          if CALL_GUARD else None),
                                 forced=forced_name,
                                 closed_fact=closed_book_tool and route == "tools")

        # everything else: transparent
        return self._forward(raw, path, "passthrough", "passthrough", "passthrough", 0.0)

    def _refusal_text(self, question: str) -> str:
        """The refusal sentence for a closed-book question, in its language.

        The text used to be a hardcoded Italian sentence. It is a model sentence
        now — but with a guard the fixed string did not need: if the answer names
        anything the question did not, the model answered the question instead of
        refusing it, and the fixed fallback goes out. That keeps the guarantee
        (a 1.2B asked "who is X?" answers from memory) while the wording follows
        the user; the fallback is written in the question's language too, so a
        rejected Italian refusal is replaced by an Italian sentence, not English.
        """
        language = language_code(question)
        text = ""
        if REFUSAL_MODEL:
            try:
                payload = upstream_json("/v1/chat/completions", {
                    "model": ROUTE_MODEL["synth"],
                    "messages": [{"role": "system", "content": REFUSAL_SYSTEM},
                                 {"role": "user", "content": "Question: %s" % question}],
                    "temperature": 0, "max_tokens": 140, "stream": False,
                    "reasoning_budget_tokens": 0,
                    "chat_template_kwargs": {"enable_thinking": False}},
                    timeout=120)
                text = (payload["choices"][0]["message"].get("content") or "").strip()
            except Exception as exc:
                log("refusal: model unavailable (%s), using the fixed answer" % exc)
        if not refusal_usable(text, question, language):
            # classify() already ran for this question in decide(), so the cache
            # answers: no extra model call on the refusal path.
            text = refusal_fallback(language)
        return text

    def _refuse(self, path: str, model: str, route: str, why: str, elapsed: float,
                stream: bool, question: str = "", t0: float | None = None):
        """No evidence for a verifiable fact: say so, in the user's language."""
        started = t0 if t0 is not None else time.time()
        text = self._refusal_text(question)
        log("route=%s model=%s by=%s refused: named entity, no evidence" % (route, model, why))
        return self._emit_text(route, why, text, stream, started,
                               extra={"X-Verify": "refused"})

    # -- proxying --------------------------------------------------------------
    # A verified turn buffers the whole upstream body before answering, so the
    # only thing that used to notice a client hanging up was the write that came
    # *after* the model had finished thinking. Measured on the board, 8 Dec 2026:
    # an abandoned `reason` turn held the single `rag` slot for minutes and then
    # failed to write to a socket closed seconds into it. The client's FIN is
    # checked while the model works; a hang-up shuts the upstream socket down,
    # and llama.cpp aborts the sequence when its client goes away.
    CLIENT_POLL_SECONDS = 0.5

    def _client_gone(self) -> bool:
        """True when the client has closed its half of the connection.

        HTTP/1.1 has one request in flight per connection, so after the request
        has been read the only thing the client socket can carry is a FIN:
        `MSG_PEEK` returning b"" is that FIN, and an empty `select` means the
        client is still waiting.
        """
        sock = getattr(self, "connection", None)
        if sock is None:
            return True
        try:
            ready, _, _ = select.select([sock], [], [], 0)
        except (OSError, ValueError):
            return False
        if not ready:
            return False
        try:
            return sock.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError):
            return True

    def _watch_client(self, conn, done: threading.Event, gone: threading.Event) -> None:
        while not done.wait(self.CLIENT_POLL_SECONDS):
            if not self._client_gone():
                continue
            gone.set()
            # shutdown() wakes a recv blocked in another thread; close() alone
            # does not interrupt it on Linux. The socket is opened lazily by
            # `http.client`, so the watcher can fire while it is still None:
            # wait for it instead of returning with the read uninterruptible.
            while not done.wait(0.05):
                sock = getattr(conn, "sock", None)
                if sock is not None:
                    break
            try:
                sock = getattr(conn, "sock", None)
                if sock is not None:
                    sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            return

    def _client_left(self, path: str):
        """The turn ended with nobody to answer: no status, no body.

        The upstream connection has already been closed by the caller, which
        frees the slot; the client socket is already gone.
        """
        log("%s: client went away while the model was generating; "
            "upstream closed" % self._public_model(path))
        self.close_connection = True
        return None

    def _read_buffered(self, resp, conn, gone: threading.Event | None = None):
        """The whole upstream body, or None when the client hangs up first.

        `gone` is the watcher's event when the caller already started it (the
        exchange from the request to the headers is watched too); without one a
        watcher is started and stopped around this read alone.
        """
        done = None
        if gone is None:
            done, gone = threading.Event(), threading.Event()
            threading.Thread(target=self._watch_client, args=(conn, done, gone),
                             daemon=True).start()
        try:
            data = resp.read()
        except (OSError, http.client.HTTPException):
            # `http.client` reports the aborted body as IncompleteRead (an
            # HTTPException, not an OSError) when the hang-up lands after the
            # headers: that is the expected end of a turn we just cancelled. The
            # client is checked again here because the read can fail before the
            # watcher's first poll.
            if not gone.is_set() and not self._client_gone():
                raise
            gone.set()
            data = b""
        finally:
            if done is not None:
                done.set()
        if gone.is_set():
            conn.close()
            return None
        return data

    def _forward(self, raw: bytes, path: str, model: str, route: str, why: str, ms: float,
                 budget=None, allowed: set | None = None, verify_items=None,
                 question: str = "", client_stream: bool = False, schemas=None,
                 forced: str | None = None, ledger: str = "", post=None,
                 closed_fact: bool = False):
        # `n` is the client asking for several completions in one reply. The
        # deployment has one slot per tier, so the samples are drawn here, one
        # full pipeline run each, and merged (see included_samples).
        started = time.time()
        samples = included_samples(raw)
        if samples > 1 and not getattr(self, "_collecting", False):
            return self._emit_samples(raw, path, model, route, why, ms, budget,
                                      allowed, verify_items, question, client_stream,
                                      schemas, forced, ledger, samples)
        # The last gate before the wire: whatever the client accumulated (a tool
        # loop, a pasted document, a long transcript) is fitted to the window of
        # the model that was actually chosen. It is the only place where the
        # final body is known — the tool-cap pass above runs before the route is
        # decided and cannot see the synth turn the router rebuilds.
        cap = tokenizer_cap(raw, model)
        if route == "synth" and SYNTH_MAX > 0:
            cap = SYNTH_MAX if cap is None else min(cap, SYNTH_MAX)
        raw, trimmed = BUDGET.fit_bytes(raw, model, cap)
        if trimmed is not None and trimmed.changed:
            log(trimmed.line())
            if not trimmed.fits:
                log("budget: the schemas alone exceed %d tokens for %s"
                    % (trimmed.target, model))
        conn, headers = self._upstream("POST", path)
        # The watcher starts before the request leaves, because the longest wait
        # is not the body: llama-server flushes the response headers only once a
        # non-streaming answer is complete (measured on the board, 8 Dec 2026:
        # 300 tokens, no headers after 60 s). Watching from here covers the wait
        # for the headers, the read of the body and the streaming relay with one
        # thread, and a client that leaves is noticed in the wait it is in.
        done, gone = threading.Event(), threading.Event()
        threading.Thread(target=self._watch_client, args=(conn, done, gone),
                         daemon=True).start()
        try:
            try:
                conn.request("POST", path, body=raw, headers=headers)
                resp = conn.getresponse()
            except Exception as exc:
                conn.close()
                if gone.is_set() or self._client_gone():
                    return self._client_left(path)
                return self._json(502, {"error": {"message": "llama-swap unreachable: %s" % exc,
                                                  "type": "upstream_error"}})

            ctype = resp.getheader("Content-Type", "application/json")
            streaming = ("text/event-stream" in ctype
                         or resp.getheader("Transfer-Encoding") == "chunked")
            if streaming and not verify_items:
                # Relay event by event: the body is forwarded as upstream wrote it
                # except for the model id, which llama-swap fills with the tier it
                # actually ran (`chat`, `tool`, `rag`). Those ids are ops-only; the
                # client asked for `auto` and that is what it must read back.
                if gone.is_set():
                    conn.close()
                    return self._client_left(path)
                self.send_response(resp.status)
                self.send_header("Content-Type", ctype)
                # One header emitter for both the relay and the buffered path: the
                # sanitizer and the route vocabulary live there, not here.
                self._route_headers(route, model, why, ms, budget, None)
                # connection-close framing: simplest reliable way to relay SSE verbatim
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.close_connection = True
                self.end_headers()
                try:
                    self._relay_repair(resp, allowed, self._public_model(path))
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    conn.close()
                return

            data = self._read_buffered(resp, conn, gone)
            conn.close()
            # Read the generation split now: every later stage (json repair, the
            # verifier, the rewrite) replaces `data` with a different body, and
            # only this one carries the timings of the answer being measured.
            timings = upstream_timings(data) if (route == "synth"
                                                 and SYNTH_TRACE) else {}
            if data is None:
                # The client is gone: the answer has nowhere to go, and the slot
                # is free again. No status, no body — the socket is already closed.
                return self._client_left(path)
        finally:
            done.set()
        if post is not None and resp.status < 400:
            # A route-level reshape of the finished body (embeddings: honour
            # `dimensions`). Nothing has been written to the client yet, so a
            # request the route cannot honour becomes a 400 here.
            try:
                data = post(data)
            except ValueError as exc:
                return self._json(400, {"error": {"message": str(exc),
                                                  "type": "invalid_request_error"}})
        if resp.status >= 400:
            # An upstream refusal (a parameter llama-server does not accept, a
            # body it cannot fit) is a JSON error object, whatever the client
            # asked for: OpenAI answers 400 with `{"error": ...}` even on
            # `stream: true`. A streamed request used to hand that body to
            # `_sse_bytes`, which could not find a `choices` array and emitted
            # `data: [DONE]` alone — the client read HTTP 400 and no message
            # (measured on the board, 8 Dec 2026: `n: 2` -> 400 + `data:
            # [DONE]`).
            # An image the vision encoder could not decode is the one upstream
            # error worth restating: `Failed to load image or audio file` names
            # neither the format nor the fix (see `image_decode_error`).
            data = image_decode_error(raw, data) or data
            data = self._public_payload(data, self._public_model(path))
            self.send_response(resp.status)
            self.send_header("Content-Type", "application/json")
            self._route_headers(route, model, why, ms, budget, None)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if self._json_stream:
            # Early routes (a concrete model id, a route name) call _forward
            # before the chat branch reads `stream`: the client still wants SSE.
            client_stream = True
        if allowed is not None:
            data = self._repair_json(data, allowed)
        if schemas:
            data = self._coerce_json(data, schemas, forced)
        if schemas and forced:
            data = self._ensure_call(data, raw, path, forced, schemas)

        # Last chance for a closed-book fact on the tool tier: a call is the
        # answer, prose is an invention (see `prose_without_a_call`).
        refused = ""
        if closed_fact and resp.status < 400 and prose_without_a_call(data):
            data = with_text_answer(data, self._refusal_text(question))
            refused = "refused"
            log("route=%s model=%s by=%s refused: a tool turn answered in prose"
                % (route, model, why))

        extra = {}
        trace = {}
        if refused:
            extra["X-Verify"] = refused
        if ledger:
            data, extra = self._guard_ledger(
                data, raw, ledger, path, question or getattr(self, "_asked", ""))
        elif verify_items is not None:
            data = self._best_sample(data, raw, path, verify_items)
            trace["evidence"] = len(verify_items)
            t_verify = time.time()
            data, extra = self._verify_payload(data, verify_items, question, model,
                                               path, trace)
            trace["verify_ms"] = (time.time() - t_verify) * 1000.0
            log("verify=%s ratio=%s claims=%s"
                % (extra.get("X-Verify", "-"), extra.get("X-Verify-Ratio", "-"),
                   extra.get("X-Verify-Claims", "-")))
            if route == "synth" and SYNTH_TRACE:
                trace["calls"] = getattr(self, "_model_calls", -1)
                log(synth_trace(model, timings, (time.time() - started) * 1000.0,
                                extra, trace))

        # The ledger numbering is machine data and the verifier has already read
        # it, so it goes before either emission path: the JSON body below and the
        # re-emitted SSE above both hand the client the answer as it is here.
        data = self._strip_answer_ids(data)

        if self._json_wants:
            # Last, so that a verifier that appended "Sources:" or a denial
            # cannot break the JSON contract the client asked for.
            data, json_extra = self._json_enforce(data, path, model, question)
            extra.update(json_extra)

        if client_stream and not streaming:
            # The answer was buffered so it could be verified; hand the client the
            # SSE it asked for instead of a JSON body it cannot parse. One text
            # delta per line keeps the renderer smooth without pretending to be a
            # token stream.
            body = self._sse_bytes(data, self._public_model(path),
                                   include_usage=getattr(self, "_include_usage", False))
            self.send_response(resp.status)
            self.send_header("Content-Type", "text/event-stream")
            self._route_headers(route, model, why, ms, budget, extra)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()
            self.wfile.write(body)
            return

        data = self._public_payload(data, self._public_model(path))
        self.send_response(resp.status)
        self.send_header("Content-Type", ctype)
        self._route_headers(route, model, why, ms, budget, extra)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _emit_samples(self, raw, path, model, route, why, ms, budget, allowed,
                      verify_items, question, client_stream, schemas, forced,
                      ledger, samples):
        """Answer `n` > 1 with n real completions: one pipeline run each.

        Every run is exactly what a single request would have been — same route,
        same budget, same verification — so a choice is never a copy of another
        and the router never pretends its slot is parallel. The bodies are
        merged (choices re-indexed, usage summed) and emitted once: JSON, or one
        SSE stream built from the merged body when the client asked for one. On a
        CPU board this is sequential by necessity; the cap lives in MAX_CHOICES.
        """
        try:
            body = json.loads(raw or b"{}")
        except Exception:
            body = {}
        if not isinstance(body, dict):
            return self._json(400, {"error": {"message": "invalid json"}})
        body["n"] = 1
        stream_wanted = bool(body.get("stream")) or self._json_stream
        body.pop("stream", None)
        body.pop("stream_options", None)
        once = json.dumps(body).encode()
        replies = []
        # A `response_format` turn asked for a stream is buffered and re-emitted
        # by `_forward`; keep that flag off while sampling so each run hands back
        # the JSON body the merge needs, and re-emit one stream at the end.
        json_stream = self._json_stream
        self._json_stream = False
        self._collecting = True
        try:
            for _ in range(samples):
                with CapturedReply(self) as captured:
                    self._forward(once, path, model, route, why, ms, budget, allowed,
                                  verify_items, question, False, schemas, forced, ledger)
                replies.append(captured)
        finally:
            self._collecting = False
            self._json_stream = json_stream
        log("n=%d: %d choice(s) drawn sequentially" % (samples, len(replies)))
        for reply in replies:
            if reply.status >= 400:
                # The first failing run is the honest answer to the whole
                # request: never merge a partial set of choices.
                return self._json(reply.status, json.loads(reply.body or b"{}"))
        payloads = []
        for reply in replies:
            try:
                payloads.append(json.loads(reply.body or b"{}"))
            except Exception:
                return self._json(502, {"error": {
                    "message": "a sampled completion could not be read",
                    "type": "upstream_error"}})
        merged = self._public_payload(
            json.dumps(merge_choice_payloads(payloads)).encode(),
            self._public_model(path))
        if stream_wanted:
            out = self._sse_bytes(merged, self._public_model(path),
                                  include_usage=getattr(self, "_include_usage", False))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self._route_headers(route, model, why, ms, budget, None)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()
            self.wfile.write(out)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self._route_headers(route, model, why, ms, budget, None)
        self.send_header("Content-Length", str(len(merged)))
        self.end_headers()
        self.wfile.write(merged)

    @staticmethod
    def _strip_answer_ids(data: bytes) -> bytes:
        """Remove the ledger numbering from a buffered answer body.

        Only the prose is touched: a tool-call body, an error body or a body
        that carries no string content is returned as it arrived.
        """
        try:
            payload = json.loads(data or b"{}")
            message = payload["choices"][0]["message"]
            content = message.get("content")
        except Exception:
            return data
        if not isinstance(content, str):
            return data
        changed = False
        for key in ("content", "reasoning_content"):
            value = message.get(key)
            if not isinstance(value, str):
                continue
            clean = strip_template_tokens(strip_ids(value))
            if clean != value:
                message[key] = clean
                changed = True
        if not changed:
            return data
        return json.dumps(payload, ensure_ascii=False).encode()

    @staticmethod
    def _public_model(path: str) -> str:
        """The only model ids a client may see: `auto` and `embedding-model`.

        llama-swap knows the real tiers (`chat`, `tool`, `rag`, `deep`, ...) and
        answers with whichever one ran. Those are ops ids: the public surface is
        `auto` for every chat/completion and `embedding-model` for embeddings,
        so a response must be relabelled before it leaves the router.
        """
        return ("embedding-model" if path.split("?")[0].startswith("/v1/embeddings")
                else "auto")

    @staticmethod
    def _public_payload(data: bytes, public: str) -> bytes:
        """Relabel the `model` field of a buffered upstream body, in place.

        A body that is not a JSON object or has no `model` is returned untouched;
        everything else (choices, usage, finish_reason, tool calls) is preserved.
        """
        try:
            payload = json.loads(data or b"{}")
        except Exception:
            return data
        if not isinstance(payload, dict) or "model" not in payload:
            return data
        payload["model"] = public
        return json.dumps(payload, ensure_ascii=False).encode()

    def _route_headers(self, route, model, why, ms, budget, extra):
        # X-Route names a routing decision, never a model id and never a string
        # copied from the request (see wire_route/header_safe). Every value here
        # goes through the one sanitizer, including X-Route-By, which can carry a
        # classifier label.
        self.send_header("X-Route", header_safe(wire_route(route)))
        # The internal tier id stays in the journal; the header names the public
        # model the client asked for.
        self.send_header("X-Route-Model",
                         "embedding-model" if route == "embedding" else "auto")
        self.send_header("X-Route-By", header_safe(why, 48))
        self.send_header("X-Route-Ms", "%.1f" % ms)
        if budget is not None:
            self.send_header("X-Route-Budget", str(budget))
        for key, value in (extra or {}).items():
            self.send_header(key, header_safe(value))
        self.send_header("X-Accel-Buffering", "no")

    def _best_sample(self, data: bytes, raw: bytes, path: str, items) -> bytes:
        """Draw SYNTH_SAMPLES-1 more answers and keep the best-supported one."""
        if SYNTH_SAMPLES <= 1:
            return data
        try:
            first = json.loads(data or b"{}")
            first_text = first["choices"][0]["message"].get("content") or ""
        except Exception:
            return data
        best, best_key = data, (0, 0.0)
        r = G.verify(first_text, items, embed, VERIFY_MIN,
                     nli_fn=judge_score, nli_min=JUDGE_MIN)
        best_key = (r["supported"], r["ratio"])
        for _ in range(SYNTH_SAMPLES - 1):
            conn, headers = self._upstream("POST", path)
            try:
                conn.request("POST", path, body=raw, headers=headers)
                resp = conn.getresponse()
                candidate = resp.read()
                text = json.loads(candidate)["choices"][0]["message"].get("content") or ""
                r = G.verify(text, items, embed, VERIFY_MIN,
                             nli_fn=judge_score, nli_min=JUDGE_MIN)
                key = (r["supported"], r["ratio"])
                if key > best_key:
                    best, best_key = candidate, key
            except Exception as exc:
                log("extra sample failed: %s" % exc)
            finally:
                conn.close()
        log("self-consistency: kept %d/%d supported" % best_key)
        return best

    def _guard_ledger(self, data: bytes, raw: bytes, ledger: str, path: str,
                      question: str = ""):
        """An answer written from a ledger may not add a fact of its own.

        Measured on this board (1 Dec 2026): asked to report "nothing fits", the
        1.7B invented a model and a shop URL ("LG WM2000B ... amazon.it/...-
        2026-01-01-..."). The sentence-level verifier is blind to it (compact
        records score 0/3 "supported"), so the check is on the three things that
        cannot be paraphrased: a number with a unit, a URL, and a model code.
        One retry naming the offenders, then the offending lines are dropped and
        the client is told: a fabricated link must never reach the user.
        """
        try:
            payload = json.loads(data or b"{}")
            message = payload["choices"][0]["message"]
            content = message.get("content") or ""
        except Exception:
            return data, {}
        if message.get("tool_calls") or not str(content).strip():
            return data, {"X-Verify": "skipped"}
        clean = strip_ids(content)
        if clean != content:
            try:
                payload["choices"][0]["message"]["content"] = clean
                data = json.dumps(payload, ensure_ascii=False).encode()
            except Exception:
                pass
        bad = _invented(clean, ledger)
        missing = _needs_records(clean, ledger)
        if not bad and not missing:
            return data, {"X-Verify": "ledger-pass"}
        log("ledger guard: %d invented item(s), records cited=%s: %s"
            % (len(bad), not missing, ", ".join(sorted(set(bad))[:5])))
        if bad:
            complaint = ("These are not in the data: %s."
                         % ", ".join(sorted(set(bad))[:5]))
        else:
            complaint = ("The answer names none of the records, while the data "
                         "carries candidates.")
        try:
            body = json.loads(raw or b"{}")
        except Exception:
            body = {}
        body["messages"] = list(body.get("messages") or []) + [
            {"role": "user", "content": (
                "%s Rewrite the answer using only the records that are present, "
                "with the same names, numbers and links, and name the candidates "
                "the records carry. If no record starts with 'fits:' then nothing "
                "qualifies, and the answer must say so." % complaint)}]
        conn, headers = self._upstream("POST", path)
        try:
            conn.request("POST", path, body=json.dumps(body).encode(), headers=headers)
            resp = conn.getresponse()
            retry = resp.read()
            second = json.loads(retry or b"{}")["choices"][0]["message"].get("content") or ""
        except Exception as exc:
            log("ledger guard retry failed: %s" % exc)
            return data, {"X-Verify": "ledger-fail"}
        finally:
            conn.close()
        still = _invented(second, ledger)
        cleaned = strip_ids(second)
        changed = bool(still) or _needs_records(cleaned, ledger)
        dropped = 0
        if changed:
            cleaned, dropped = _drop_invented_lines(cleaned, ledger)
            if _needs_records(cleaned, ledger):
                cleaned, dropped = "", 0
        if not cleaned.strip():
            # Nothing survived: the model rewrote the whole answer around a
            # fabrication, or answered a candidate ledger without citing one.
            # Hand the client the records themselves — a data block is worse
            # prose than a sentence and infinitely better than an invented price,
            # a shop or a link.
            # The header follows the question's language: without it the
            # fallback guessed from an empty string and answered *"The answer
            # could not be verified..."* to an Italian question (measured 10 Dec
            # 2026, the dryers-none research case).
            # The question the router routed, not the request's last user turn: the
            # research path forwards its own placeholder there, which is how the
            # header kept coming out in English on an Italian question.
            try:
                asked = question or last_user_text(
                    (json.loads(raw or b"{}") or {}).get("messages") or [])
            except Exception:
                asked = question or ""
            lang = ""
            try:
                lang = POLICY.language(asked) if asked else ""
            except Exception:
                lang = ""
            cleaned = ledger_fallback(
                ledger, lang or POLICY.language_guess(
                    "%s\n%s" % (asked or "", ledger or "")))
            dropped = 0
        try:
            payload = json.loads(retry or b"{}")
            message = payload["choices"][0]["message"]
            message["content"] = cleaned + ("\n\n> Verification: %d line(s) removed "
                                            "because they were not in the retrieved "
                                            "data." % dropped if dropped else "")
            retry = json.dumps(payload, ensure_ascii=False).encode()
        except Exception:
            pass
        return retry, {"X-Verify": "ledger-clean" if changed else "ledger-repaired"}

    def _verify_payload(self, data: bytes, items, question: str, model: str, path: str,
                        trace: dict | None = None):
        """Check the answer against the ledger, one bounded repair, then a caveat.

        This is where the stack stops trusting the prose: `verify` returns the
        sentences that no evidence supports. A repair turn is allowed only once
        (a loop here would double the latency of every bad answer), and if the
        rewrite is still ungrounded the client gets the answer with an explicit
        warning instead of a confident fabrication.
        """
        try:
            payload = json.loads(data or b"{}")
            message = payload["choices"][0]["message"]
            content = message.get("content") or ""
        except Exception:
            return data, {}
        if message.get("tool_calls") or not str(content).strip():
            return data, {"X-Verify": "skipped"}

        def measure(text: str):
            """`G.verify`, or None when the verifier cannot run at all.

            The verifier embeds the ledger and the claims against the resident
            embedder, and that call can time out: the board is saturated by the
            generation that just happened, and the embedder holds two threads
            against it. Measured on the board, 8 Dec 2026, minutes apart in the
            same battery: `tool surface: embedding failed (TimeoutError)` at
            14:00:09, then a `synth` turn that hung 120 s and closed its socket
            with no status at all. A measurement that cannot run must cost the
            measurement, never the answer — the same rule `grounding.select_tools`
            follows for the tool surface.
            """
            try:
                return G.verify(text, items, embed, VERIFY_MIN, question=question,
                                nli_fn=judge_score, nli_min=JUDGE_MIN)
            except Exception as exc:
                log("verify unavailable: %s: %s" % (type(exc).__name__, exc))
                return None

        result = measure(content)
        if result is None:
            # The turn goes out as the model wrote it, marked for what it is:
            # no `pass` claim (nothing was checked) and no caveat (which would
            # have to name sentences the verifier never scored).
            return data, {"X-Verify": "unavailable"}
        extra = {"X-Verify": "pass" if result["ratio"] >= VERIFY_MIN_RATIO else "fail",
                 "X-Verify-Ratio": "%.2f" % result["ratio"],
                 "X-Verify-Claims": "%d/%d" % (result["supported"], result["total"])}
        # One unsupported sentence is normally tolerated (a paraphrase can read
        # badly to a cosine), but a wrong RELATION is not: "X è il corriere" over
        # a payload that never says it is a confident fabrication even when every
        # name in it is real. That one sentence justifies the repair turn alone.
        relation_error = bool(result.get("relations"))
        flagged_roles = set()
        for claim in result.get("relations") or []:
            flagged_roles |= G.roles_of(claim)
        if (result["ratio"] < VERIFY_MIN_RATIO and result["unsupported"]
                and (relation_error or (result["total"] - result["supported"]) >= 2)):
            if VERIFY_REPAIR:
                # A rewrite can rephrase an answer; it cannot invent the evidence.
                # When the relation the question asks for is in no evidence line,
                # the truthful output is the denial appended below, and the model
                # would only spend two minutes writing a different invention
                # (the `g_gap` case: asked for a courier, the ledger names only a
                # supplier).
                absent = [role for role in sorted(G.roles_of(question))
                          if not any(role in (i.get("text") or "").lower()
                                     for i in items)]
                hopeless = bool(absent) and all(
                    any(role in claim.lower() for role in absent)
                    for claim in result["unsupported"])
                t_repair = time.time()
                rewritten = None
                if hopeless:
                    log("rewrite skipped: no evidence states %s" % ", ".join(absent))
                else:
                    # Only the flagged sentences: the supported ones are the part
                    # the model got right.
                    rewritten = self._repair_sentences(content, items,
                                                       result["unsupported"], model, path)
                    if not rewritten:
                        rewritten = self._repair_answer(question, content, items,
                                                        result["unsupported"], model, path)
                if trace is not None:
                    trace["repair_ms"] = (time.time() - t_repair) * 1000.0
                second = measure(rewritten) if rewritten else None
                if second is not None:
                    # One rewrite is allowed, not one downgrade: measured on the
                    # board, 8 Dec 2026, a synthweb turn went 3/5 -> 4/5 (kept)
                    # but another went 3/5 -> 3/5 with a *different* wrong
                    # sentence after 32 s. The rewrite earns its place only when
                    # the verifier supports at least as much of it as of the
                    # answer it replaces; otherwise the first answer stands and
                    # the caveat below tells the user what is unsupported.
                    if second["ratio"] >= result["ratio"]:
                        content, result = rewritten, second
                        extra["X-Verify"] = "repaired"
                        extra["X-Verify-Ratio"] = "%.2f" % second["ratio"]
                        extra["X-Verify-Claims"] = "%d/%d" % (second["supported"],
                                                              second["total"])
                    else:
                        extra["X-Verify"] = "repair-rejected"
                        log("repair rejected: ratio %.2f -> %.2f, keeping the first answer"
                            % (result["ratio"], second["ratio"]))
            missing = result["total"] - result["supported"]
            if (missing >= 2 or result.get("relations")) and result["ratio"] < VERIFY_MIN_RATIO:
                content = (str(content).rstrip() + "\n\n"
                           + G.caveat_text(missing, result["total"], question,
                                          language_code(question)))
                extra["X-Verify"] = "caveat"
        # A role the question asks for and no evidence states is an answer, not a
        # gap: the user asked "which courier?", and "not stated" is the truthful
        # reply. Two ways to get here — the model invented the role and the repair
        # removed it, or it silently dropped the question. Both are covered, and
        # neither adds a fact: the check just proved the role is absent from every
        # evidence item.
        asked = G.roles_of(question) | flagged_roles
        if asked and not result.get("relations"):
            absent = [role for role in sorted(asked)
                      if role not in str(content).lower()
                      and not any(role in (i.get("text") or "").lower() for i in items)]
            if absent:
                content = (str(content).rstrip() + "\n\n"
                           + G.denial_text(absent, question, language_code(question)))
                extra["X-Verify"] = "%s+denial" % extra.get("X-Verify", "pass")
        # An answer with claims and no [S#] reads as if it came from memory even
        # when every sentence is grounded (measured on "chi è Gerry Scotti?":
        # 6/6 supported, zero citations). One full regeneration costs ~100 s on
        # this board, so the sources are attached deterministically instead.
        if result["total"] and G.citation_count(content) == 0 and items:
            sources = []
            for item in items:
                url = (item.get("source") or "").strip()
                if url and url not in sources:
                    sources.append(url)
            if sources:
                head = "\n\nSources:\n"
                content = str(content).rstrip() + head + "\n".join(
                    "- %s" % url for url in sources[:4])
                extra["X-Verify"] = "%s+sources" % extra.get("X-Verify", "pass")
        message["content"] = content
        payload["choices"][0]["message"] = message
        return json.dumps(payload, ensure_ascii=False).encode(), extra

    def _repair_sentences(self, answer: str, items, unsupported, model: str, path: str):
        """Rewrite only the flagged sentences, in place; None if nothing applied.

        Measured on the board, 9 Dec 2026 (`synthweb`): the whole-answer rewrite
        cost 183 s of a 320 s turn, and the verifier then kept the first answer
        anyway - the user paid three minutes for a caveat. The same job done per
        sentence sends the (short) evidence plus two or three sentences and asks
        for two or three back: prefill stays the ledger, decode drops from ~250
        tokens to ~40, and the sentences that were already supported are never
        touched, which is what the "one downgrade is not one rewrite" rule exists
        to prevent.
        """
        numbered = "\n".join("%d. %s" % (i + 1, claim)
                             for i, claim in enumerate(unsupported))
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": (
                    "Correggi SOLO le frasi indicate, usando esclusivamente i dati "
                    "dell'evidenza. Ogni frase corretta deve finire con la citazione "
                    "[S#] della riga da cui viene. Se l'evidenza non contiene quel "
                    "dato scrivi DROP. Rispondi con una riga per frase, nello stesso "
                    "ordine, numerata come qui, senza altro testo.")},
                {"role": "user", "content": (
                    "EVIDENZA:\n%s\n\nFRASI DA CORREGGERE:\n%s"
                    % (G.evidence_block(items), numbered))},
            ],
            "temperature": 0,
            "max_tokens": min(REPAIR_SENTENCE_TOKENS, 60 + 40 * len(unsupported)),
            "reasoning_budget_tokens": 0,
            "chat_template_kwargs": {"enable_thinking": False},
            "stream": False,
        }
        conn = None
        try:
            conn, headers = self._upstream("POST", path)
            conn.request("POST", path, body=json.dumps(body).encode(), headers=headers)
            resp = conn.getresponse()
            payload = json.loads(resp.read() or b"{}")
        except Exception as exc:
            log("sentence rewrite failed: %s" % exc)
            return None
        finally:
            if conn is not None:
                conn.close()
        text = (payload["choices"][0]["message"].get("content") or "") if payload.get(
            "choices") else ""
        fixes = {}
        for line in str(text).splitlines():
            match = re.match(r"\s*(\d{1,2})\s*[.)]\s*(.+?)\s*$", line)
            if not match:
                continue
            index = int(match.group(1)) - 1
            if 0 <= index < len(unsupported):
                fixes[index] = match.group(2)
        if not fixes:
            log("sentence rewrite: no numbered line in the reply")
            return None
        out, applied = answer, 0
        for index, replacement in sorted(fixes.items()):
            rx = _sentence_rx(unsupported[index])
            if rx is None or not rx.search(out):
                continue
            if replacement.strip().rstrip(".").upper() == "DROP":
                out = rx.sub("", out, count=1)
            else:
                out = rx.sub(lambda _m, r=replacement: r, out, count=1)
            applied += 1
        if not applied:
            log("sentence rewrite: none of the %d sentence(s) could be located"
                % len(fixes))
            return None
        # A removed sentence leaves its punctuation and a double space behind.
        out = re.sub(r"[ \t]{2,}", " ", out)
        out = re.sub(r"\n{3,}", "\n\n", out)
        log("sentence rewrite: %d/%d sentence(s), %d dropped"
            % (applied, len(unsupported),
               sum(1 for r in fixes.values() if r.strip().rstrip(".").upper() == "DROP")))
        return out.strip() or None

    def _repair_answer(self, question: str, answer: str, items, unsupported, model: str,
                       path: str):
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": G.grounding_note(items)},
                {"role": "user", "content": question or "Answer using only the evidence."},
                {"role": "assistant", "content": answer},
                {"role": "user", "content": G.repair_note(unsupported, items)},
            ],
            "temperature": SYNTH_TEMPERATURE,
            # The rewrite is a shorter, denser answer than the original, not a
            # new essay: the ledger cap (measured: the useful list fits in ~250
            # tokens) is what the repair needs, and at 7 tok/s the difference
            # between 400 and 280 is ~17 s of wall clock on every bad turn.
            "max_tokens": min(SYNTH_MIN_TOKENS, LEDGER_MAX_TOKENS),
            "stream": False,
        }
        conn, headers = self._upstream("POST", path)
        try:
            conn.request("POST", path, body=json.dumps(body).encode(), headers=headers)
            resp = conn.getresponse()
            payload = json.loads(resp.read() or b"{}")
            return (payload["choices"][0]["message"].get("content") or "").strip() or None
        except Exception as exc:
            log("repair turn failed: %s" % exc)
            return None
        finally:
            conn.close()

    def _json_enforce(self, data: bytes, path: str, model: str,
                      question: str = "") -> tuple[bytes, dict]:
        """Deliver the JSON value a `response_format` request asked for.

        Extraction first (the value is usually already in the text, behind a
        fence or a sentence), one cold rewrite when it is not, and an honest
        `X-Json: invalid` header when even that fails — never a silent prose
        body labelled as JSON. A tool call is not an answer: the client has to
        run it and come back, so it passes through untouched.
        """
        wants = self._json_wants or {}
        try:
            payload = json.loads(data or b"{}")
            choice = payload["choices"][0]
            message = choice.get("message")
        except Exception:
            return data, {}
        if not isinstance(message, dict) or message.get("tool_calls"):
            return data, {}
        content = message.get("content")
        if not isinstance(content, str):
            return data, {}
        # An empty content is not an answer, and it is not nothing either: most
        # often the whole budget went into the thought block (finish_reason
        # length) and the client sees a blank message. The contract still owes
        # one rewrite or an honest `X-Json` label, so it falls through instead
        # of returning silence.
        extra = {}
        value = json_value(content)
        missing = json_missing(value, wants.get("schema"))
        if value is None or missing:
            repaired, usage = self._json_repair(
                (question or self._json_question or "")[:1500], content, path,
                model, wants, missing)
            second = json_value(repaired or "")
            if second is None or json_missing(second, wants.get("schema")):
                log("json: no valid value after one repair turn (finish=%s)"
                    % choice.get("finish_reason"))
                return data, {"X-Json": "invalid"}
            value = second
            extra["X-Json"] = "repaired"
            if isinstance(usage, dict) and isinstance(payload.get("usage"), dict):
                for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    if isinstance(usage.get(key), int) \
                            and isinstance(payload["usage"].get(key), int):
                        payload["usage"][key] += usage[key]
        else:
            text = json.dumps(value, ensure_ascii=False)
            if text != content.strip():
                extra["X-Json"] = "extracted"
        message["content"] = json.dumps(value, ensure_ascii=False)
        if choice.get("finish_reason") == "length":
            # The value is complete: "length" described the wrapper that was
            # discarded, not the answer.
            choice["finish_reason"] = "stop"
            extra.setdefault("X-Json", "extracted")
        return json.dumps(payload, ensure_ascii=False).encode(), extra

    def _json_repair(self, question: str, answer: str, path: str, model: str,
                     wants: dict, missing: list) -> tuple[str | None, dict | None]:
        """One cold rewrite of a non-JSON answer into a JSON value."""
        note = JSON_NOTE
        if missing:
            note += " The value must carry these keys: %s." % ", ".join(missing)
        schema = wants.get("schema")
        if schema:
            note += " JSON schema: %s" % json.dumps(schema, ensure_ascii=False)[:1200]
        if not (answer or "").strip():
            # There is nothing to reformat: the first turn spent its budget
            # thinking and returned no content. Answer the question instead.
            prompt = ("Question: %s\n\nReturn ONE valid JSON value that answers it."
                      % (question or "(not available)"))
        else:
            prompt = ("Question: %s\n\nPrevious reply (not valid JSON):\n%s\n\n"
                      "Rewrite it as ONE valid JSON value, surrounded by nothing else. "
                      "Change only the formatting, never the content."
                      % (question or "(not available)", answer[:4000]))
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": note},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "reasoning_budget_tokens": 0,
            "chat_template_kwargs": {"enable_thinking": False},
            "max_tokens": JSON_REPAIR_TOKENS,
            "stream": False,
        }
        conn, headers = self._upstream("POST", path)
        try:
            conn.request("POST", path, body=json.dumps(body).encode(), headers=headers)
            resp = conn.getresponse()
            payload = json.loads(resp.read() or b"{}")
            text = (payload["choices"][0]["message"].get("content") or "").strip()
            return (text or None), payload.get("usage")
        except Exception as exc:
            log("json repair turn failed: %s" % exc)
            return None, None
        finally:
            conn.close()

    @staticmethod
    def _sse_bytes(data: bytes, model: str, include_usage: bool = False) -> bytes:
        """Re-emit a buffered completion as SSE without losing its contract.

        The buffer was accumulated so the verifier could act on it, but the
        client asked for a stream and must still read what OpenAI promises:
        the finish_reason the model actually produced and, when
        `stream_options.include_usage` was set, the usage chunk. Hardcoding
        "stop" used to report a `length` cut as a normal end, and the usage
        chunk was absent on every `synth`/ledger answer (measured on the board,
        6 Dec 2026: the native `fast` stream carried usage, the buffered
        `synth` stream did not).
        """
        try:
            payload = json.loads(data or b"{}")
            choices = [c for c in (payload.get("choices") or []) if isinstance(c, dict)]
            if not choices:
                raise ValueError("no choices")
            usage = payload.get("usage") if include_usage else None
            ident = payload.get("id") or "chatcmpl-router"
            created = payload.get("created") or int(time.time())
        except Exception:
            # Not a completion. An empty stream would hide why: the one event
            # below tells the client something went wrong, and the caller stops
            # before this point for a real upstream error (see `_forward`).
            return (b'data: {"error": {"message": "upstream returned no '
                    b'completion", "type": "upstream_error"}}\n\ndata: [DONE]\n\n')
        chunk_id = ident

        def event(index, delta, finish=None):
            return b"data: " + json.dumps(
                {"id": chunk_id, "object": "chat.completion.chunk", "created": created,
                 "model": model,
                 "choices": [{"index": index, "delta": delta, "finish_reason": finish}]},
                ensure_ascii=False).encode() + b"\n\n"

        def usage_event():
            # OpenAI's shape: a final chunk with no choices and the totals. It
            # comes after the finish_reason chunk and before [DONE].
            return b"data: " + json.dumps(
                {"id": chunk_id, "object": "chat.completion.chunk", "created": created,
                 "model": model, "choices": [], "usage": usage},
                ensure_ascii=False).encode() + b"\n\n"

        out = []
        # Every choice is emitted with its own index: `n > 1` merges several
        # completions into one body (see `_emit_samples`), and a client reading
        # the stream keys on `choices[].index`. A single-choice body produces
        # exactly the events it always did.
        for index, choice in enumerate(choices):
            message = choice.get("message") or {}
            content = message.get("content") or ""
            calls = message.get("tool_calls") or []
            finish = choice.get("finish_reason") or "stop"
            out.append(event(index, {"role": "assistant", "content": ""}))
            if calls:
                # A buffered tool call has to be re-emitted as SSE tool_calls: the
                # client (Open WebUI) executes what it reads in the stream, and a
                # `content` field would just be printed as text.
                emitted = []
                for i, call in enumerate(calls):
                    if not isinstance(call, dict):
                        continue
                    fn = dict(call.get("function") or {})
                    emitted.append({"index": i, "id": call.get("id") or "call_%d" % i,
                                    "type": call.get("type") or "function", "function": fn})
                if emitted:
                    out.append(event(index, {"tool_calls": emitted}))
                out.append(event(index, {}, "tool_calls"))
                continue
            for start in range(0, len(content), 60):
                out.append(event(index, {"content": content[start:start + 60]}))
            out.append(event(index, {}, finish))
        if usage:
            out.append(usage_event())
        out.append(b"data: [DONE]\n\n")
        return b"".join(out)

    def _repair_json(self, data: bytes, allowed: set) -> bytes:
        """Non-streaming: `content` holding a text tool call becomes `tool_calls`.

        Also the one place where a *native* call with broken arguments can be
        fixed before the client stores it: a turn cut by max_tokens returns its
        `tool_calls` with the JSON still open (see sanitize_tool_calls), and that
        string is what kills every later request at llama.cpp's template render.
        """
        try:
            payload = json.loads(data or b"{}")
        except Exception:
            return data
        fired = 0
        closed = 0
        for choice in payload.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            message = choice.get("message")
            if not isinstance(message, dict):
                continue
            if repair_message(message, allowed):
                choice["finish_reason"] = "tool_calls"
                fired += 1
            closed += sanitize_tool_calls([message])
        if fired:
            log("repaired %d text tool call(s) into tool_calls" % fired)
        if not (fired or closed):
            return data
        return json.dumps(payload, ensure_ascii=False).encode()

    def _coerce_json(self, data: bytes, schemas: dict, forced: str | None) -> bytes:
        """Validate the names/arguments of the model's own tool calls, in place."""
        try:
            payload = json.loads(data or b"{}")
            choice = payload["choices"][0]
            message = choice["message"]
        except Exception:
            return data
        if not coerce_calls(message, schemas, forced):
            return data
        if not message.get("tool_calls") and choice.get("finish_reason") == "tool_calls":
            choice["finish_reason"] = "stop"
        return json.dumps(payload, ensure_ascii=False).encode()

    def _ensure_call(self, data: bytes, raw: bytes, path: str, forced: str,
                     schemas: dict) -> bytes:
        """One retry when a forced turn answered in prose instead of calling.

        `tool_choice` is a contract: a named function or `"required"` means the
        client will run a call, and a prose answer leaves it with nothing to run.
        Measured on the board, 8 Dec 2026: `tool_choice: "required"` on an
        explanation question ("spiega cosa sono i gatti") made the 1.2B refuse in
        prose — a *system* nudge did not help (0/3), while one extra *user* turn
        ("Call <tool> now...") produced the call (3/3). The retry is bounded to
        one turn, keeps the forced schema alone, and only runs when the first
        attempt produced no call at all, so a working turn pays nothing.
        """
        try:
            payload = json.loads(data or b"{}")
            message = payload["choices"][0]["message"]
        except Exception:
            return data
        if message.get("tool_calls"):
            return data
        try:
            body = json.loads(raw or b"{}")
        except Exception:
            return data
        tools = [t for t in (body.get("tools") or [])
                 if ((t.get("function") or t).get("name")) == forced]
        # The first attempt carries FORCE_NUDGE ("do not answer from memory"),
        # which is what pushes a 1.2B into prose when the question has nothing
        # to do with the tool (measured: 0/3 with it, 3/3 without). The retry
        # swaps it for a function-calling instruction and adds one user turn.
        msgs = [m for m in (body.get("messages") or [])
                if not (isinstance(m, dict) and m.get("role") == "system"
                        and FORCE_NUDGE in str(m.get("content") or ""))]
        msgs = [{"role": "system",
                 "content": "You are a function-calling engine. Emit exactly one "
                            "tool call."}] + msgs + [{
            "role": "user",
            "content": ("Call %s now, choosing sensible arguments for it. "
                        "Do not answer in prose." % forced)}]
        retry = {"model": body.get("model") or "tool", "messages": msgs,
                 "tools": tools, "stream": False, "temperature": 0,
                 "max_tokens": 192, "reasoning_budget_tokens": 0}
        if tools:
            retry["tool_choice"] = {"type": "function", "function": {"name": forced}}
        conn, headers = self._upstream("POST", path)
        try:
            conn.request("POST", path, body=json.dumps(retry).encode(), headers=headers)
            resp = conn.getresponse()
            candidate = resp.read()
            fixed = self._coerce_json(candidate, schemas, forced)
            parsed = json.loads(fixed or b"{}")
            if parsed["choices"][0]["message"].get("tool_calls"):
                log("tool_choice=%s: prose on the first turn, one retry produced the call"
                    % forced)
                return fixed
            log("tool_choice=%s: still no call after the retry" % forced)
        except Exception as exc:
            log("tool_choice retry failed: %s" % exc)
        finally:
            conn.close()
        return data

    # -- MCP meta-tools: the two calls the router emits itself ------------------
    def _meta_arguments(self, meta: dict, question: str):
        """(tool, args) for the run_tool hop, compiled by the RAG model."""
        matched = meta.get("matched") or []
        if not matched:
            return None
        for attempt in range(2):
            body = {"model": META_ARGS_MODEL,
                    "messages": MT.arguments_prompt(matched, question,
                                                    evidence=meta.get("evidence") or ""),
                    "temperature": 0, "max_tokens": META_ARGS_TOKENS,
                    "stream": False, "reasoning_budget_tokens": 0,
                    "chat_template_kwargs": {"enable_thinking": False}}
            conn, headers = self._upstream("POST", "/v1/chat/completions")
            try:
                conn.request("POST", "/v1/chat/completions",
                             body=json.dumps(body).encode(), headers=headers)
                resp = conn.getresponse()
                payload = json.loads(resp.read() or b"{}")
                content = payload["choices"][0]["message"].get("content") or ""
            except Exception as exc:
                log("meta: arguments turn failed: %s" % exc)
                return None
            finally:
                conn.close()
            found = MT.pick(MT.extract_json(content), matched)
            if found and found[0].endswith("math_eval"):
                expr = str((found[1] or {}).get("expression") or "")
                if not any(ch.isdigit() for ch in expr):
                    # `length_of_bridge` is a symbol, not a calculation: the
                    # model wrote a placeholder instead of the numbers.
                    log("meta: math_eval without digits (%r), retry" % expr)
                    found = None
            if found:
                log("meta: %s(%s)" % (found[0], json.dumps(found[1], ensure_ascii=False)[:160]))
                return found
            log("meta: arguments attempt %d invalid: %s" % (attempt + 1, content[:160]))
        return None

    def _emit_tool_calls(self, route: str, why: str, calls: list, stream: bool,
                         t0: float, tools: list | None = None):
        """Answer with the tool call(s) the client has to execute.

        One turn can carry several calls: Open WebUI runs every call in the
        assistant message before asking for the next turn, so three searches
        cost one model hop instead of three. Arguments go through the shared
        filesystem contract first (see router/files.py), so a path the client
        can see is rewritten to the path the MCP server can see.
        """
        built = []
        flat = {str((c.get("function") or c).get("name") or ""): True
                for c in (tools or [])}
        for call in calls or []:
            if not isinstance(call, dict):
                continue
            name = str(call.get("name") or "")
            args = call.get("args") or call.get("arguments") or {}
            if not name:
                continue
            args = args if isinstance(args, dict) else {}
            # A file one tool produced but no other container can see is
            # copied into /tmp first: the copy is another call in the same
            # turn, so the client runs it before the tool that needs it.
            staged, copies = FILES.stage_plan(name, args)
            for source, target, command in copies:
                terminal = next((n for n in flat
                                 if n == "openterminal_run"
                                 or n.endswith("_openterminal_run")), "")
                if terminal:
                    seed = "%s|cp|%s" % (time.time(), target)
                    ident = "call_" + hashlib.sha1(seed.encode()).hexdigest()[:24]
                    built.append({"id": ident, "type": "function",
                                  "function": {"name": terminal, "arguments":
                                               json.dumps({"command": command,
                                                           "wait": 30})}})
                    log("staged %s -> %s before %s" % (source, target, name))
                else:
                    log("cannot stage %s: no terminal tool in the surface" % target)
            args = staged
            mapped = FILES.rewrite_args(name, args)
            seed = "%s|%s|%s" % (time.time(), name, json.dumps(mapped, sort_keys=True))
            ident = "call_" + hashlib.sha1(seed.encode()).hexdigest()[:24]
            built.append({"id": ident, "type": "function",
                          "function": {"name": name,
                                       "arguments": json.dumps(mapped,
                                                               ensure_ascii=False)}})
        if not built:
            return None
        ident = built[0]["id"]
        payload = {
            "id": "chatcmpl-router-" + ident[-12:], "object": "chat.completion",
            "created": int(time.time()), "model": "auto",
            "choices": [{"index": 0, "finish_reason": "tool_calls",
                         "message": {"role": "assistant", "content": None,
                                     "tool_calls": built}}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }
        data = json.dumps(payload, ensure_ascii=False).encode()
        ms = (time.time() - t0) * 1000.0
        bump(route)
        log("route=%s by=%s %.0fms agent call(s) %s" % (
            route, why, ms,
            ", ".join("%s %s" % (c["function"]["name"], c["function"]["arguments"][:120])
                      for c in built)))
        names = ", ".join(c["function"]["name"] for c in built)
        if stream:
            data = self._sse_bytes(data, "auto",
                                   include_usage=getattr(self, "_include_usage", False))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self._route_headers(route, "auto", why, ms, None, {"X-Meta": names})
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self._route_headers(route, "auto", why, ms, None, {"X-Meta": names})
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _emit_tool_call(self, route: str, why: str, name: str, args: dict,
                        stream: bool, t0: float, tools: list | None = None):
        return self._emit_tool_calls(route, why, [{"name": name, "args": args}],
                                     stream, t0, tools)

    def _computed_items(self, question: str, items: list) -> list:
        """Add the arithmetic the evidence implies as one more `[S#]` record.

        Measured on the board: `multihop` (128 x 2 over two snippets) is the one
        grounded case a 1.7B misses, and it misses it on every model of this
        size — the snippets are read correctly and both are quoted, the product
        is never written. So the product is computed here (Python is exact) and
        enters the ledger like a tool result, and the answer turn reports a
        number it can cite. `router/calc.py` owns the grammar and the premise
        check: an operand that is not in the evidence is rejected, never
        estimated.
        """
        if any(str(i.get("text", "")).startswith("calculation result") for i in items):
            return items
        evidence = G.evidence_block(items)
        if not MT.evidence_query(ask_of(question), evidence):
            return items
        expr = CALC.relation_expr(evidence)
        if not expr:
            expr = CALC.expr_from(self._calc_reply(question, evidence) or "")
        item = CALC.item(expr, evidence)
        if not item:
            log("calc: no expression the evidence proves (%r)" % (expr or ""))
            return items
        item["id"] = "S%d" % (len(items) + 1)
        log("calc: %s -> %s" % (expr, item["text"]))
        return items + [item]

    def _calc_reply(self, question: str, evidence: str) -> str:
        """One short hop: the model writes the expression, it never computes it."""
        try:
            payload = upstream_json("/v1/chat/completions", {
                "model": CALC_MODEL,
                "messages": CALC.compile_prompt(question, evidence),
                "temperature": 0.0, "max_tokens": 64, "stream": False,
                "reasoning_budget_tokens": 0,
                "chat_template_kwargs": {"enable_thinking": False}}, timeout=120)
            return payload["choices"][0]["message"].get("content") or ""
        except Exception as exc:
            log("calc: compiler unavailable (%s)" % exc)
            return ""

    def _synth_ledger(self, items: list, question: str, stream: bool, t0: float,
                      why: str, system: str = "", shape: str = ""):
        # The forwarded body carries the plan's own placeholder, not the user's
        # question: the fallback header and the answer language have to come from what
        # the plan was asked (measured 10 Dec 2026, the dryers-none case).
        self._asked = question or ""
        """Let the model write the answer from a ledger of verified records.

        The plan used to compose the prose itself (Italian templates, one line per
        product, an "cheapest" sentence). That is the part of this router that was
        emulating a model: wording a small model does better, in a language the
        code should not have to know. The plan keeps the facts and the filters;
        the synthesis turn keeps the language and the phrasing.
        """
        body = {
            "model": ROUTE_MODEL["synth"],
            "messages": [
                {"role": "system",
                 "content": system or ledger_prompt(shape, question, items)},
                {"role": "user", "content": "Data:\n%s\n\nQuestion: %s"
                 % (G.evidence_block(items), question)},
            ],
            "temperature": SYNTH_TEMPERATURE,
            "max_tokens": LEDGER_MAX_TOKENS,
            "max_completion_tokens": LEDGER_MAX_TOKENS,
            "stream": False,
            "reasoning_budget_tokens": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        ms = (time.time() - t0) * 1000.0
        log("route=synth by=%s %d ledger item(s) -> model answer" % (why, len(items)))
        return self._forward(json.dumps(body).encode(), "/v1/chat/completions",
                             ROUTE_MODEL["synth"], "synth", why, ms,
                             question=question, client_stream=stream,
                             ledger=G.evidence_block(items) + "\nQUESTION: "
                             + (question or ""))

    def _emit_text(self, route: str, why: str, text: str, stream: bool, t0: float,
                   extra: dict | None = None):
        """Answer with a text the router composed itself (no model call)."""
        payload = {"id": "chatcmpl-router-text", "object": "chat.completion",
                   "created": int(time.time()), "model": "auto",
                   "choices": [{"index": 0, "finish_reason": "stop",
                                "message": {"role": "assistant", "content": text}}],
                   "usage": {"prompt_tokens": 0, "completion_tokens": 0,
                             "total_tokens": 0}}
        data = json.dumps(payload, ensure_ascii=False).encode()
        ms = (time.time() - t0) * 1000.0
        bump(route)
        log("route=%s by=%s %.0fms text %d chars" % (route, why, ms, len(text or "")))
        if stream:
            data = self._sse_bytes(data, "auto",
                                   include_usage=getattr(self, "_include_usage", False))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self._route_headers(route, "auto", why, ms, None,
                                dict(extra or {}, **{"X-Meta": why}))
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self._route_headers(route, "auto", why, ms, None,
                            dict(extra or {}, **{"X-Meta": why}))
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _relay_repair(self, resp, allowed: set | None, public: str) -> None:
        """SSE relay: relabel `model`, rewrite a leaked `<tool_call>` block.

        The stream is otherwise untouched: with no allowed set (a client pinned
        a model) the only edit is the top-level `model`, which names the public
        id instead of the internal tier llama-swap ran. When a repair is armed,
        `choices[].delta.content` is also rewritten while the first chars are
        still undecided (see TextCallSniffer).
        """
        sniffer = TextCallSniffer(allowed) if allowed else None
        # Diagnostics only — the stream itself is never altered for native calls.
        # The arguments of a streamed call arrive as deltas and are already out
        # when the finish arrives, so they cannot be retracted here; accumulating
        # them is what lets the journal name a truncated call (the tell-tale of a
        # turn that hit max_tokens), which is otherwise invisible until the next
        # request 500s inside llama.cpp's template render.
        partial = {}
        finish = None
        while True:
            line = resp.readline()
            if not line:
                break
            stripped = line.strip()
            if not stripped.startswith(b"data:"):
                self.wfile.write(line)
                self.wfile.flush()
                continue
            payload = stripped[5:].strip()
            if payload == b"[DONE]":
                if sniffer is not None:
                    calls, tail = sniffer.take(), sniffer.pending()
                    if calls or tail:
                        self.wfile.write(
                            self._sse_chunk({"content": tail} if tail else {}, calls))
                self.wfile.write(line)
                self.wfile.flush()
                continue
            try:
                event = json.loads(payload)
            except Exception:
                self.wfile.write(line)
                self.wfile.flush()
                continue
            touched = False
            if isinstance(event, dict) and "model" in event:
                event["model"] = public
                touched = True
            if isinstance(event, dict):
                touched = self._clean_deltas(event) or touched
            if sniffer is not None:
                finish = self._track_calls(event, partial) or finish
                touched = self._rewrite_event(event, sniffer) or touched
            if touched:
                line = b"data: " + json.dumps(event, ensure_ascii=False).encode() + b"\n"
            self.wfile.write(line)
            self.wfile.flush()
        for slot in partial.values():
            if slot["arguments"] and not arguments_ok(slot["arguments"]):
                log("truncated tool call from upstream: %s finish=%s, %d chars ended "
                    "mid-JSON (args ...%s) — the next turn's history sanitizer closes it"
                    % (slot["name"] or "?", finish or "-", len(slot["arguments"]),
                       slot["arguments"][-40:]))

    @staticmethod
    def _track_calls(event: dict, partial: dict) -> str | None:
        """Accumulate streamed tool-call arguments; returns a finish_reason if seen."""
        finish = None
        for choice in event.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            if choice.get("finish_reason"):
                finish = str(choice["finish_reason"])
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                continue
            for call in delta.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                slot = partial.setdefault(call.get("index", 0), {"name": "", "arguments": ""})
                fn = call.get("function") or {}
                if fn.get("name"):
                    slot["name"] = fn["name"]
                if isinstance(fn.get("arguments"), str):
                    slot["arguments"] += fn["arguments"]
        return finish

    @staticmethod
    def _sse_chunk(delta: dict, calls=None) -> bytes:
        body = dict(delta)
        if calls:
            body["tool_calls"] = calls
        event = {"choices": [{"index": 0, "delta": body,
                              "finish_reason": "tool_calls" if calls else None}]}
        return b"data: " + json.dumps(event, ensure_ascii=False).encode() + b"\n"

    def _clean_deltas(self, event: dict) -> bool:
        """Strip control tokens from one event's deltas; True if it changed.

        A control token is one token in the vocabulary, so it arrives whole in
        one delta and a per-delta strip is enough; the buffered path does the
        same thing on the finished message (see `_strip_answer_ids`).
        """
        touched = False
        for choice in event.get("choices") or []:
            delta = choice.get("delta") if isinstance(choice, dict) else None
            if not isinstance(delta, dict):
                continue
            for key in ("content", "reasoning_content"):
                value = delta.get(key)
                if not isinstance(value, str):
                    continue
                clean = strip_template_tokens(value)
                if clean != value:
                    delta[key] = clean
                    touched = True
        return touched

    def _rewrite_event(self, event: dict, sniffer: TextCallSniffer) -> bool:
        """Patch one SSE event in place; True when it must be re-serialised."""
        touched = False
        for choice in event.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                keep = sniffer.feed(delta["content"])
                if keep != delta["content"]:
                    touched = True
                    if keep:
                        delta["content"] = keep
                    else:
                        delta.pop("content", None)
            finishing = bool(choice.get("finish_reason"))
            calls = sniffer.take() if finishing else None
            tail = sniffer.pending() if finishing else ""
            if calls or tail:
                body = dict(choice.get("delta") or {})
                if tail:
                    body["content"] = (body.get("content") or "") + tail
                if calls:
                    body["tool_calls"] = calls
                    choice["finish_reason"] = "tool_calls"
                    log("repaired a text tool call into tool_calls (%s)"
                        % (calls[0]["function"]["name"]))
                else:
                    body["content"] = tail
                choice["delta"] = body
                touched = True
        return touched

    def _model_retrieve(self, model_id: str):
        """GET /v1/models/{id}: the same object the list carries, or a clean 404.

        Only `auto` and `embedding-model` are public. A tier id (`chat`, `rag`,
        `vision`, ...) is an ops id even though it can be pinned on the wire, so
        retrieving it must not confirm it exists; an unknown id gets the router's
        own `model_not_found`, never llama-swap's body.
        """
        wanted = bare_model(model_id)
        try:
            conn = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=60)
            conn.request("GET", "/v1/models")
            resp = conn.getresponse()
            data = json.loads(resp.read().decode() or "{}")
            conn.close()
        except Exception as exc:
            return self._json(502, {"error": {"message": "llama-swap unreachable: %s" % exc,
                                              "type": "upstream_error"}})
        for model in public_catalogue(data).get("data") or []:
            if isinstance(model, dict) and model.get("id") == wanted:
                return self._json(200, model)
        return self._json(404, {"error": {
            "message": "The model `%s` does not exist. This endpoint serves `auto` "
                       "and `embedding-model`." % (" ".join(str(model_id).split())[:64]),
            "type": "invalid_request_error", "param": "model",
            "code": "model_not_found"}})

    def _models(self):
        """Advertise the two public ids: `auto` and `embedding-model`.

        Clients pick from this list, and `auto` must be in it or every request
        would bypass routing. The tiers llama-swap runs (`chat`, `tool`, `rag`,
        `deep`, `extract`, `vision`) are ops ids: a client that saw them could
        pin one and skip every decision this router makes, and the product's
        surface is exactly `auto` plus `embedding-model`. A tier id is still
        honoured when a client sends it explicitly — that is how an operator
        debugs one tier — it is simply not advertised.
        """
        try:
            conn = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=60)
            conn.request("GET", "/v1/models")
            resp = conn.getresponse()
            data = json.loads(resp.read().decode() or "{}")
            conn.close()
        except Exception as exc:
            return self._json(502, {"error": {"message": "llama-swap unreachable: %s" % exc,
                                              "type": "upstream_error"}})
        body = json.dumps(public_catalogue(data)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _passthrough(self, method: str, path: str):
        try:
            conn = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=60)
            conn.request(method, path)
            resp = conn.getresponse()
            data = resp.read()
            conn.close()
        except Exception as exc:
            return self._json(502, {"error": {"message": str(exc), "type": "upstream_error"}})
        self.send_response(resp.status)
        self.send_header("Content-Type", resp.getheader("Content-Type", "application/json"))
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64


def main() -> None:
    log("listening on %s:%d -> llama-swap %s:%d" % (LISTEN_HOST, LISTEN_PORT, UPSTREAM_HOST, UPSTREAM_PORT))
    if WARM_ENABLED:
        threading.Thread(target=warm_loop, name="warm", daemon=True).start()
    threading.Thread(target=PROTO.build, name="proto-build", daemon=True).start()
    Server((LISTEN_HOST, LISTEN_PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
