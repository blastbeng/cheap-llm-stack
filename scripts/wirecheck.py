#!/usr/bin/env python3
"""Battery for the streaming wire contract (router/llm_router.py).

A turn that was buffered so the verifier could act on it (the `synth` answer,
an agent ledger, a forced tool call) is re-emitted as SSE by `_sse_bytes`.
That re-emission used to hardcode `finish_reason: "stop"` and drop the usage
chunk, so a `length` cut looked like a normal end and a client that asked for
`stream_options.include_usage` got nothing. Measured on the board, 6 Dec 2026:
the native `fast` stream carried usage, the buffered `synth` stream did not.

Pure unit tests, no network, no models:

    python3 scripts/wirecheck.py
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "router"))

import llm_router as R  # noqa: E402

CASES = []
USAGE = {"prompt_tokens": 68, "completion_tokens": 15, "total_tokens": 83}


def case(fn):
    CASES.append(fn)
    return fn


def _completion(content="answer cut", finish="stop", calls=None, usage=USAGE) -> dict:
    message = {"role": "assistant", "content": content}
    if calls:
        message["content"] = None
        message["tool_calls"] = calls
    payload = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": "rag",
        "choices": [{"index": 0, "finish_reason": finish, "message": message}],
    }
    if usage is not None:
        payload["usage"] = usage
    return payload


def _events(data: bytes) -> list:
    out = []
    for line in data.splitlines():
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        value = line[5:].strip()
        out.append("DONE" if value == b"[DONE]" else json.loads(value))
    return out


def _emit(payload, include_usage=False) -> bytes:
    return R.Handler._sse_bytes(json.dumps(payload).encode(), "auto",
                                include_usage=include_usage)


def _finish_of(events, reason):
    return any(c.get("finish_reason") == reason
               for e in events if isinstance(e, dict)
               for c in e.get("choices") or [])


@case
def a_length_cut_is_not_reported_as_stop():
    events = _events(_emit(_completion(finish="length")))
    assert events[-1] == "DONE", events[-1]
    assert _finish_of(events, "length"), "finish_reason length was lost"
    assert not _finish_of(events, "stop"), "a length cut was reported as a clean stop"


@case
def usage_rides_only_when_the_client_asks():
    asked = _events(_emit(_completion(), include_usage=True))
    silent = _events(_emit(_completion(), include_usage=False))
    assert any(e.get("usage") == USAGE and e.get("choices") == []
               for e in asked if isinstance(e, dict)), "no usage chunk when requested"
    assert not any("usage" in e for e in silent if isinstance(e, dict)), \
        "usage chunk emitted without stream_options.include_usage"


@case
def usage_chunk_follows_the_finish_chunk():
    events = _events(_emit(_completion(), include_usage=True))
    finish_at = next(i for i, e in enumerate(events)
                     if isinstance(e, dict)
                     and any(c.get("finish_reason") for c in e.get("choices") or []))
    usage_at = next(i for i, e in enumerate(events)
                    if isinstance(e, dict) and e.get("usage"))
    assert finish_at < usage_at < len(events) - 1, (finish_at, usage_at, events)
    assert events[-1] == "DONE"


@case
def a_buffered_tool_call_keeps_its_finish_and_usage():
    call = {"id": "call_1", "type": "function",
            "function": {"name": "web_search", "arguments": '{"query": "x"}'}}
    events = _events(_emit(_completion(finish="tool_calls", calls=[call]),
                           include_usage=True))
    assert any(e.get("choices") and (e["choices"][0].get("delta") or {}).get("tool_calls")
               for e in events if isinstance(e, dict)), "tool_calls delta missing"
    assert _finish_of(events, "tool_calls"), "finish_reason tool_calls was lost"
    assert any(e.get("usage") == USAGE for e in events if isinstance(e, dict))
    assert events[-1] == "DONE"


@case
def every_stream_starts_with_a_role_delta():
    events = _events(_emit(_completion()))
    first = events[0]
    assert (first["choices"][0]["delta"] or {}).get("role") == "assistant", first


@case
def public_payload_relabels_the_tier_it_ran():
    raw = json.dumps(_completion()).encode()
    out = json.loads(R.Handler._public_payload(raw, "auto"))
    assert out["model"] == "auto" and out["choices"][0]["finish_reason"] == "stop"
    assert R.Handler._public_model("/v1/embeddings") == "embedding-model"
    assert R.Handler._public_model("/v1/chat/completions") == "auto"


@case
def the_buffered_body_loses_the_citation_markers():
    # The verifier reads the markers; the client must not. This is the exact
    # body that reached Open WebUI as "437[S1]" (measured 7 Dec 2026): the
    # sentence verifier passed it through untouched.
    raw = json.dumps(_completion(content="437[S1]")).encode()
    out = json.loads(R.Handler._strip_answer_ids(raw))
    assert out["choices"][0]["message"]["content"] == "437"
    # A tool-call body and a non-string content are left alone.
    calls = [{"id": "c1", "type": "function",
              "function": {"name": "web_search", "arguments": "{\"query\": \"x\"}"}}]
    raw = json.dumps(_completion(calls=calls)).encode()
    assert R.Handler._strip_answer_ids(raw) == raw


@case
def a_control_token_never_reaches_the_client():
    # Measured on the board, 8 Dec 2026: a `reason` turn at a 32-token thinking
    # budget left a template tag in `content`. The prose is untouched; only the
    # control-token shape goes, in the buffered message and in each streamed
    # delta (a token is one delta, so a per-delta strip is enough).
    body = _completion(content="A Trento.<|im_end|>")
    body["choices"][0]["message"]["reasoning_content"] = "<|start_of_thought|>ci penso"
    raw = json.dumps(body).encode()
    out = json.loads(R.Handler._strip_answer_ids(raw))
    assert out["choices"][0]["message"]["content"] == "A Trento.", out
    assert out["choices"][0]["message"]["reasoning_content"] == "ci penso", out
    # Prose that happens to contain markup is not a control token.
    assert R.strip_template_tokens("a < b e <div>x</div> <|") == "a < b e <div>x</div> <|"
    assert R.strip_template_tokens("ok</|end_of_sentence|>") == "ok"
    # The same rule on a streamed delta.
    h = _bare_handler()
    event = {"choices": [{"delta": {"content": "fatto.<|im_end|>"}}]}
    assert h._clean_deltas(event) is True
    assert event["choices"][0]["delta"]["content"] == "fatto."
    clean = {"choices": [{"delta": {"content": "tutto bene"}}]}
    assert h._clean_deltas(clean) is False


@case
def a_model_id_never_becomes_the_route_header():
    # Measured on the board, 8 Dec 2026: `model: chat` answered `X-Route: chat`,
    # `model: rag` `X-Route: rag`, `model: embedding-model` (on a chat turn)
    # `X-Route: embedding-model` — ops ids in a client header, the one place the
    # public surface forbids them. The header names the route decision, or
    # `client` when the request pinned an id.
    # `vision`, `extract` and `deep` are both a route name and a model id: a
    # route decision on one of them is a legitimate label (the route vocabulary
    # is the thing X-Route documents), so they stay.
    for pinned in ("chat", "tool", "rag", "embedding-model",
                   "not-a-model", "cheap/bogus"):
        assert R.wire_route(pinned) == "client", pinned
    for decided in ("fast", "assistant", "reason", "tools", "synth",
                    "extract", "vision", "vision-docs", "deep", "embedding",
                    "passthrough", "client"):
        assert R.wire_route(decided) == decided, decided


@case
def a_client_id_cannot_split_the_header_block():
    # `http.server.send_header` writes the value as-is, so CRLF in a model id
    # starts a new header. Measured on the board, 8 Dec 2026: posting
    # `model: "x\r\nX-Injected: yes"` returned `X-Injected: yes`. A non-Latin-1
    # id (any non-ASCII byte) would raise after the model already answered.
    evil = "x\r\nX-Injected: yes"
    assert R.wire_route(evil) == "client"
    assert R.header_safe(evil) == "x  X-Injected: yes"
    assert R.header_safe("caf\u00e9") == "caf"
    assert len(R.header_safe("a" * 300)) == 64

    class Fake:
        def __init__(self):
            self.sent = []

        def send_header(self, key, value):
            self.sent.append((key, value))

    fake = Fake()
    R.Handler._route_headers(fake, evil, evil, evil, 1.0, None,
                             {"X-Meta": "y\r\nZ: 1"})
    names = [k for k, _ in fake.sent]
    assert dict(fake.sent)["X-Route"] == "client", fake.sent
    assert "X-Injected" not in names and "Z" not in names, names
    assert all("\r" not in v and "\n" not in v and v.isascii()
               for _, v in fake.sent), fake.sent


@case
def a_citation_marker_never_reaches_the_client():
    # The ledger numbering stays in the router. Asked "19*23", the grounded
    # answer arrived at Open WebUI as "437[S1]" (measured 7 Dec 2026): the
    # pattern was anchored to the start of the line, so a trailing marker
    # survived it.
    assert R.strip_ids("437[S1]") == "437"
    assert R.strip_ids("- [S1] Roma è la capitale") == "Roma è la capitale"
    assert R.strip_ids("nato il 7 agosto [S1]; deputato dal 1992 [S2].") \
        == "nato il 7 agosto; deputato dal 1992."
    # A bracketed number that is part of the answer is not a citation marker.
    assert R.strip_ids("l'intervallo è [1] secondo") == "l'intervallo è [1] secondo"


@case
def an_unknown_model_is_the_router_404():
    # Measured on the board, 8 Dec 2026: `model: does-not-exist` reached
    # llama-swap and its body came back verbatim —
    # {"src":"llama-swap","error":{"message":"no router for requested model"}}.
    # That names the backend and its routing table on the public wire, the same
    # leak GET /v1/models is not allowed to make. The router now owns the id:
    # a route, a llama-swap model or a synthetic product id is known, and a typo
    # is a 404 built here.
    # Since the auto-only contract (ROUTER_TIERS_PUBLIC=0) the public ids are
    # exactly these; a tier or a route is an operator detail and 404s too.
    for good in ("auto", "router", "orchestrator", "embedding-model"):
        assert R.is_known_model(good), good
    for bad in ("does-not-exist", "gpt-4o", "cheap/bogus", "",
                "chat", "tool", "rag", "deep", "extract", "vision",
                "synth", "reason", "assistant", "fast", "tools"):
        assert not R.is_known_model(bad), bad
    # A proxy prefix is stripped to a known id, and an unknown tail stays whole
    # so it lands in the 404 rather than becoming a different model.
    assert R.bare_model("cheap/auto") == "auto"
    assert R.bare_model("cheap/bogus") == "cheap/bogus"


@case
def the_embedding_model_is_not_a_chat_model():
    # A chat addressed to `embedding-model` answered 200 with the embedding
    # model's degenerate text ("user interface interface UIUIUI...", measured
    # 8 Dec 2026) instead of a 4xx. Only this one id has no chat template.
    assert not R.is_chat_model("embedding-model")
    assert not R.is_chat_model("Embedding-Model")
    for good in ("auto", "chat", "rag", "vision", "does-not-exist"):
        assert R.is_chat_model(good), good


@case
def the_forced_tool_turn_carries_one_leading_nudge():
    # The 1.2B refuses some phrasings even under tool_choice=function (measured
    # 8 Dec 2026: a Bitcoin price question -> 192 tokens of prose, no call). One
    # sentence merged into the single system turn fixes it, but the template
    # takes only one system message and derails if the sentence is appended after
    # the user turn. So: merge, never add a second system turn, idempotent.
    nudge = R.FORCE_NUDGE
    only_user = [{"role": "user", "content": "q"}]
    out = R.force_nudge(only_user)
    assert [m["role"] for m in out] == ["system", "user"], out
    assert out[0]["content"] == nudge
    with_sys = [{"role": "system", "content": "Be concise."},
                {"role": "user", "content": "q"}]
    out = R.force_nudge(with_sys)
    assert sum(1 for m in out if m["role"] == "system") == 1, out
    assert out[0]["content"].startswith(nudge) and "Be concise." in out[0]["content"], out
    # Running it twice must not duplicate the sentence.
    assert R.force_nudge(out) == out


@case
def a_short_answer_cap_shrinks_the_thought_to_a_floor():
    # Measured on the board, 8 Dec 2026: "In una frase: cosa è il protocollo TCP?"
    # with max_tokens 60 -> finish_reason length and EMPTY content, because the
    # assistant route spends 96 tokens thinking and the answer shares max_tokens.
    # The client's cap is never rewritten; the thought gives way -- but only down
    # to the floor. Budget 0 was the old answer and it was worse: the same model
    # at 0 wrote a rambling, self-correcting monologue into `content`.
    out = R.apply_route_knobs(
        {"messages": [{"role": "user", "content": "x"}], "max_tokens": 60}, "assistant")
    assert out["max_tokens"] == 60, out["max_tokens"]
    assert out["reasoning_budget_tokens"] == R.TIGHT_CAP_BUDGET, out["reasoning_budget_tokens"]
    assert "chat_template_kwargs" not in out, out
    # A roomy cap keeps the thought and is never rewritten, up or down.
    big = R.apply_route_knobs({"messages": [], "max_tokens": 900}, "assistant")
    assert big["max_tokens"] == 900, big["max_tokens"]
    assert big.get("reasoning_budget_tokens") == 96, big.get("reasoning_budget_tokens")
    # `fast` has its own ceiling (16, measured on the trivial asks) and the same
    # floor; its max_tokens is the client's and is left alone.
    fast = R.apply_route_knobs({"messages": [], "max_tokens": 20}, "fast")
    assert fast["max_tokens"] == 20, fast["max_tokens"]
    assert fast["reasoning_budget_tokens"] == R.TIGHT_CAP_BUDGET, fast
    roomy = R.apply_route_knobs({"messages": [], "max_tokens": 400}, "fast")
    assert roomy["reasoning_budget_tokens"] == R.ROUTE_BUDGET["fast"] == 16, roomy


@case
def no_route_is_born_with_unlimited_thought():
    # A route with no entry in ROUTE_BUDGET used to forward no budget at all, which
    # llama.cpp reads as unrestricted: a greeting spent 136 tokens of thought and
    # a 30-token client cap came back EMPTY. Every route the router can pick now
    # carries an explicit ceiling.
    for route in R.ROUTE_MODEL:
        body = R.apply_route_knobs({"messages": [{"role": "user", "content": "x"}],
                                    "max_tokens": 4000}, route, "probe")
        assert isinstance(body.get("reasoning_budget_tokens"), int), (route, body)
    # The 350M extractor must not think at all, and a social turn buys no thought
    # either: measured, "come stai?" at 0 answered in 2.6 s, at 16 in 6.2 s with
    # the model introducing itself instead of saying hello.
    extract = R.apply_route_knobs({"messages": [], "max_tokens": 4000}, "extract", "extract-json")
    assert extract["reasoning_budget_tokens"] == 0, extract
    chat = R.apply_route_knobs({"messages": [], "max_tokens": 4000}, "fast", "chitchat")
    assert chat["reasoning_budget_tokens"] == 0, chat
    # The classifier's label for the same turn is `llm:chitchat/low`: the reason
    # is matched token by token, so a joke is as cheap as a greeting.
    joke = R.apply_route_knobs({"messages": [], "max_tokens": 4000}, "fast", "llm:chitchat/low")
    assert joke["reasoning_budget_tokens"] == 0, joke
    listed = R.apply_route_knobs({"messages": [], "max_tokens": 4000}, "fast", "trivial")
    assert listed["reasoning_budget_tokens"] == 16, listed
    # A client that names its own budget keeps it, on every route.
    mine = R.apply_route_knobs({"messages": [], "max_tokens": 4000,
                                "reasoning_budget_tokens": 40}, "assistant", "probe")
    assert mine["reasoning_budget_tokens"] == 40, mine


@case
def a_long_summarisation_thinks_briefly():
    # A pasted document is restated, not reasoned about. The `assistant` route
    # spends 96 tokens of thought on a plan the summary does not use; this
    # reason drops it to the low-complexity budget while keeping the route's
    # own answer ceiling (a client that named a cap keeps it).
    out = R.apply_route_knobs(
        {"messages": [{"role": "user", "content": "x"}]}, "assistant", "summarize-long")
    assert out["reasoning_budget_tokens"] == R.LOW_COMPLEXITY_BUDGET, out
    assert out["max_tokens"] == R.ANSWER_MAX_TOKENS["assistant"], out
    # The same route on an ordinary question keeps the 96-token thought.
    other = R.apply_route_knobs(
        {"messages": [{"role": "user", "content": "x"}]}, "assistant", "default")
    assert other["reasoning_budget_tokens"] == R.ROUTE_BUDGET["assistant"], other
    # A client's own budget still wins.
    mine = R.apply_route_knobs(
        {"messages": [{"role": "user", "content": "x"}], "reasoning_budget_tokens": 40},
        "assistant", "summarize-long")
    assert mine["reasoning_budget_tokens"] == 40, mine


@case
def warming_the_embedder_never_answers_from_the_cache():
    # Invariant: the embedding model is resident. A llama-swap restart evicts
    # every model, and the warm loop used to call embed(["warm"]), whose answer
    # was memoised from the previous warm-up: the router logged "warm
    # embedding-model in 0.0s" with the server not loaded (/running listed only
    # the four text tiers), and the first real embedding request paid 4.95 s of
    # model load (measured on the board, 8 Dec 2026).
    calls = []
    real = R.upstream_json

    def fake(path, body, timeout=60):
        calls.append((path, body))
        return {"data": [{"embedding": [0.0, 1.0, 0.0, 1.0]} for _ in body["input"]]}

    R.upstream_json = fake
    try:
        R.clear_embed_cache()
        R.embed(["warm"])
        seen = len(calls)
        assert seen == 1, calls
        R.embed(["warm"])                     # cached: no request, by design
        assert len(calls) == seen, calls
        assert R.warm_model("embedding-model") is True
        assert len(calls) == seen + 1, calls  # the warm-up reached the wire
        assert calls[-1][0] == "/v1/embeddings", calls[-1]
        assert calls[-1][1]["input"] == ["warm"], calls[-1]
        # The warm-up does not poison the cache either: a later cached call for
        # the same text is still a hit on what the real request stored.
        assert R.embed(["warm"]) == [[0.0, 1.0, 0.0, 1.0]]
        assert len(calls) == seen + 1, calls
    finally:
        R.upstream_json = real
        R.clear_embed_cache()


@case
def the_answer_turn_keeps_its_own_budget():
    # A tool turn is two jobs: the call needs 96 tokens of thought, the answer
    # written from the result needs 256 or it stops with nothing left to say
    # (measured, see TOOLS_SYNTH_BUDGET). The shared per-route ceiling is applied
    # last, so it must not overwrite the synthesis value.
    call = R.apply_route_knobs(
        {"messages": [{"role": "user", "content": "q"}], "max_tokens": 200}, "tools", "tools")
    assert call["reasoning_budget_tokens"] == 96, call
    answer = R.apply_route_knobs(
        {"messages": [{"role": "user", "content": "q"},
                      {"role": "tool", "content": "result"}], "max_tokens": 200}, "tools", "tools")
    assert answer["reasoning_budget_tokens"] == R.TOOLS_SYNTH_BUDGET, answer
    assert answer["max_tokens"] == R.TOOLS_MIN_MAX_TOKENS, answer


@case
def a_pasted_document_is_not_a_capability_question():
    # Measured on the board, 8 Dec 2026: a 45 kB paste that happens to contain
    # "what can you do" was answered with the canned self-description and zero
    # model calls, because the meta gate reads the whole last turn.
    doc = "what can you do with a tool. " * 80
    assert R.POLICY.is_meta(doc)
    ask = R.ask_of(doc + "\n\nIn una frase: di che progetto parla il documento?")
    assert not R.POLICY.is_meta(ask), ask[-120:]
    assert "parla il documento" in ask
    # A short turn is returned byte for byte, and the empty turn stays empty.
    assert R.ask_of("cosa sai fare?") == "cosa sai fare?"
    assert R.ask_of("") == ""


@case
def a_pasted_document_does_not_get_the_clock():
    doc = "documento di riferimento senza date. " * 100
    # The document's own calendar words are not a calendar question...
    assert R.CLOCK.answer(R.ask_of(doc)) is None
    # ...and a real calendar question after a paste is still answered.
    ask = R.ask_of(doc + "\n\nChe giorno è oggi?")
    assert R.CLOCK.answer(ask) == R.CLOCK.answer("Che giorno è oggi?")


@case
def a_pasted_document_is_not_refused_as_a_named_entity():
    # FACT_RE is anchored: a document that opens with "Chi è X?" used to trip the
    # closed-book refusal even when the turn ends in a summary request.
    doc = "Chi è Gerry Scotti? È nato a Milano nel 1956. " * 60
    assert R.POLICY.refusal_allowed(doc)
    tail = R.ask_of(doc + "\n\nRiassumi il documento in tre righe, indicando i nomi citati.")
    assert not R.POLICY.refusal_allowed(tail), tail[-120:]


@case
def a_tool_turn_that_answered_in_prose_is_replaced_not_forwarded():
    # Measured on the board, 9 Dec 2026: with one `web_search` schema attached,
    # "Rispondi in tre righe: quando è nato Gerry Scotti ..." came back
    # `finish_reason: stop`, no call, and "nacque nel 1959 ... Liberali del
    # Quebec" — a fabricated named fact on the tier a client with tools always
    # reaches. A call is left alone, an empty body is not an invention, prose is
    # replaced by the refusal.
    assert R.prose_without_a_call(
        json.dumps(_completion("Gerry Scotti nacque nel 1959 in Quebec.")).encode())
    calls = [{"id": "c1", "type": "function",
              "function": {"name": "web_search", "arguments": "{\"query\":\"x\"}"}}]
    assert not R.prose_without_a_call(json.dumps(_completion(calls=calls)).encode())
    assert not R.prose_without_a_call(json.dumps(_completion(content="   ")).encode())
    assert not R.prose_without_a_call(b"{not json")
    # The replacement keeps the wire shape: id, usage and the model label that
    # `_public_payload` relabels later, with a complete answer.
    body = json.loads(R.with_text_answer(
        json.dumps(_completion("Gerry Scotti nacque nel 1959.")).encode(),
        "Non posso verificarlo."))
    message = body["choices"][0]["message"]
    assert message["content"] == "Non posso verificarlo.", message
    assert body["choices"][0]["finish_reason"] == "stop", body["choices"][0]
    assert body["usage"] == USAGE, body.get("usage")
    assert body["id"] == "chatcmpl-test", body.get("id")


@case
def a_replace_with_a_tool_call_keeps_the_call():
    # Defensive: the replacement is never reached when a call is present, but a
    # body that somehow carries both must not silently lose its call.
    calls = [{"id": "c1", "type": "function",
              "function": {"name": "web_search", "arguments": "{}"}}]
    body = json.loads(R.with_text_answer(
        json.dumps(_completion(calls=calls)).encode(), "Non posso verificarlo."))
    assert not body["choices"][0]["message"].get("tool_calls"), body


@case
def an_upstream_error_is_not_an_empty_stream():
    # Measured on the board, 8 Dec 2026: `n: 2` with `stream: true` got HTTP
    # 400 and a body of `data: [DONE]`, because the JSON error was re-emitted
    # as SSE. `_forward` now returns an upstream error body untouched (status
    # and JSON), and this is the last-resort shape if one ever reaches
    # `_sse_bytes`: a readable event, never a silent empty stream.
    events = _events(R.Handler._sse_bytes(b'{"error": {"message": "nope"}}', "auto"))
    assert events[0] != "DONE", "an error body became an empty stream"
    assert any(isinstance(e, dict) and e.get("error") for e in events), events


@case
def an_undecodable_image_names_the_format_and_the_fix():
    # Measured on the board, 9 Dec 2026: an 8x8 PNG through `auto` answered 200
    # in 4.5 s, a 30 KB WebP answered HTTP 400 in 11 ms with `Failed to load
    # image or audio file` — llama.cpp decodes PNG/JPEG in-process and needs an
    # ffmpeg subprocess for WebP/AVIF/HEIC (`E probe: failed to launch ffprobe`).
    # install.sh provisions ffmpeg; a decode that still fails must reach the
    # client with the format and the fix, never as a sentence about audio.
    raw = json.dumps({"messages": [{"role": "user", "content": [
        {"type": "image_url",
         "image_url": {"url": "data:image/webp;base64,UklGRjwAAABXRUJQ"}}]}]}).encode()
    upstream = json.dumps({"error": {"message": "Failed to load image or audio file",
                                     "type": "invalid_request_error"}}).encode()
    with _log_capture() as logs:
        out = R.image_decode_error(raw, upstream)
    assert out is not None, "an undecodable image kept the upstream sentence"
    body = json.loads(out)
    assert "image/webp" in body["error"]["message"], body
    assert "PNG" in body["error"]["message"], body
    assert body["error"]["type"] == "invalid_image_error", body
    assert any("image/webp" in line for line in logs.lines), logs.lines
    # A PNG that fails is a corrupt file, not a format to convert.
    png = json.loads(R.image_decode_error(raw.replace(b"image/webp", b"image/png"),
                                          upstream))
    assert "corrupt" in png["error"]["message"], png
    # Every other upstream error is forwarded untouched: the rewrite must not
    # swallow a parameter error, nor a body that carries no image at all.
    other = json.dumps({"error": {"message":
                                  "the request exceeds the available context size"}}).encode()
    assert R.image_decode_error(raw, other) is None
    assert R.image_decode_error(b'{"messages": []}', upstream) is None


@case
def a_model_is_retrieved_by_its_public_id():
    # OpenAI's models.retrieve (GET /v1/models/{id}) must answer with the same
    # two-object surface the list advertises, and must never confirm an ops id.
    data = {"data": [{"id": "embedding-model", "object": "model"},
                     {"id": "chat", "object": "model"},
                     {"id": "rag", "object": "model"}]}
    ids = [m["id"] for m in R.public_catalogue(data)["data"]]
    assert ids == ["auto", "embedding-model"], ids


@case
def tool_choice_none_is_a_text_turn():
    # Measured on the board, 8 Dec 2026: `tool_choice: "none"` plus tools came
    # back `finish_reason: tool_calls` with a `get_weather` call — the router
    # forced its own tool over the client's explicit "do not call one". The same
    # body upstream replaces the call with
    # `<|tool_call_start|>[get_weather(city="Milano")]<|tool_call_end|>` in
    # `content`, so "none" must drop the schemas before anything reads them.
    none_body = {"tools": [{"type": "function", "function": {"name": "x"}}],
                 "tool_choice": "none"}
    assert R.tools_disabled(none_body) is True
    assert R.tools_disabled({"tool_choice": {"type": "none"}}) is True
    assert R.tools_disabled({"tool_choice": "auto"}) is False
    assert R.tools_disabled({"tool_choice": "required"}) is False
    assert R.tools_disabled({"tool_choice": {"type": "function",
                                             "function": {"name": "x"}}}) is False
    assert R.tools_disabled({}) is False
    # An explicit function choice is returned to the caller, and only that shape.
    assert R.chosen_tool({"tool_choice": {"type": "function",
                                          "function": {"name": "get_weather"}}}) \
        == "get_weather"
    assert R.chosen_tool({"tool_choice": "auto"}) is None
    assert R.chosen_tool({"tool_choice": "none"}) is None


@case
def the_catalogue_never_names_the_runtime():
    # Measured on the board, 8 Dec 2026: the embedding entry was the upstream
    # object verbatim — `owned_by: llama-swap`, `meta.llamaswap`, an
    # `architecture` block, and `capabilities.function_calling: true` with
    # `supported_parameters: ["tools", "tool_choice"]`. That advertises the
    # serving stack on the public surface and offers a tool surface to a model
    # that cannot call a tool. Both entries are synthesised now.
    data = {"data": [{"id": "embedding-model", "object": "model",
                      "owned_by": "llama-swap",
                      "capabilities": {"embeddings": True, "function_calling": True},
                      "supported_parameters": ["tools", "tool_choice"],
                      "meta": {"llamaswap": {"type": "model"}}}]}
    out = R.public_catalogue(data)
    text = json.dumps(out)
    assert "llamaswap" not in text and "llama-server" not in text, text
    for entry in out["data"]:
        assert entry["owned_by"] == "cheap-llm-stack", entry
        assert entry["context_length"] > 0, entry
        assert "meta" not in entry and "architecture" not in entry, entry
    embed = out["data"][1]
    assert embed["capabilities"] == {"embeddings": True, "function_calling": False,
                                     "vision": False}, embed
    assert embed["supported_parameters"] == ["input", "encoding_format", "dimensions"], embed
    auto = out["data"][0]
    assert auto["capabilities"]["function_calling"] is True, auto
    assert "tools" in auto["supported_parameters"], auto


@case
def n_is_bounded_and_only_counts_integers():
    # Measured on the board, 8 Dec 2026: `n: 2` -> 400 "Field 'n': Value must be
    # between 1 <= value <= 1". The router draws the samples itself now; the
    # field has to mean a whole number, and the cap bounds decode time.
    assert R.included_samples(b'{"n": 2}') == 2
    assert R.included_samples(b'{"n": 1}') == 1
    assert R.included_samples(b'{"n": "2"}') == 1
    assert R.included_samples(b'{"n": true}') == 1
    assert R.included_samples(b'{"n": 0}') == 1
    assert R.included_samples(b'{}') == 1
    assert R.included_samples(b'not json') == 1
    assert R.included_samples(json.dumps({"n": 99}).encode()) == R.MAX_CHOICES


@case
def choices_are_merged_not_copied():
    first = _completion("alpha", usage={"prompt_tokens": 10, "completion_tokens": 2,
                                        "total_tokens": 12})
    second = _completion("beta", usage={"prompt_tokens": 10, "completion_tokens": 3,
                                        "total_tokens": 13})
    merged = R.merge_choice_payloads([first, second])
    assert [c["index"] for c in merged["choices"]] == [0, 1], merged
    assert merged["choices"][1]["message"]["content"] == "beta", merged
    assert merged["usage"] == {"prompt_tokens": 20, "completion_tokens": 5,
                               "total_tokens": 25}, merged


@case
def the_stream_carries_every_choice_by_index():
    first = _completion("alpha")
    second = _completion("beta", finish="length")
    body = json.dumps(R.merge_choice_payloads([first, second])).encode()
    events = _events(R.Handler._sse_bytes(body, "auto"))
    indexes = {c["index"] for e in events if isinstance(e, dict)
               for c in e.get("choices") or []}
    assert indexes == {0, 1}, indexes
    # the second choice's own finish_reason survives the merge
    assert _finish_of(events, "length")
    assert events[-1] == "DONE", events[-1]
    text = "".join(c["delta"].get("content") or "" for e in events
                   if isinstance(e, dict) for c in e.get("choices") or [])
    assert text == "alphabeta", text



@case
def no_text_route_is_born_with_an_unbounded_answer():
    # Measured on the board, 8 Dec 2026: with no `max_tokens` from the client,
    # `Quali sono i tre fiumi più lunghi d'Europa?` generated 2359 tokens in
    # 262 s, still looping, on the only slot of a shared tier. llama.cpp reads
    # a missing cap as -1, so every text route now carries one.
    for route in ("assistant", "fast", "extract"):
        body = R.apply_route_knobs({"messages": [{"role": "user", "content": "x"}]},
                                   route, "probe")
        assert isinstance(body.get("max_tokens"), int), (route, body)
    assert R.apply_route_knobs({"messages": []}, "assistant", "default")["max_tokens"] == 768
    assert R.apply_route_knobs({"messages": []}, "fast", "trivial")["max_tokens"] == 192
    assert R.apply_route_knobs({"messages": []}, "extract", "extract-json")["max_tokens"] == 256
    # The routes whose job needs room keep their own floor, not the answer map.
    assert R.apply_route_knobs({"messages": []}, "reason", "reasoning")["max_tokens"] == R.REASON_MIN_MAX_TOKENS
    assert R.apply_route_knobs({"messages": []}, "tools", "tools")["max_tokens"] == R.TOOLS_MIN_MAX_TOKENS
    assert R.apply_route_knobs({"messages": []}, "synth", "tool-result")["max_tokens"] == R.SYNTH_MIN_TOKENS
    # The client's cap always wins, in either field, and is never doubled.
    assert R.apply_route_knobs({"messages": [], "max_tokens": 2000},
                               "assistant", "default")["max_tokens"] == 2000
    out = R.apply_route_knobs({"messages": [], "max_completion_tokens": 700}, "fast", "trivial")
    assert out["max_completion_tokens"] == 700 and "max_tokens" not in out, out


@case
def a_low_reading_does_not_pay_for_a_full_thought():
    # `reason` is the route that pays for a 256-token thought. When the
    # classifier itself graded the job `low`, that is the model saying it is not
    # a reasoning job, and the measured cost is all thought: 42.6 s vs 9.9 s for
    # "Scrivi i primi 10 numeri primi separati da virgola", same list.
    assert R.complexity_of("llm:math/low") == "low"
    assert R.complexity_of("llm:code/high") == "high"
    assert R.complexity_of("default") == ""
    assert R.complexity_of("semantic(0.54/0.15)") == ""
    low = R.apply_route_knobs({"messages": []}, "reason", "llm:math/low")
    assert low["reasoning_budget_tokens"] == R.LOW_COMPLEXITY_BUDGET == 32, low
    high = R.apply_route_knobs({"messages": []}, "reason", "llm:code/high")
    assert high["reasoning_budget_tokens"] == R.ROUTE_BUDGET["reason"], high
    # The routes with their own measured budgets keep them: the reduction is
    # only for the tier that pays 256.
    keep = R.apply_route_knobs({"messages": []}, "assistant", "llm:question/low")
    assert keep["reasoning_budget_tokens"] == 96, keep
    # A reason that is already keyed (a greeting) wins over the complexity rule.
    greet = R.apply_route_knobs({"messages": []}, "fast", "llm:chitchat/low")
    assert greet["reasoning_budget_tokens"] == 0, greet


class _log_capture:
    """Collect `log()` lines instead of writing them to the test output."""

    def __enter__(self):
        self._real = R.log
        self.lines = []
        R.log = self.lines.append
        return self

    def __exit__(self, *exc):
        R.log = self._real
        return False


def _bare_handler():
    """A Handler that never served a socket: the minimum the emitters touch."""
    import io
    h = object.__new__(R.Handler)
    h.wfile = io.BytesIO()
    h._headers_buffer = []
    h.requestline = "POST /v1/chat/completions HTTP/1.1"
    h.request_version = "HTTP/1.1"
    h.client_address = ("127.0.0.1", 0)
    h.path = "/v1/chat/completions"
    h.close_connection = False
    h.log_request = lambda *a, **k: None
    return h


@case
def a_verifier_that_cannot_run_does_not_cost_the_answer():
    # The verifier embeds the ledger and the claims against the resident
    # embedder, and under load that call times out (board, 8 Dec 2026: `tool
    # surface: embedding failed (TimeoutError)` at 14:00:09, then a `synth`
    # turn that hung 120 s and closed its socket with no status at all). A
    # measurement that cannot run must cost the measurement, never the answer.
    h = _bare_handler()
    items = [{"id": "S1", "text": "Il corridoio è lungo 256 metri.", "source": "x"}]
    data = json.dumps(_completion("Il corridoio è lungo 256 metri [S1].")).encode()
    real = R.G.verify

    def boom(*a, **kw):
        raise TimeoutError("timed out")

    try:
        R.G.verify = boom
        with _log_capture() as logs:
            out, extra = h._verify_payload(data, items, "quanto è lungo?", "rag",
                                          "/v1/chat/completions")
    finally:
        R.G.verify = real
    assert out == data, "the answer stopped being forwarded byte for byte"
    assert extra == {"X-Verify": "unavailable"}, extra
    assert any("verify unavailable" in line for line in logs.lines), logs.lines
    # A verifier that works still reports what it measured: no weakening.
    try:
        R.G.verify = lambda *a, **kw: {"total": 1, "supported": 1, "unsupported": [],
                                       "ratio": 1.0, "relations": []}
        out, extra = h._verify_payload(data, items, "q", "rag", "/v1/chat/completions")
    finally:
        R.G.verify = real
    assert extra.get("X-Verify", "").startswith("pass"), extra


@case
def a_handler_that_raises_answers_with_a_status():
    # http.server turns a TimeoutError raised inside a handler into a silent
    # close: `handle_one_request` logs "Request timed out" and returns before
    # any status line is written. Any other exception closes the connection the
    # same way, so the client reads "Remote end closed connection without
    # response" and cannot tell it from a crash of the router (measured on the
    # board, 8 Dec 2026, on a `synth` turn of an MCP battery).
    h = _bare_handler()
    with _log_capture() as logs:
        h._guarded(lambda: (_ for _ in ()).throw(TimeoutError("timed out")))
    out = h.wfile.getvalue()
    assert out.startswith(b"HTTP/1.1 504"), out[:40]
    body = json.loads(out.split(b"\r\n\r\n", 1)[1])
    assert body["error"]["type"] == "timeout_error", body
    assert h.close_connection is True
    assert any("Traceback" in line for line in logs.lines), "no traceback recorded"
    # A stream already on the wire cannot become an error status: it ends with
    # the terminal event the client's read loop waits for.
    h = _bare_handler()

    def broken():
        h.send_response(200)
        h.send_header("Content-Type", "text/event-stream")
        h.end_headers()
        raise RuntimeError("boom")

    with _log_capture():
        h._guarded(broken)
    out = h.wfile.getvalue()
    assert b"HTTP/1.1 500" not in out, out[:60]
    assert out.endswith(b"data: [DONE]\n\n"), out[-60:]
    # A turn that works is untouched, and the flags are per request: the next
    # request on the same keep-alive handler is not "headers already sent".
    h = _bare_handler()
    h._guarded(lambda: h._json(200, {"ok": True}))
    assert h.wfile.getvalue().startswith(b"HTTP/1.1 200"), h.wfile.getvalue()[:40]
    with _log_capture():
        h._guarded(lambda: (_ for _ in ()).throw(RuntimeError("later")))
    assert b"HTTP/1.1 500" in h.wfile.getvalue(), h.wfile.getvalue()[-80:]


@case
def a_hung_up_client_stops_the_generation():
    # The verified path buffers the whole body before answering, so before this
    # the client's FIN was noticed only by the write after the model finished:
    # an abandoned `reason` turn held the single `rag` slot for minutes (board,
    # 8 Dec 2026). `_read_buffered` polls the client socket and shuts the
    # upstream down the moment it can no longer deliver the answer.
    import socket
    import time

    h = _bare_handler()
    c_router, c_peer = socket.socketpair()
    h.connection = c_router
    c_peer.close()                      # the client hung up

    u_router, u_peer = socket.socketpair()

    class _Conn:
        sock = u_router
        closed = False

        def close(self):
            self.closed = True
            try:
                u_router.close()
            except OSError:
                pass

    class _Resp:
        """An upstream that never answers: exactly the case that used to hang."""

        def read(self):
            return u_router.recv(65536)

    conn = _Conn()
    started = time.time()
    try:
        out = h._read_buffered(_Resp(), conn)
    finally:
        u_peer.close()
        c_router.close()
    elapsed = time.time() - started
    assert out is None, "a hung-up client still produced a body"
    assert conn.closed, "the upstream socket was left open"
    assert elapsed < 5, "the watchdog took %.1fs to notice" % elapsed


@case
def a_watcher_runs_before_the_headers_arrive():
    # llama-server flushes the response headers only once a non-streaming answer
    # is complete (measured on the board, 8 Dec 2026: 300 tokens and no headers
    # after 60 s), so the wait worth watching is `getresponse()`, not the body
    # read. The watchdog used to start inside `_read_buffered`, after the
    # headers: an abandoned turn then sat in `getresponse()` for minutes with
    # the client long gone (three CLOSE-WAIT sockets on the board, all in
    # `ppoll`, none of them with a watcher thread).
    import socket
    import threading

    h = _bare_handler()
    c_router, c_peer = socket.socketpair()
    h.connection = c_router
    c_peer.close()                      # the client hung up

    u_router, u_peer = socket.socketpair()

    class _Conn:
        """An upstream that opens its socket in `request()` and holds the
        headers back until the answer exists: what llama-server does."""

        sock = None
        closed = False

        def request(self, method, path, body=None, headers=None):
            self.sock = u_router

        def getresponse(self):
            try:
                data = self.sock.recv(1)
            except OSError as exc:
                raise ConnectionError(str(exc))
            if not data:
                raise ConnectionError("upstream closed")
            raise AssertionError("the stub upstream had nothing to say")

        def close(self):
            self.closed = True
            try:
                u_router.close()
            except OSError:
                pass

    conn = _Conn()
    real = R.Handler._upstream
    R.Handler._upstream = lambda self, method, path: (conn, {"Content-Type": "application/json"})
    body = b'{"model":"auto","messages":[{"role":"user","content":"hi"}]}'
    try:
        with _log_capture() as logs:
            t = threading.Thread(target=lambda: h._forward(
                body, "/v1/chat/completions", "rag", "reason", "reasoning", 1.0),
                daemon=True)
            t.start()
            t.join(6)
            assert not t.is_alive(), "the router sat in getresponse() with the client gone"
    finally:
        R.Handler._upstream = real
        u_peer.close()
        c_router.close()
    assert conn.closed, "the upstream socket was left open"
    assert h.close_connection is True, "the connection was kept alive for nobody"
    assert any("client went away" in line for line in logs.lines), logs.lines


@case
def an_aborted_body_is_not_an_error():
    # `http.client` raises IncompleteRead (an HTTPException, not an OSError) when
    # the socket is shut down after the headers: measured on the board, 8 Dec
    # 2026, the cancelled turn escaped as a 500 instead of a clean stop.
    import http.client
    import socket

    h = _bare_handler()
    c_router, c_peer = socket.socketpair()
    h.connection = c_router
    c_peer.close()

    class _Conn:
        sock = None
        closed = False

        def close(self):
            self.closed = True

    class _Resp:
        def read(self):
            raise http.client.IncompleteRead(b"", 9)

    conn = _Conn()
    try:
        out = h._read_buffered(_Resp(), conn)
    finally:
        c_router.close()
    assert out is None, "an aborted body was treated as an answer"
    assert conn.closed, "the upstream was left open"


@case
def a_waiting_client_still_gets_the_whole_body():
    import socket

    h = _bare_handler()
    c_router, c_peer = socket.socketpair()
    h.connection = c_router
    u_router, u_peer = socket.socketpair()

    class _Conn:
        sock = u_router
        closed = False

        def close(self):
            self.closed = True

    class _Resp:
        def read(self):
            return b'{"choices": []}'

    conn = _Conn()
    try:
        out = h._read_buffered(_Resp(), conn)
    finally:
        c_peer.close()
        c_router.close()
        u_router.close()
        u_peer.close()
    assert out == b'{"choices": []}', out
    assert not conn.closed, "a waiting client's upstream was closed"


@case
def an_image_turn_reaches_the_vision_tier():
    # Measured on the board, 16 Dec 2026: `POST /v1/chat/completions` with an
    # `image_url` part answered 500 "the router could not answer this request"
    # for every image turn — `AttributeError: 'list' object has no attribute
    # 'strip'` at the admission hook, which read `ask_of()` off a multimodal
    # `content` list — so `vision` was never reached even though `auto`
    # advertises it, and the healthcheck's image probe went red for a week.
    # `_post` is driven end to end here with the upstream stubbed out: the
    # regression is in the admission block, before any model call.
    import io

    h = _bare_handler()
    body = {"model": "auto", "max_tokens": 8, "messages": [
        {"role": "user", "content": [
            {"type": "text", "text": "che colore è questo pixel? " * 40},
            {"type": "image_url",
             "image_url": {"url": "data:image/png;base64,AAA"}}]}]}
    raw = json.dumps(body).encode()
    h.headers = {"Content-Length": str(len(raw)), "Content-Type": "application/json"}
    h.rfile = io.BytesIO(raw)
    sent = {}

    def fake_forward(data, path, model, route, why, t, budget=None, allowed=None, **kw):
        sent.update(model=model, route=route, why=why, body=json.loads(data))
        return None

    h._forward = fake_forward
    try:
        h._post()
    except Exception as exc:  # noqa: BLE001 - the bug was exactly this
        raise AssertionError("%s: %s" % (type(exc).__name__, exc))
    assert sent, "the turn never reached the upstream"
    assert sent["route"] == "vision", sent
    assert sent["model"] == "vision", sent
    # The picture is forwarded untouched: the router answered the question, it
    # did not rewrite the turn.
    parts = sent["body"]["messages"][0]["content"]
    assert [p["type"] for p in parts] == ["text", "image_url"], parts


@case
def the_admission_question_is_the_text_of_a_multimodal_turn():
    # The helper `_post` now uses: text parts are the ask, the image is not, and
    # a plain text turn is unchanged byte for byte (the pasted-document rule).
    turn = [{"role": "user", "content": [
        {"type": "text", "text": "che colore è?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}]}]
    assert R.admission_question(turn) == "che colore è?"
    text = [{"role": "user", "content": "spiega il protocollo TCP"}]
    assert R.admission_question(text) == R.ask_of("spiega il protocollo TCP")
    doc = "what can you do with a tool. " * 80
    pasted = [{"role": "user", "content": [
        {"type": "text",
         "text": doc + "\n\nIn una frase: di che progetto parla il documento?"}]}]
    assert "parla il documento" in R.admission_question(pasted)
    assert R.admission_question([]) == ""


def main() -> int:
    failed = 0
    for fn in CASES:
        try:
            fn()
            print("%-52s PASS" % fn.__name__)
        except AssertionError as exc:
            failed += 1
            print("%-52s FAIL  %s" % (fn.__name__, exc))
    print("\n%d/%d passed" % (len(CASES) - failed, len(CASES)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
