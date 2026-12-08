#!/usr/bin/env python3
"""Battery for the `response_format` contract (router/llm_router.py).

llama.cpp accepts `response_format` and ignores it. Measured through Open WebUI
on the board, 6 Dec 2026, on a `json_object` request for the capital of Italy:

    ```json
    {"capitale": "Roma", "paese": "Italia"}
    ```

    **Rationale:** The instruction asks to return ... (finish_reason: length)

A body no `json.loads` accepts, on a route the tools route had pushed to an
800-token floor. The router now owns the contract: the value is extracted from
the wrapper when it is already there, one cold rewrite runs when it is not, and
a failure is reported in `X-Json` instead of being sent as if it were JSON.

Pure unit tests, no network, no models:

    python3 scripts/jsoncheck.py
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "router"))

import llm_router as R  # noqa: E402

CASES = []
USAGE = {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}


def case(fn):
    CASES.append(fn)
    return fn


def _completion(content, finish="stop", calls=None, model="rag") -> dict:
    message = {"role": "assistant", "content": content}
    if calls:
        message["content"] = None
        message["tool_calls"] = calls
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [{"index": 0, "finish_reason": finish, "message": message}],
        "usage": dict(USAGE),
    }


def _handler(wants, repair=None):
    """A Handler with no socket: only the JSON contract is under test."""
    handler = object.__new__(R.Handler)
    handler._json_wants = wants
    handler._json_question = "Capitale dell'Italia?"
    if repair is not None:
        handler._json_repair = lambda *a, **k: repair
    return handler


def _enforce(payload, wants=None, repair=None, question="Capitale dell'Italia?"):
    handler = _handler(wants if wants is not None else R.wants_json(
        {"response_format": {"type": "json_object"}}), repair)
    data = json.dumps(payload).encode()
    out, extra = handler._json_enforce(data, "/v1/chat/completions", "rag", question)
    return json.loads(out), extra


# ------------------------------------------------------------- detection ------
@case
def wants_json_reads_both_shapes():
    assert R.wants_json({"response_format": {"type": "json_object"}}) == {
        "kind": "json_object", "schema": None}
    schema = {"type": "object", "required": ["capitale"]}
    got = R.wants_json({"response_format": {
        "type": "json_schema", "json_schema": {"name": "x", "schema": schema}}})
    assert got == {"kind": "json_schema", "schema": schema}, got
    assert R.wants_json({"response_format": {"type": "text"}}) is None
    assert R.wants_json({}) is None
    assert R.wants_json({"response_format": "json_object"}) is None


# --------------------------------------------------------------- extraction ---
@case
def json_value_parses_a_clean_value():
    assert R.json_value('{"a": 1}') == {"a": 1}
    assert R.json_value(" [1, 2] ") == [1, 2]
    assert R.json_value('"text"') == "text"


@case
def json_value_unwraps_a_code_fence():
    assert R.json_value('```json\n{"a": 1}\n```') == {"a": 1}
    assert R.json_value("```\n[1]\n```") == [1]


@case
def json_value_finds_the_first_value_in_prose():
    text = ('```json\n{"capitale": "Roma", "paese": "Italia"}\n```\n\n'
            "**Rationale:** the instruction asks for JSON")
    assert R.json_value(text) == {"capitale": "Roma", "paese": "Italia"}
    assert R.json_value('Here it is: {"a": {"b": 2}} — done.') == {"a": {"b": 2}}


@case
def json_value_ignores_braces_inside_strings():
    assert R.json_value('note {"a": "x}y", "b": 1} tail') == {"a": "x}y", "b": 1}
    assert R.json_value('{"a": "say \\"hi\\""}') == {"a": 'say "hi"'}


@case
def json_value_refuses_truncated_or_absent_values():
    assert R.json_value('{"a": 1') is None
    assert R.json_value("no json here") is None
    assert R.json_value("") is None


@case
def a_document_request_does_not_keep_the_tool_surface():
    tools = [{"type": "function", "function": {"name": "mcp-tools-lite_web_search"}}]
    body = {"tools": tools}
    ask = "Rispondi SOLO con JSON valido con le chiavi capitale e paese dell'Italia."
    assert not R.json_needs_tools(ask, body, [{"role": "user", "content": ask}])


@case
def a_json_action_or_a_tool_loop_keeps_the_tool_surface():
    tools = [{"type": "function", "function": {"name": "mcp-tools-lite_web_search"}}]
    body = {"tools": tools}
    ask = "Cerca il prezzo di un iPhone 16 e dammi un JSON con modello e prezzo."
    assert R.json_needs_tools(ask, body, [{"role": "user", "content": ask}])
    history = [{"role": "tool", "tool_call_id": "c1", "content": "..."}]
    assert R.json_needs_tools("dammi JSON", body, history)
    assert not R.json_needs_tools(ask, {}, [{"role": "user", "content": ask}])


@case
def json_missing_checks_the_top_level_required_list():
    assert R.json_missing({"a": 1}, {"required": ["a", "b"]}) == ["b"]
    assert R.json_missing({"a": 1, "b": 2}, {"required": ["a"]}) == []
    assert R.json_missing([1], {"required": ["a"]}) == []
    assert R.json_missing({"a": 1}, None) == []


# ------------------------------------------------------------- enforcement ----
@case
def a_clean_value_is_left_byte_identical():
    payload = _completion('{"capitale": "Roma"}')
    out, extra = _enforce(payload)
    assert out["choices"][0]["message"]["content"] == '{"capitale": "Roma"}'
    assert "X-Json" not in extra, extra
    assert out["choices"][0]["finish_reason"] == "stop"


@case
def a_fenced_value_with_prose_becomes_bare_json():
    payload = _completion('```json\n{"capitale": "Roma"}\n```\n\n**Rationale:** x',
                          finish="length")
    out, extra = _enforce(payload)
    assert out["choices"][0]["message"]["content"] == '{"capitale": "Roma"}'
    assert out["choices"][0]["finish_reason"] == "stop", "a length cut survived a rewrite"
    assert extra.get("X-Json") == "extracted", extra


@case
def a_tool_call_is_not_an_answer():
    call = {"id": "c1", "type": "function",
            "function": {"name": "web_search", "arguments": "{}"}}
    payload = _completion(None, finish="tool_calls", calls=[call])
    out, extra = _enforce(payload)
    assert out["choices"][0]["message"]["tool_calls"] == [call]
    assert extra == {}, extra


@case
def an_unparseable_answer_gets_one_repair_turn():
    payload = _completion("La capitale è Roma.")
    out, extra = _enforce(payload, repair=('{"capitale": "Roma"}',
                                           {"prompt_tokens": 30, "completion_tokens": 5,
                                            "total_tokens": 35}))
    assert out["choices"][0]["message"]["content"] == '{"capitale": "Roma"}'
    assert extra.get("X-Json") == "repaired", extra
    assert out["usage"]["total_tokens"] == USAGE["total_tokens"] + 35, out["usage"]


@case
def a_failed_repair_is_reported_not_disguised():
    payload = _completion("La capitale è Roma.")
    out, extra = _enforce(payload, repair=(None, None))
    assert out["choices"][0]["message"]["content"] == "La capitale è Roma."
    assert extra.get("X-Json") == "invalid", extra


@case
def a_missing_required_key_triggers_the_repair():
    wants = {"kind": "json_schema", "schema": {"required": ["capitale", "paese"]}}
    payload = _completion('{"capitale": "Roma"}')
    out, extra = _enforce(payload, wants=wants,
                          repair=('{"capitale": "Roma", "paese": "Italia"}', None))
    assert json.loads(out["choices"][0]["message"]["content"]) == {
        "capitale": "Roma", "paese": "Italia"}
    assert extra.get("X-Json") == "repaired", extra


@case
def a_json_answer_is_not_routed_to_the_extractor():
    """A JSON output format is not an extraction task.

    Measured on the board, 7 Dec 2026: this exact prompt matched "json con" in
    EXTRACT_RE, went to the 350M `extract` tier after a 30 s cold load, and came
    back as {"lingua": "Italiano", "periodo": "Renaissance", ...} — the asked
    keys were never produced, and X-Json reported `repaired` because the value
    was valid JSON. `chat` answered {"capitale": "Roma", "paese": "Italia"}.
    """
    ask = ("Rispondi solo con un oggetto JSON con le chiavi capitale e paese "
           "per l'Italia.")
    msgs = [{"role": "user", "content": ask}]
    body = {"response_format": {"type": "json_object"}, "messages": msgs}
    assert not R.extraction_has_source(ask)
    saved, R.CLASSIFIER = R.CLASSIFIER, False
    try:
        route, why = R._decide_cold(msgs, ask, body)
    finally:
        R.CLASSIFIER = saved
    assert route != "extract", (route, why)


@case
def an_extraction_with_the_text_still_reaches_the_specialist():
    doc = ("Mario Rossi, nato a Vattelapesca il 3 marzo 1970, residente in via "
           "dei Mille 12, codice fiscale RSSMRA70C03L219X. ") * 6
    ask = "Estrai i campi da questo testo e rispondi in JSON.\n\n" + doc
    msgs = [{"role": "user", "content": ask}]
    body = {"response_format": {"type": "json_object"}, "messages": msgs}
    assert R.extraction_has_source(ask)
    route, why = R._decide_cold(msgs, ask, body)
    assert (route, why) == ("extract", "extract-json"), (route, why)


@case
def a_tight_client_cap_still_has_room_for_the_value():
    """max_tokens 80 and the assistant route's 96-token thought = empty content.

    Measured on the board, 7 Dec 2026: max_tokens 80 -> content "" with
    finish_reason length; max_tokens 100 -> the value. The JSON floor raises a
    tight cap to 256 (the tools route already raises its own to 800) and leaves
    a bigger one alone.
    """
    tight = {"response_format": {"type": "json_object"}, "max_tokens": 80,
             "messages": [{"role": "user", "content": "Capitale dell'Italia?"}]}
    out = R.apply_route_knobs(tight, "assistant")
    # The JSON floor (256) is the one that fires: it is room for the value, and
    # after it the cap holds the thought plus 160 tokens of value, so the thought
    # stays. (A plain chat turn with the same 80-token cap drops the thought
    # instead -- see wirecheck a_short_answer_cap_drops_the_thought_not_the_cap.)
    assert out["max_tokens"] == R.JSON_MIN_MAX_TOKENS, out
    assert out["reasoning_budget_tokens"] == 96, out
    assert out["reasoning_budget_tokens"] == 96, out
    roomy = {"response_format": {"type": "json_object"}, "max_tokens": 500,
             "messages": [{"role": "user", "content": "Capitale dell'Italia?"}]}
    assert R.apply_route_knobs(roomy, "assistant")["max_tokens"] == 500


@case
def an_empty_answer_gets_one_rewrite_and_a_label():
    payload = _completion("")
    out, extra = _enforce(payload, repair=('{"capitale": "Roma"}', None))
    assert json.loads(out["choices"][0]["message"]["content"]) == {"capitale": "Roma"}
    assert extra.get("X-Json") == "repaired", extra


@case
def an_empty_answer_without_a_rewrite_is_labelled():
    out, extra = _enforce(_completion(""), repair=(None, None))
    assert extra.get("X-Json") == "invalid", extra


@case
def an_error_body_passes_through():
    err = {"error": {"message": "boom", "type": "upstream_error"}}
    out, extra = _enforce(err)
    assert out == err and extra == {}, (out, extra)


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
