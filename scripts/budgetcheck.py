#!/usr/bin/env python3
"""Battery for the deterministic prompt budget (router/budget.py).

The bug it guards (30 Nov 2026): a 12 499-token agentic body was refused with
HTTP 413 by the proxy in front of the board, because the client's tool loop had
accumulated seven raw page dumps. The budget has to make that body fit, without
ever separating an assistant `tool_calls` message from the `tool` replies that
answer it — llama.cpp re-parses the whole history through the chat template on
every request, and an orphan reply is a hard 400 forever after.

Pure unit tests, no network, no models:

    python3 scripts/budgetcheck.py
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "router"))

import budget as B  # noqa: E402

CASES = []


def case(fn):
    CASES.append(fn)
    return fn


def _assistant_call(call_id: str, name: str = "web_url_read") -> dict:
    return {"role": "assistant", "content": None,
            "tool_calls": [{"id": call_id, "type": "function",
                            "function": {"name": name,
                                         "arguments": '{"url": "https://example.it/p"}'}}]}


def _tool(call_id: str, chars: int) -> dict:
    return {"role": "tool", "tool_call_id": call_id,
            "content": ("prezzo 649 EUR, profondita 51 cm, classe A. " * (chars // 48 + 1))[:chars]}


def _loop_body(turns: int = 6, chars: int = 6000, tools: int = 10,
               last_chars: int | None = None) -> dict:
    """What Open WebUI actually sent: one user turn, one big result per hop."""
    msgs = [{"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Find the best compact tumble dryers today "
                                       "and send them to Telegram."}]
    for i in range(turns):
        msgs.append(_assistant_call("call_%d" % i))
        big = last_chars if (last_chars and i == turns - 1) else chars
        msgs.append(_tool("call_%d" % i, big))
    msgs.append({"role": "assistant", "content": "Here are the dryers."})
    body = {"model": "chat", "messages": msgs,
            "tools": [{"type": "function",
                       "function": {"name": "tool_%d" % i,
                                    "description": "x" * 120,
                                    "parameters": {"type": "object", "properties": {}}}}
                      for i in range(tools)]}
    return body


def _pairs_ok(body: dict) -> bool:
    """Every tool reply must answer a call that is still in the history."""
    open_ids, done = set(), set()
    for m in body["messages"]:
        if m.get("role") == "assistant":
            for c in m.get("tool_calls") or []:
                open_ids.add(str(c.get("id")))
        elif m.get("role") == "tool":
            rid = str(m.get("tool_call_id"))
            if rid not in open_ids:
                return False
            done.add(rid)
    return True


@case
def small_body_is_untouched():
    body = {"messages": [{"role": "user", "content": "ciao"}]}
    raw = b'{"messages": [{"role": "user", "content": "ciao"}]}'
    out, rep = B.fit_bytes(raw, "chat")
    assert rep is None and out is raw, (rep, out)


@case
def the_measured_12499_fits_8k():
    body = _loop_body(turns=7)
    assert B.estimate(body) >= 12000, B.estimate(body)
    rep = B.fit(body, 8192)
    assert rep is not None and rep.changed and rep.fits, rep and rep.line()
    assert rep.after <= 8192 - 1024, rep.line()


@case
def the_same_body_passes_untouched_at_16k():
    # window admission, with the latency cap explicitly off: the window is a
    # door, and 16 k does open for 13 k. The cap (next cases) is the policy.
    body = _loop_body(turns=7)
    assert B.fit(body, 16384, cap=0) is None, "16384 should admit the 13k body as-is"


@case
def a_body_that_fits_the_window_is_capped_for_latency():
    # The board, 7 Dec 2026: 13 209 tokens on `chat` fit the 16 384 window and
    # spent 866 621 ms in prefill (15.2 tok/s, one slot held for 14 minutes).
    # The window said yes; the latency budget has to say no.
    body = {"messages": [{"role": "user",
                          "content": "A" * 44000 + "\nFINE DOCUMENTO\n"}]}
    rep = B.fit(body, 16384, tier="chat")
    assert rep is not None and rep.changed and rep.fits, rep and rep.line()
    assert rep.latency, "the report must name the cap as the reason"
    assert rep.after <= B.MAX["chat"], rep.line()
    assert "latency cap" in rep.line(), rep.line()
    assert "prompt budget" in body["messages"][-1]["content"], \
        body["messages"][-1]["content"][-200:]
    assert body["messages"][-1]["content"].rstrip().endswith("FINE DOCUMENTO")


@case
def the_tool_tier_keeps_room_for_its_schemas():
    # 4-10 tool schemas are legitimate prompt weight on `tool` (all 31 MCP
    # schemas are 7 640 tokens), so its cap is 8 k, not the chat tier's 4 k.
    # The cap is schema room, not a speed claim: measured on the board (7 Dec
    # 2026) a fitted 8 k body reached `tool` as 10 096 tokens and prefilled at
    # 50.5 ms/token (19.8 tok/s) — the 1.2B is not twice the 1.7B's speed.
    body = {"messages": [{"role": "user", "content": "x" * 40000}]}
    assert B.target_for(body, 16384, "tool") == B.MAX["tool"] == 8192, \
        B.target_for(body, 16384, "tool")
    assert B.target_for(body, 16384, "chat") == B.MAX["chat"] == 4096


@case
def the_tokenizer_correction_is_arithmetic_not_magic():
    body = {"tools": [{"type": "function",
                       "function": {"name": "web_search", "parameters": {}}}],
            "messages": [{"role": "user", "content": "x" * 3500},
                         _assistant_call("call_1")]}
    text = B.wire_text(body)
    assert "web_search" in text and "call_1" in text, text[:200]
    assert "x" * 100 in text and "web_search" in text
    # not optimistic: unchanged; no measurement: unchanged
    assert B.correct_target(4000, 2000, 1500) == 4000
    assert B.correct_target(4000, 2000, None) == 4000
    assert B.correct_target(4000, 2000, 3000) == 2613     # 4000*2000/3000*0.98
    assert B.correct_target(B.MIN_TARGET, 500, 900) == B.MIN_TARGET


@case
def a_dense_paste_is_cut_by_the_model_s_own_count():
    # The board, 7 Dec 2026: a 44 157-char invoice paste, classed as extraction,
    # was fitted to 3 703 estimated tokens for `extract` and reached llama.cpp
    # as 4 592 -> `400 exceed_context_size_error`. Dense Italian runs ~2.9
    # chars/token, 1.24x the estimator's 3.5, and a window-sized target has no
    # room for that error. The tokenizer's count must tighten the target before
    # the wire, not after the 400.
    para = ("Fattura elettronica numero 0042 del 03/12/2026 - Fornitore Energia "
            "Verde Srl, via del Ponte 18, partita IVA 01234567890, codice "
            "destinatario ABC1234. Totale documento 118,75 euro. " )
    body = {"messages": [{"role": "user",
                          "content": (para * 100)[:44080] + "\nQuante voci?"}],
            "max_tokens": 32}
    ctx, drift = 4096, 1.240
    est = B.estimate(body)
    target = B.target_for(body, ctx, "extract")
    window = B.window_target(body, ctx)
    assert target == window == 3776, (target, window)   # the window is the bound
    assert est > window
    tighter = B.correct_target(target, est, int(est * drift))
    assert tighter < target, (tighter, target)
    rep = B.fit(body, ctx, "extract", cap=tighter)
    assert rep is not None and rep.changed and rep.fits, rep and rep.line()
    assert rep.target == tighter and rep.truncated == 1, rep.line()
    assert rep.reason == "tokens" and "tokenizer count" in rep.line(), rep.line()
    # what the model will count for the body we are about to send
    assert rep.after * drift <= window, (rep.after, est, window)
    assert "prompt budget" in body["messages"][-1]["content"]
    assert body["messages"][-1]["content"].rstrip().endswith("Quante voci?")


@case
def a_caller_can_tighten_the_target():
    raw = json.dumps({"messages": [{"role": "user", "content": "y" * 40000}]}).encode()
    out, rep = B.fit_bytes(raw, "extract", cap=2000)
    assert rep is not None and rep.target == 2000 and rep.fits, rep and rep.line()
    assert len(out) < len(raw) and b"prompt budget" in out
    assert B.fit_bytes(b"not json", "extract", cap=2000) == (b"not json", None)


@case
def the_cut_names_its_real_reason():
    # Three different reasons to drop an earlier turn, and the model reads one
    # note: the window (no cap), the latency cap, the model's own token count.
    # Saying "latency budget" for a tokenizer cut is a lie the model can repeat
    # to the user, so each note must name its own limit. Measured on the board
    # (7 Dec 2026): a fitted extract body left the wire 496 tokens over and
    # `400 exceed_context_size_error` was the answer.
    dense = ("Fattura elettronica del 03/12/2026, fornitore Energia Verde Srl, "
             "partita IVA 01234567890, totale documento 118,75 euro. ") * 20
    def body():
        # Real history: a question, the answer that came back, the next question.
        msgs = []
        for i in range(6):
            msgs.append({"role": "user", "content": dense + " domanda %d" % i})
            msgs.append({"role": "assistant", "content": "risposta %d" % i})
        return {"messages": msgs}

    def note(rep_body):
        found = [m.get("content") or "" for m in rep_body["messages"]
                 if m.get("role") == "system" and "prompt budget" in (m.get("content") or "")]
        assert found, "a dropped turn must leave a note"
        return found[0]

    raw = body()
    window = B.fit(raw, 4096, cap=0)
    assert window is not None and window.dropped >= 1, window and window.line()
    assert not window.latency and window.reason == "", window.line()
    assert "latency budget" not in note(raw) and "tokenizer" not in note(raw)

    capped = body()
    slow = B.fit(capped, 16384, tier="chat")
    assert slow is not None and slow.latency and slow.reason == "", slow.line()
    assert "latency budget" in note(capped), note(capped)

    measured = body()
    tight = B.fit(measured, 16384, cap=2000)
    assert tight is not None and tight.reason == "tokens", tight.line()
    assert not tight.latency, "a cap the caller measured did not come from MAX"
    assert "tokenizer count" in tight.line(), tight.line()
    assert "own tokenizer" in note(measured), note(measured)
    assert "latency budget" not in note(measured), note(measured)


@case
def a_router_instruction_is_not_a_new_turn():
    # Measured on the board, 7 Dec 2026: a `response_format` request gets
    # `JSON_NOTE` appended as a second user message (llm_router), and the
    # ladder read that as "an earlier turn" — it dropped the 44 157-char
    # invoice and kept the instruction, so a 350M answered about the note.
    # Two adjacent user messages are one turn; the question is never the
    # thing that gets dropped first.
    para = ("Fattura elettronica numero 0042 del 03/12/2026 - Fornitore Energia "
            "Verde Srl, via del Ponte 18, partita IVA 01234567890, codice "
            "destinatario ABC1234. Totale documento 118,75 euro. ")
    note = ("Reply with one valid JSON value only: no markdown fences, no prose. "
            "If the request names a shape, use exactly its keys.")
    paste = (para * 300)[:44157]
    body = {"messages": [{"role": "user", "content": paste},
                         {"role": "user", "content": note}]}
    rep = B.fit(body, 4096, "extract")
    assert rep is not None and rep.dropped == 0 and rep.truncated == 1, rep.line()
    assert len(body["messages"]) == 2, [m.get("role") for m in body["messages"]]
    assert body["messages"][1]["content"] == note, "the instruction must be intact"
    first = body["messages"][0]["content"]
    assert "prompt budget" in first, first[-200:]
    assert first.rstrip().endswith(paste[-60:]), first[-120:]
    assert not any(m.get("role") == "system" for m in body["messages"]), \
        "nothing was dropped, so nothing is noted"


@case
def a_short_turn_is_never_touched_by_the_cap():
    body = {"messages": [{"role": "user", "content": "che tempo fa a Roma?"}]}
    for tier in ("chat", "tool", "rag", "deep", "vision", "extract"):
        assert B.fit(body, B.CTX.get(tier, B.CONTEXT_DEFAULT), tier) is None, tier


@case
def the_window_still_wins_when_it_is_smaller_than_the_cap():
    # extract/embedding run a 4 096 window: the target must stay the window's,
    # not the (larger) global cap.
    body = {"messages": [{"role": "user", "content": "x" * 40000}]}
    assert B.target_for(body, 4096, "extract") < B.MAX["chat"], \
        B.target_for(body, 4096, "extract")


@case
def tool_pairs_survive_every_step():
    for ctx in (8192, 4096, 2048):
        body = _loop_body()
        B.fit(body, ctx)
        assert _pairs_ok(body), "orphan tool reply at ctx=%d" % ctx


@case
def old_results_are_excerpted_not_silently_shortened():
    body = _loop_body()
    B.fit(body, 8192)
    cut = [m for m in body["messages"]
           if m.get("role") == "tool" and "prompt budget" in (m.get("content") or "")]
    assert cut, "no marker in any shortened result"
    for m in cut:
        assert len(m["content"]) <= B.SHRINK_CHARS + 200, len(m["content"])


@case
def the_question_is_never_the_first_thing_dropped():
    body = _loop_body()
    question = body["messages"][1]["content"]
    B.fit(body, 8192)
    users = [m["content"] for m in body["messages"] if m.get("role") == "user"]
    assert users and users[-1] == question, users[-1][:80]


@case
def oldest_turns_go_before_the_current_one():
    # results already below the excerpt size: only dropping a whole turn can
    # win space here, which is the branch the note exists for.
    body = _loop_body(turns=40, chars=350, tools=2)
    B.fit(body, 4000)
    ids = [m.get("tool_call_id") for m in body["messages"] if m.get("role") == "tool"]
    assert "call_39" in ids, ids         # current turn kept
    assert "call_0" not in ids, ids      # oldest removed
    notes = [m for m in body["messages"] if m.get("role") == "system"
             and "prompt budget" in (m.get("content") or "")]
    assert notes, "no compaction note"


@case
def a_huge_paste_is_truncated_with_a_marker_and_its_tail_kept():
    body = {"messages": [{"role": "system", "content": "sys"},
                         {"role": "user",
                          "content": ("A" * 40000) + "\nFINE DOCUMENTO\n"}]}
    rep = B.fit(body, 8192)
    user = body["messages"][-1]["content"]
    assert rep is not None and rep.fits and rep.truncated == 1, rep and rep.line()
    assert "prompt budget" in user
    assert user.rstrip().endswith("FINE DOCUMENTO"), user[-40:]


@case
def idempotent():
    body = _loop_body()
    B.fit(body, 8192)
    before = B.estimate(body)
    assert B.fit(body, 8192) is None, "second pass changed a body that already fits"
    assert B.estimate(body) == before


@case
def images_are_counted_as_tokens_not_as_urls():
    small = {"messages": [{"role": "user", "content": "descrivi"}]}
    big = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "descrivi"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]}
    assert B.estimate(big) - B.estimate(small) >= B.IMAGE_TOKENS, B.estimate(big)


@case
def reserve_follows_the_client_max_tokens():
    # the reserve rule lives in the window target; the tier cap is applied on
    # top of it and can only lower the result.
    body = {"max_tokens": 4000, "messages": [{"role": "user", "content": "x"}]}
    assert B.window_target(body, 8192) < B.window_target({"messages": []}, 8192)
    body["max_tokens"] = 100000
    assert B.window_target(body, 8192) >= 8192 // 3, B.window_target(body, 8192)
    assert B.target_for(body, 32768, "chat") == B.MAX["chat"]
    assert B.target_for(body, 8192, "chat") <= B.window_target(body, 8192)


@case
def schemas_alone_over_the_window_are_reported_not_hidden():
    body = {"messages": [{"role": "user", "content": "x"}],
            "tools": [{"type": "function",
                       "function": {"name": "t%d" % i, "description": "y" * 900,
                                    "parameters": {"type": "object"}}}
                      for i in range(40)]}
    rep = B.fit(body, 2048)
    assert rep is not None and rep.fits is False, rep and rep.line()


@case
def no_messages_is_not_an_error():
    assert B.fit({}, 8192) is None
    out, rep = B.fit_bytes(b"not json", "chat")
    assert out == b"not json" and rep is None


@case
def a_text_over_the_embedding_window_is_fitted():
    # The measured 400 (board, 2 Dec 2026): one input of 11 502 tokens against
    # the 4 096-token embedding window -> `exceed_context_size_error`, and the
    # caller's request thread died on the exception.
    long_text = "bilancio " * 6000            # 67 000 chars ~ 19 143 tokens
    fitted, cut = B.fit_text(long_text)
    assert cut > 0 and len(fitted) < len(long_text), (len(fitted), cut)
    # what the wire needs is what the server has: the estimate must land inside
    # the real window (SAFETY absorbs the marker the cut itself adds)
    assert B.tokens(len(fitted)) <= B.CTX["embedding-model"], B.tokens(len(fitted))
    assert "prompt budget" in fitted, "the cut is not marked inside the text"


@case
def a_measured_token_count_beats_the_estimate():
    # the board, 2 Dec 2026: what the estimator calls 3 840 tokens are 4 294,
    # and llama.cpp answers 400 to the estimate. With a measured count the cut
    # lands inside the window at the REAL ratio (3.14 chars/token here).
    text = "x" * 13440
    fitted, cut = B.refit(text, 4294, B.CTX["embedding-model"] - B.SAFETY)
    assert cut > 0 and len(fitted) < 12100, (len(fitted), cut)
    assert int(len(fitted) / 3.14) <= B.CTX["embedding-model"], len(fitted)
    assert B.refit(text, 3000, B.CTX["embedding-model"] - B.SAFETY) == (text, 0)


@case
def a_text_inside_the_window_is_not_touched():
    text = "che giorno della settimana consegnano a Via Garzia 11?"
    fitted, cut = B.fit_text(text)
    assert fitted == text and cut == 0, (fitted, cut)
    assert B.fit_text("", "embedding-model") == ("", 0), "empty input stays empty"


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
