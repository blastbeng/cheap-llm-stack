"""Deterministic prompt budget: the router never forwards a prompt that cannot fit.

Why this module exists (measured 30 Nov 2026). A daily Open WebUI automation on
`cheap/auto` accumulated six or seven raw `web_url_read` page dumps and died
with

    HTTP 413 prompt_too_large
    overflow cheap/auto: ~12499 tok / ~13792 tok fedeli + 1024 > contesto 8192
    D: nothing-droppable(1 blocchi) | T3: 4 messaggi troncati -> 8741
    F: cascata esaurita -> 413

The refusal was *correct* — the prompt did not fit an 8 192-token window — but
it arrived one layer in front of this router, where the tool results had not
been capped yet, and the whole turn was lost. The client cannot be taught to
compact (it is a tool loop) and a bigger window alone is not a policy: the next
loop is bigger. So the router owns the budget.

Compaction order, cheapest and least destructive first:

    1. tool results of earlier turns            -> 400-char head/tail excerpt
    2. whole older turns                        -> one system note
    3. current-turn results but the newest hop  -> 400-char excerpt
    4. oldest exchanges of the current turn     -> one system note
    5. the newest hop's results                 -> 400-char excerpt
    6. the last user message                    -> marked truncation
    7. everything but the newest exchange       -> dropped entirely

The unit inside a turn is the *exchange* (one assistant reply plus the tool
replies that answer it), not the turn: a tool loop is a single user turn with
`[call, result] x N`, so dropping whole turns can never free space in the case
this module exists for.

Rules that must not be broken:

  * an assistant message carrying `tool_calls` and the `tool` replies that
    answer it travel together. llama.cpp (--jinja) re-renders the whole history
    through the chat template on every request, and an orphan reply is a hard
    400 on every later turn, not a warning;
  * system messages and the last user message are the last things to go;
  * every cut leaves an explicit marker. A silently shortened tool result is an
    invented one: the model must be able to see that text is missing and ask
    again with a narrower query.

The estimate is deliberately conservative (chars / 3.5 plus per-message and
per-image overhead): overestimating costs a few tokens of headroom,
underestimating costs the turn.
"""

from __future__ import annotations

import json
import math
import os


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


ENABLED = os.environ.get("ROUTER_BUDGET", "1") != "0"
# Output room reserved on top of the prompt. A client that asks for more than
# this gets its own value: the reserve is the client's max_tokens when it sets
# one, capped so a runaway `max_tokens: 100000` cannot empty the prompt.
RESERVE = _env_int("ROUTER_BUDGET_RESERVE", 1024)
# Chat-template overhead llama.cpp adds on top of the tokenised messages
# (BOS/EOS, role markers, generation prompt). Measured ~30-60 on these
# templates; 256 leaves room for a long tool-call history.
SAFETY = _env_int("ROUTER_BUDGET_SAFETY", 256)
# Excerpt size for a tool result the budget has to shorten.
SHRINK_CHARS = _env_int("ROUTER_BUDGET_SHRINK_CHARS", 400)
# Absolute floor: below this a "budget" would truncate the question itself.
MIN_TARGET = _env_int("ROUTER_BUDGET_MIN_TARGET", 1024)
# Prompt size in tokens, per tier, as a LATENCY limit — not a window limit.
#
# Measured on the board, 7 Dec 2026: a 44 157-char prompt reached `chat` at
# 13 209 tokens and its prefill alone took 866 621 ms (15.2 tok/s). The body fit
# the 16 384 window, so `fit()` correctly left it alone: the window says what is
# possible, not what is worth waiting for. LFM3 is a tri-hybrid backbone, so the
# cost per token rises with the context — 21.6 ms/token at 2 247 tokens, 65.6 at
# 13 209 — and one such turn holds the chat model's only slot for fourteen
# minutes, which is a queue for every later request.
#
# So the target is `min(window - reserve - safety, cap)`:
#
#   chat 4096   measured: 4 724 tokens on the wire, 131 s of cold prefill
#               (27.3 ms/token; the same text at 13 209 tokens was 866 s)
#   tool 8192   schema room (4-10 schemas; all 31 are 7 640 tokens), not a
#               speed claim: measured 10 096 tokens on the wire and 511 s
#               (50.5 ms/token — the 1.2B is not twice the 1.7B's speed)
#   rag  4096   measured: Qwen3's tokenizer counts 6 460 tokens for that body
#               (2.2 chars/token on dense Italian) and prefill runs at
#               7.5-10 tok/s, i.e. 11-14 min
#   deep/vision/extract/embedding: their own window is already the limit
#
# The cap is an estimate (the 3.5-chars/token guess); the wire count depends on
# the model's own tokenizer. Where the window, not the cap, is the bound that
# error overflowed the extract window and produced a 400 — `correct_target`
# plus the router's `tokenizer_cap` measure it before the wire instead.
#
# 0 disables the cap for that tier (the window is then the only limit).
MAX_TOKENS = _env_int("ROUTER_BUDGET_MAX_TOKENS", 4096)
MAX = {
    "chat": _env_int("ROUTER_BUDGET_MAX_CHAT", MAX_TOKENS),
    "tool": _env_int("ROUTER_BUDGET_MAX_TOOL", 8192),
    "rag": _env_int("ROUTER_BUDGET_MAX_RAG", MAX_TOKENS),
    "deep": _env_int("ROUTER_BUDGET_MAX_DEEP", 8192),
    "vision": _env_int("ROUTER_BUDGET_MAX_VISION", 6144),
    "extract": _env_int("ROUTER_BUDGET_MAX_EXTRACT", 4096),
    "embedding-model": _env_int("ROUTER_BUDGET_MAX_EMBEDDING", 4096),
}
# An image becomes ~768 tokens for a 2B VLM; count it, do not count its URL.
IMAGE_TOKENS = _env_int("ROUTER_BUDGET_IMAGE_TOKENS", 768)
MESSAGE_OVERHEAD = 4

# Context per tier, in tokens. Defaults match config.yaml; a deployment that
# changes --ctx-size there sets the same numbers in the unit (see
# systemd/llm-router.service). Anything not listed gets CONTEXT_DEFAULT.
CONTEXT_DEFAULT = _env_int("ROUTER_CONTEXT_LENGTH", 16384)
CTX = {
    "chat": _env_int("ROUTER_CTX_CHAT", CONTEXT_DEFAULT),
    "tool": _env_int("ROUTER_CTX_TOOL", CONTEXT_DEFAULT),
    "rag": _env_int("ROUTER_CTX_RAG", 16384),
    "deep": _env_int("ROUTER_CTX_DEEP", 8192),
    # 6144, not 8192: config.yaml starts the VLM with --ctx-size 6144, and a
    # budget that believes in a window the model does not have is a 413.
    "vision": _env_int("ROUTER_CTX_VISION", 6144),
    "extract": _env_int("ROUTER_CTX_EXTRACT", 4096),
    "embedding-model": _env_int("ROUTER_CTX_EMBEDDING", 4096),
}

MARK = "[... %d characters cut by the router (prompt budget): re-run the tool " \
       "with a narrower query if the missing part matters ...]"
DROP_NOTE = ("[prompt budget: %d earlier turn(s) removed by the router to fit "
             "this model's context. If the answer needs them, ask again or read "
             "a smaller part.]")
# Same cut, different reason: the body fit the window and was still too slow to
# prefill. The model should know the limit is time, not the model's capacity.
CAP_NOTE = ("[prompt budget: %d earlier turn(s) removed by the router to keep "
            "this turn's prefill inside the latency budget (%s tokens on this "
            "board, well inside the window). Ask again with a narrower question "
            "if the missing part matters.]")
# Same cut again, and a third reason: the body was inside the window by the
# 3.5-chars-per-token estimate and over it by the model's own count. Saying
# "latency budget" there would be a lie the model could repeat to the user.
TOK_NOTE = ("[prompt budget: %d earlier turn(s) removed by the router to fit "
            "this model's context window (%d tokens by its own tokenizer, which "
            "counted the body higher than the router's estimate did). Ask again "
            "with a narrower question if the missing part matters.]")
TRUNC_NOTE = "\n\n[... %d characters cut by the router (prompt budget) ...]"


class Report:
    """What the budget did. `changed` is false when the body is untouched."""

    __slots__ = ("before", "after", "target", "capped", "shrunk", "dropped",
                 "truncated", "fits", "latency", "reason")

    def __init__(self, before, after, target):
        self.before = before
        self.after = after
        self.target = target
        self.capped = 0      # tool results shortened (steps 1 and 3)
        self.shrunk = 0      # tool results shortened only in step 1
        self.dropped = 0     # whole turns removed
        self.truncated = 0   # last user message cut
        self.fits = after <= target
        self.latency = False  # the target came from MAX, not from the window
        self.reason = ""      # "tokens": the target came from the model's count

    @property
    def changed(self) -> bool:
        return bool(self.capped or self.dropped or self.truncated) or \
            self.before != self.after

    def line(self) -> str:
        why = ", latency cap" if self.latency else \
            (", tokenizer count" if self.reason == "tokens" else "")
        return ("[budget] %d -> %d tok (target %d%s): %d result(s) shortened, "
                "%d turn(s) dropped, %d message(s) truncated%s"
                % (self.before, self.after, self.target, why, self.capped,
                   self.dropped, self.truncated,
                   "" if self.fits else " -- STILL OVER"))


def tokens(chars: int) -> int:
    return int(math.ceil(chars / 3.5))


def _content_chars(content) -> int:
    if isinstance(content, str):
        return len(content)
    if not isinstance(content, list):
        return 0
    total = 0
    for chunk in content:
        if isinstance(chunk, str):
            total += len(chunk)
        elif isinstance(chunk, dict):
            if isinstance(chunk.get("text"), str):
                total += len(chunk["text"])
    return total


def _content_images(content) -> int:
    if not isinstance(content, list):
        return 0
    return sum(1 for chunk in content
               if isinstance(chunk, dict) and chunk.get("type") in
               ("image_url", "input_image", "image"))


def estimate(body: dict) -> int:
    """Upper-bound-ish token count of what will be sent."""
    total = tokens(len(json.dumps(body.get("tools") or [], ensure_ascii=False)))
    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            continue
        total += MESSAGE_OVERHEAD
        total += tokens(_content_chars(m.get("content")))
        total += _content_images(m.get("content")) * IMAGE_TOKENS
        calls = m.get("tool_calls")
        if calls:
            total += tokens(len(json.dumps(calls, ensure_ascii=False)))
    return total


def wire_text(body: dict) -> str:
    """The text a body puts on the wire, in the shape `estimate` walks.

    The model's own tokenizer counts this; the ratio between that count and
    `estimate` is what turns the 3.5-chars-per-token guess into a number the
    window can be trusted with. Images are left out: `estimate` charges them
    IMAGE_TOKENS each and their real cost belongs to the vision encoder.
    """
    parts = []
    tools = body.get("tools")
    if tools:
        parts.append(json.dumps(tools, ensure_ascii=False))
    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            continue
        parts.append(str(m.get("role") or ""))
        content = m.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for chunk in content:
                if isinstance(chunk, str):
                    parts.append(chunk)
                elif isinstance(chunk, dict) and isinstance(chunk.get("text"), str):
                    parts.append(chunk["text"])
        calls = m.get("tool_calls")
        if calls:
            parts.append(json.dumps(calls, ensure_ascii=False))
    return "\n".join(parts)


def correct_target(target: int, estimated: int, measured: int) -> int:
    """`target` corrected by the model's own count, keeping 2% of margin.

    `estimated` is `estimate(body)`; `measured` is the tokenizer's count of the
    same body. Dense Italian runs ~2.9 chars/token, 1.24x what the estimator
    sees, so a body fitted to an extract-sized window left the wire 496 tokens
    over it (board, 7 Dec 2026: 3 703 estimated, 4 592 on the wire, llama.cpp
    `400 exceed_context_size_error`). Never raises the target, never goes below
    MIN_TARGET, and returns it unchanged when the estimate was not optimistic.
    """
    if not measured or not estimated or measured <= estimated:
        return target
    return max(MIN_TARGET, min(target, int(target * estimated / measured * 0.98)))


def cap_for(tier: str = "") -> int:
    """The latency cap of `tier` in tokens; 0 means the window is the limit."""
    try:
        return int(MAX.get(tier, MAX_TOKENS) or 0)
    except (TypeError, ValueError):
        return MAX_TOKENS


def window_target(body: dict, ctx: int) -> int:
    """What the window admits: ctx - requested output room - template safety."""
    asked = body.get("max_tokens") or body.get("max_completion_tokens")
    try:
        reserve = int(asked) if asked else RESERVE
    except (TypeError, ValueError):
        reserve = RESERVE
    reserve = max(64, min(reserve, max(64, ctx // 3)))
    return max(MIN_TARGET, ctx - reserve - SAFETY)


def target_for(body: dict, ctx: int, tier: str = "",
               cap: int | None = None) -> int:
    """The prompt target: the window, or the tier's latency cap if smaller.

    `cap` overrides the tier's configured cap; `cap=0` means "the window only".
    """
    window = window_target(body, ctx)
    if cap is None:
        cap = cap_for(tier)
    if not cap:
        return window
    return max(MIN_TARGET, min(window, cap))


def excerpt(text: str, limit: int) -> str:
    """Marked cut of one standalone text to `limit` characters (public wrapper
    for `_excerpt`, used by the tool selector's question clip)."""
    return _excerpt(text, limit)


def _excerpt(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = int(limit * 0.7)
    tail = max(0, limit - head - 90)  # the marker itself costs ~90 chars
    return text[:head] + "\n" + (MARK % (len(text) - limit)) + "\n" + \
        (text[-tail:] if tail else "")


def fit_text(text: str, ctx_name: str = "embedding-model") -> tuple[str, int]:
    """Fit ONE standalone text to the window of the model that will read it.

    `fit()` works on a chat body; the embedding route gets a bare `input` list,
    and llama.cpp answers that one with
    `400 exceed_context_size_error` the moment a single element is over the
    window (measured on the board, 2 Dec 2026: 11 502 tokens against a 4 096
    window). Nothing fitted those texts, so the caller's request thread died on
    the exception and Open WebUI got no response at all. Fitting here, in the
    module that owns fitting, covers every caller at once. Returns
    `(text, characters_cut)`; the cut is marked inside the text.
    """
    limit = int((CTX.get(ctx_name, CONTEXT_DEFAULT) - SAFETY) * 3.5)
    if len(text) <= limit:
        return text, 0
    return _excerpt(text, limit), len(text) - limit


def refit(text: str, measured_tokens: int, budget_tokens: int) -> tuple[str, int]:
    """Cut a text whose token count was MEASURED, not estimated.

    `tokens()` is a 3.5-chars-per-token guess, and the guess is what decides
    whether a text is cut at all. Measured on the board, 2 Dec 2026: the
    13 440 chars this produced are 4 294 real tokens for the embedding model,
    not 3 840 — dense European text runs near 3.1. So the estimate can put a
    text inside the window and llama.cpp can still answer 400. When the caller
    measured the tokens, this does the arithmetic the estimator could not: it
    scales the cut by the real ratio and keeps a 2 % margin for the marker.
    """
    if not measured_tokens or measured_tokens <= budget_tokens:
        return text, 0
    limit = max(256, int(len(text) * (budget_tokens / measured_tokens) * 0.98))
    if len(text) <= limit:
        return text, 0
    return _excerpt(text, limit), len(text) - limit


def _shrink_result(m: dict, limit: int) -> bool:
    """Shorten one tool message in place; True when something was cut."""
    content = m.get("content")
    if isinstance(content, str):
        new = _excerpt(content, limit)
        if new == content:
            return False
        m["content"] = new
        return True
    if isinstance(content, list):
        cut = False
        for chunk in content:
            if isinstance(chunk, dict) and isinstance(chunk.get("text"), str):
                new = _excerpt(chunk["text"], limit)
                if new != chunk["text"]:
                    chunk["text"] = new
                    cut = True
        return cut
    return False


def _split(messages: list) -> tuple[list, list]:
    """Split into a leading head (system turns) and turns.

    A turn starts at a `user` message and carries everything up to the next one.
    Two user messages in a row are ONE turn: the router appends its JSON
    instruction that way (llm_router.JSON_NOTE), and a turn boundary there lets
    the compaction ladder drop the data the instruction is about. Measured on
    the board, 7 Dec 2026: a 44 157-char invoice paste was dropped and the
    extract model answered about the note instead of the invoice.
    """
    head: list = []
    turns: list = []
    for m in messages:
        role = m.get("role") if isinstance(m, dict) else ""
        if role == "user":
            last = turns[-1][-1] if turns and turns[-1] else None
            if isinstance(last, dict) and last.get("role") == "user":
                turns[-1].append(m)
            else:
                turns.append([m])
        elif turns:
            turns[-1].append(m)
        else:
            head.append(m)
    return head, turns


def _exchanges(turn: list) -> list:
    """The unit a real agent loop is made of: one assistant reply, its results.

    A tool loop is ONE user turn containing `[assistant call, tool result] x N`:
    dropping whole turns can never free space in the case this module exists for
    (measured: a 12 499-token body with a single user turn and seven hops). So
    the compaction unit inside a turn is the exchange, and an assistant message
    carrying `tool_calls` always leaves together with the replies that answer it.
    """
    out: list = []
    for m in turn[1:]:
        if not isinstance(m, dict):
            continue
        if m.get("role") == "assistant":
            out.append([m])
        elif out:
            out[-1].append(m)
        else:
            out.append([m])
    return out


def _flatten(head: list, turns: list, note: str | None = None) -> list:
    out = list(head)
    if note:
        out.append({"role": "system", "content": note})
    for turn in turns:
        out.extend(turn)
    return out


def _results(msgs: list) -> list:
    return [m for m in msgs
            if isinstance(m, dict) and m.get("role") in ("tool", "function")]


def _truncate_user(m: dict, keep_chars: int) -> int:
    """Cut a user message to ~keep_chars, head and tail, with a marker."""
    content = m.get("content")
    if not isinstance(content, str) or len(content) <= keep_chars:
        return 0
    keep_chars = max(200, keep_chars)
    head = int(keep_chars * 0.6)
    tail = max(0, keep_chars - head - 80)
    removed = len(content) - head - tail
    m["content"] = (content[:head] + "\n" + (TRUNC_NOTE % removed) + "\n"
                    + (content[-tail:] if tail else ""))
    return removed


def _drop_oldest_exchange(turn: list, keep_last: int = 1) -> bool:
    """Remove the oldest exchange of `turn`, keeping the `keep_last` newest."""
    exchanges = _exchanges(turn)
    if len(exchanges) <= keep_last:
        return False
    victim = exchanges[0]
    ids = {id(m) for m in victim}
    turn[:] = [m for m in turn if id(m) not in ids]
    return True


def fit(body: dict, ctx: int | None = None, tier: str = "",
        cap: int | None = None) -> Report | None:
    """Compact `body['messages']` in place until it fits `ctx`.

    Returns None when there is nothing to do (no messages, or already inside the
    target) so the caller can keep the original bytes untouched.
    """
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    ctx = int(ctx or CONTEXT_DEFAULT)
    target = target_for(body, ctx, tier, cap)
    before = estimate(body)
    if before <= target:
        return None

    report = Report(before, before, target)
    if cap:                     # the caller measured it; MAX did not pick it
        report.reason = "tokens"
    else:
        report.latency = target < window_target(body, ctx)
    head, turns = _split(messages)
    if not turns:                       # nothing user-shaped; leave it alone
        return None

    def fits() -> bool:
        body["messages"] = _flatten(head, turns, note)
        report.after = estimate(body)
        return report.after <= target

    note = None

    def note_for(n: int) -> str:
        if report.reason == "tokens":
            return TOK_NOTE % (n, report.target)
        if report.latency:
            return CAP_NOTE % (n, report.target)
        return DROP_NOTE % n

    # 1. results of earlier turns are the coldest text in the request.
    for turn in turns[:-1]:
        for m in _results(turn):
            if _shrink_result(m, SHRINK_CHARS):
                report.capped += 1
                report.shrunk += 1
    if fits():
        return _done(body, report)

    # 2. whole older turns, one note in their place.
    while len(turns) > 1 and not fits():
        turns.pop(0)
        report.dropped += 1
        note = note_for(report.dropped)
    if fits():
        return _done(body, report)

    # 3. results of the current turn, except the newest exchange: that is what
    #    the next reply is about and the only part still worth full fidelity.
    current = turns[-1]
    exchanges = _exchanges(current)
    keep = {id(m) for m in exchanges[-1]} if exchanges else set()
    for m in _results(current):
        if id(m) in keep:
            continue
        if _shrink_result(m, SHRINK_CHARS):
            report.capped += 1
    if fits():
        return _done(body, report)

    # 4. oldest exchanges of the current turn (an agent loop's early hops).
    while not fits():
        if not _drop_oldest_exchange(current):
            break
        report.dropped += 1
        note = note_for(report.dropped)
    if fits():
        return _done(body, report)

    # 5. the newest results too. Losing their text is bad; a 413 is worse and
    #    the marker at least tells the model to read again with a narrower query.
    for m in _results(current):
        if _shrink_result(m, SHRINK_CHARS):
            report.capped += 1
    if fits():
        return _done(body, report)

    # 6. the question itself, last resort before losing the turn. The cut is
    #    measured after it is made: the first pass aims at `over * 3.5` chars,
    #    the marker it inserts costs ~90 more, and the estimate is not exact
    #    (measured: 8 tokens over on a 12 581-token paste) — so it repeats,
    #    tighter, until the body really is inside the target or it cannot cut.
    last_user = None
    for m in current:
        if isinstance(m, dict) and m.get("role") == "user":
            last_user = m
            break
    for _ in range(6):
        if fits():
            break
        if last_user is None:
            break
        content = last_user.get("content")
        if not isinstance(content, str) or len(content) <= 200:
            break
        over = max(1, report.after - target)
        keep_chars = max(200, len(content) - int(over * 3.5) - 400)
        if not _truncate_user(last_user, keep_chars):
            break
        report.truncated += 1
    fits()

    # 7. everything but the current exchange. A prompt that still does not fit
    #    can only be a schema block bigger than the window, and that is reported
    #    instead of being hidden. `fits()` is asked again — `report.fits` is the
    #    value from before the cuts — and a note is only written when a turn was
    #    really dropped (measured on the board, 7 Dec 2026: the stale flag put
    #    "1 earlier turn(s) removed" in front of a body where nothing was).
    if not fits():
        while _drop_oldest_exchange(current, keep_last=1):
            report.dropped += 1
        if report.dropped:
            note = note_for(report.dropped)
        fits()
    return _done(body, report)


def _done(body: dict, report: Report) -> Report:
    report.after = estimate(body)
    report.fits = report.after <= report.target
    return report


def fit_bytes(raw: bytes, model: str,
              cap: int | None = None) -> tuple[bytes, Report | None]:
    """Fit a serialized request for `model`; untouched bytes when it fits.

    `cap` overrides the tier's latency cap. The router passes a tightened one
    when the model's tokenizer says the estimate was optimistic and the window,
    not the cap, is the bound (see `correct_target`).
    """
    if not ENABLED:
        return raw, None
    try:
        body = json.loads(raw or b"{}")
    except Exception:
        return raw, None
    report = fit(body, CTX.get(model, CONTEXT_DEFAULT), model, cap)
    if report is None or not report.changed:
        return raw, report
    return json.dumps(body, ensure_ascii=False).encode(), report


def config() -> dict:
    return {"enabled": ENABLED, "reserve": RESERVE, "safety": SAFETY,
            "shrink_chars": SHRINK_CHARS, "context": dict(CTX),
            "max_tokens": dict(MAX)}
