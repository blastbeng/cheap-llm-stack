# cheap-llm-stack

An OpenAI-compatible LLM stack for a **12 GB ARM single-board computer** (Orange Pi
Zero 3W, Allwinner A733: 2× Cortex-A76 + 6× Cortex-A55, no usable GPU/NPU) that is
built around one rule:

> **Answer from evidence, or say that you cannot.**

It is a pipeline of small, specialised models behind a deterministic router — not one
big model asked to do everything. Everything below is measured on the board; the
numbers are `tok/s` through the running server, not datasheet figures.

---

## Why this exists

A 7.5 B dense model on this board decodes at **2.8 tok/s** and prefills at 14 tok/s,
and still invents facts when asked from memory. Two models in a row (a MoE and a dense
Nemotron) produced confident wrong answers with no tool result in context, and the
faster one was no more reliable. The constraint is not fixable with a bigger model:

- memory bandwidth is ~**16 GB/s**, so decode speed is `16 / model_size_GB`;
- a 16 k-token prompt is a **20-minute prefill** at 14 tok/s;
- context rot is measurable on small models well before the window is full.

So the stack moved the accuracy into the architecture: small models for narrow jobs,
a policy layer that decides what may be answered, and a verifier that checks the
answer against the evidence it cited.

---

## Architecture

```
                 ┌──────────────────────────────────────────────┐
Open WebUI ─┐    │  llm-router  :10000  (Python, stdlib only)    │
LiteLLM    ─┼───▶│  · intent + language (embedding kNN, regex)   │
curl/agents─┘    │  · dynamic tool surface (top-k schemas)       │
                 │  · deterministic tool forcing                 │
                 │  · [S#] evidence ledger                       │
                 │  · citation + claim verification              │
                 └───────────────┬──────────────────────────────┘
                                 │ OpenAI API
                 ┌───────────────▼──────────────────────────────┐
                 │  llama-swap  :10001  (model pool, groups)     │
                 └───┬──────────────────┬─────────────────────┘
                     │                  │
              embedding-model          tool            chat ─┐   vision ─┐
              Qwen3-Emb-0.6B      Qwen3.5-4B + MTP   Qwen3.5-2B  LFM3-VL │
              (core, persistent)  (core, persistent) (heavy: they swap) ─┘
```

`core` is `embedding-model` + `tool`, `swap: false`, `persistent: true`: 7.0 GB
committed, warm at every request, and no eviction to pay for with a microSD read.
`heavy` is `chat` + `vision` with `swap: true`, so an image turn evicts the 2B and
never the 4B. With all three warm the board measures 9.5 GB RSS, 42 MB of swap and
5.8 GB of reclaimable page cache (16 Dec 2026); that is the ceiling this hardware has, and every
additional resident model is a swap story waiting to happen.

---

## Models

Four ids, and only two of them answer text.

| id | model | GGUF | decode | prefill | role |
|---|---|---|---|---|---|
| `embedding-model` | Qwen3-Embedding-0.6B Q8_0 | 0.64 GB | — | ~78 tok/s | route prototypes, tool ranking, evidence ranking, claim verification (1024-d) |
| `chat` | Qwen3.5-2B Q4_0 | 1.21 GB | 7.1 tok/s | ~30 tok/s | chitchat, one-liners, rewrite |
| `tool` | Qwen3.5-4B Q4_0 + MTP | 2.67 GB | 3.0 tok/s | 17-19 tok/s | tool calls, synthesis from the ledger, reasoning, JSON extraction, the verifier's judge |
| `vision` | LFM3-VL-2B + mmproj | 1.25 GB | — | — | images, OCR, screenshots, on demand |

`tool` carries every job that needs judgement: fill a schema, read a ledger, decide
an entailment, write from evidence. `chat` exists because most turns need none of
that and a 2B answers them 2.3x faster. The split was measured, not assumed: on the
bakeoff golden set (19 tool cases, 10 grounded, 8 chat) the 4B scored **33/37**
against **30/37** for the five-model stack it replaced, while the 2B alone managed
8/8 chat at 7.1 tok/s and 6/10 on tool cases — exactly the work it is not given. A
9B Q4_K_M was also measured: same quality on this golden set (17/19 tool, 8/10
grounded) at 1.07 tok/s, so it is not on the board at all.

`--spec-type draft-mtp --spec-draft-n-max 2` on `tool`: the model's own
multi-token-prediction head drafts, the model verifies, 2.5 -> 3.03 tok/s measured
with 86-90 % acceptance. `scripts/mtpcheck.py` proves it is still drafting after
every rebuild, because a build that drops the flag starts, answers and looks
correct — just 30-40 % slower, which no other check would notice.

Resident set: `embedding-model` + `tool` are the `core` group (persistent, never
evicted, ~7.0 GB committed); `chat` shares the `heavy` group with `vision` and
`swap: true`, so a rare image turn evicts the 2B instead of pushing the board over
12 GB. Measured 16 Dec 2026 with all three warm: **9.5 GB RSS** (2.49 + 5.61 +
1.36), 42 MB of swap, 5.8 GB of page cache, 47 C. The same stack committed
12.1 GB - 4.2 GB of it in zram - while the prompt cache was unbounded; the
`cache_args` macro in `config.yaml` is what bounded it. That is the whole budget,
and it is why there are two text tiers and not five.

Every id answers to exactly one name: the router advertises **`auto`** and
**`embedding-model`** on `GET /v1/models` and nothing else, so no client can pin a
tier and bypass the routing. A concrete tier id is still honoured when an operator
sends it on purpose — `curl` against one tier is how a model is debugged — it is
just never listed. Route names resolve before the wire as well: `fast`/`assistant`
-> `chat`, `tools`/`synth`/`reason`/`extract`/`deep` -> `tool`,
`vision`/`vision-docs` -> `vision`, `embedding` -> `embedding-model`.

Prefill is what a long prompt costs and it is the number that decides the
budget, not the window: at 17-19 tok/s on `tool`, a 4 000-token body is four
minutes before the first token, and the cost per token rises with the context.
That is why the router compacts instead of raising the window: per-route caps
(`ROUTER_BUDGET_MAX_*`), evidence ranked down to the 8 lines that match the
question, tool results capped at 1 500 chars as they enter the history, and a
2 048-token ceiling on the synthesis turn.

Thinking never reaches `content`. Every tier starts with `--reasoning-format
deepseek`, so a thought goes to `message.reasoning_content` and the answer is the
only thing in `message.content` — in a buffered body and in every streamed delta.
Measured on the board, 8 Dec 2026, with the default (`auto`): a chat turn whose
96-token budget ran out wrote its whole monologue into `content` and then a bare
closing think tag followed by the answer — `…Quindi hai detto che lavori a
Trento.<closing tag>A Trento.` The same turn with `deepseek` streamed the answer
in `content` and the trace in `reasoning_content`, answered `Hai detto tu stesso:
**Luca, lavoro a Trento**.`, and no template token was left on the wire. The
verifier reads `content` only, so monologue can no longer be counted as a claim.

Every route carries its own thinking budget, and none is left unlimited. A route
with no entry used to forward *no* budget at all, which llama.cpp reads as
unrestricted: on 8 Dec 2026 the `fast` route spent 106-136 tokens of thought to
answer `Ciao, come stai?` (4.8 s for a six-token answer) and the same turn with a
30-token client cap came back as **empty content** with `finish_reason: length` —
the "hung chat" a user sees. `fast` now gets 16 (a three-city list: 7.6-8.4 s with
the exact list, 18.5-21.3 s unlimited and rambling), an extractor gets 0 (it copies
fields, it does not think), and a pure social turn gets 0 by its routing *reason*
(`chitchat`, including the classifier's `llm:chitchat/low`): `come stai?` answered
in 2.5 s with a greeting instead of 6.2 s with the model introducing itself. The
client's `max_tokens` is never rewritten; when it cannot hold the thought plus a
one-liner the thought shrinks to a floor of 8, not to 0 — at 0 the same model wrote
a self-correcting monologue into `content` (`…nel **Lombardia**? No, la Lombardia…`).

A proxy prefix is not a second id. When an OpenAI connection is configured with a
prefix (`cheap`), the client sends `cheap/auto`; the router strips the prefix and
resolves the suffix against the tables above, so `cheap/auto` is `auto`,
`cheap/fast` is `fast`, and a suffix that is neither a route nor a model is still a
404 rather than a silent fallback to another tier.

Why these sizes: decode is bandwidth-bound, so halving a model doubles its speed. The
1.2 B tier prefills at ~90 tok/s against 14 for the 7.5 B it replaced — the difference
between a 2 k-token tool prompt costing 6 s or 42 s. Accuracy is not lost because the
model is not asked to remember facts; it is asked to read the evidence in front of it.

---

## Request pipeline

1. **Hygiene** — tool results are capped (`ROUTER_TOOL_RESULT_MAX_CHARS`, raised to
   `ROUTER_RESEARCH_RESULT_CHARS` while an agent plan is active), truncated
   tool-call JSON in the history is closed, text-emitted calls are repaired.
2. **Agent plans** — before any model runs, a deterministic plan recognises two
   shapes the small models cannot drive:
   * **research** — a shopping/comparison instruction (*"find the best compact
     tumble dryers, class A-C, max 55 cm, send them to Telegram"*). The plan is a
     function of the prompt: category, numeric constraints, shops, brands, how many
     results. It emits **one batch of tool calls per turn** (Open WebUI executes
     every call before asking again), reads the pages, extracts price / depth /
     capacity / energy class with a regex (schema.org JSON-LD when a page exposes
     it), filters the candidates against the constraints, and then **composes the
     answer itself** — one line per product, the real URL, the real price — and
     sends it with `send_message` when the instruction asks for Telegram.
     Nothing is invented: a page without a readable price or depth is reported as
     incomplete, never completed. Measured with fixtures: 4–8 hops and 7–17 calls,
     the oversized model excluded, the Telegram message sent. Measured live on
     30 Nov 2026: the plan drives the loop and reads real pages (Unieuro specs in
     mm, Euronics, Amazon through Chromium). The off-domain results seen that day
     were not a missing index: the `websearch` MCP's DuckDuckGo lane answers 8/8
     relevant shop pages in ~2 s when it is allowed to run, but its 3 s pacing
     rule *threw* instead of sleeping, so the second search of any loop fell
     through to Bing's notepad spam, and nothing filtered it. Fixed there on the
     same day (wait the pace, relevance gate, no cache from the keyless tail);
     the loop and the index are now both right.
   * **image** — *"send me a picture of X"*: one shell hop fetches a free image
     (Wikipedia then Wikimedia Commons) into `/tmp/llm-img-*.jpg`, the next hop
     sends it with `send_photo` through `run_tool`, the answer confirms it.
   The browser is used only where the readable text is worthless (Amazon: 5 953
   chars of menus, no price — measured), at most
   `ROUTER_RESEARCH_BROWSER_PAGES` pages per run.
3. **Intent** — deterministic rules first, then embedding similarity against route
   prototypes. No model call. A schema in the request **does not** mean this turn
   needs a tool: Open WebUI attaches its MCP surface to every message, and before
   this rule the 1.2 B answered *"cosa sai fare?"* with a `web_search` for "things
   to do at home". Meta questions get a capability answer built from the tools
   actually connected; chit-chat, explanations and rewriting go to a text route
   with the schemas removed; Open WebUI's background jobs (`### Task:` + chat
   transcript: titles, tags, follow-ups) are forwarded untouched, with thinking
   off, and are never refused. A calendar question is answered before any model:
   the board clock is evidence (`router/clock.py`), not a fact to recall.
   Measured on the board, 7 Dec 2026, `Che giorno è oggi?` reached the chat tier
   and answered `2026-02-18`; the deterministic answer is the real date in it/en
   (0 ms), and a relative-time turn (`oggi`, `this week`) gets the date as one
   system line. The clock also answers the two questions that are machine state
   rather than world knowledge. The time of day: `Che ore sono?` reached the chat
   tier and answered `Ora sono le 14:32` in two runs out of two while the machine
   read 07:5x (8 Dec 2026), so it is now `Sono le 08:05 (UTC+01:00) di martedì 8
   dicembre 2026.` in 0 ms — narrow on purpose: a schedule verb (`A che ora
   chiude?`), a named place or an explicit zone keeps the normal route. And the
   distance to a date: `Quanti giorni mancano a Natale 2026?` used to be refused
   after 11.7 s because the strict-facts gate read `Natale` as an unsourced named
   entity; it is now calendar arithmetic (fixed-date holidays, an explicit date or
   a written year, next occurrence when the year is missing) in 0 ms, while a
   movable feast or an unknown target keeps its route. `ROUTER_CLOCK=0` removes
   all of it. A literal operation is the same kind of thing: `quanto fa 12 per
   12?` reached the fast tier, which read Italian *per* as division and answered
   `12 diviso 12 = 1` — and `27 per 3` -> 9 (board, 8 Dec 2026). When the message
   is nothing but the operation (a cue such as `quanto fa`, `calcola`, `what is`,
   or a word operator `per`, `diviso`, `più`, `meno`, plus digits) the router
   computes it in 0 ms and answers `12 × 12 = 144`; a bare `12/12`, a rate
   (`quanto fa 12 per 12 euro di sconto?`), a tool loop in flight or an image
   keeps its route: the recogniser is `router/calc.py:plain`, and `calccheck.py`
   pins both halves — what it answers and what it refuses.
4. **Tool surface** — if the turn really is a tool turn, the router keeps the
   most relevant `ROUTER_TOOLS_MAX` schemas plus any tool already used in the loop.
   31 MCP schemas are 7 640 prompt tokens on this board; dynamic retrieval is reported
   to improve call accuracy by 23–104 % (arXiv 2512.17052).
5. **Tool forcing** — for intents with exactly one right tool (weather, memory save,
   vector search, web search, read URL) the policy layer picks the tool, exposes it
   first with one neighbour, and calls at temperature 0. Measured on the 9-case
   battery: the 1.2 B model alone scored 6/9; with forcing it is 9/9. The client's
   own `tool_choice` outranks the guess: `{"type": "function", "function": …}` is
   honoured verbatim (and ignored only when it names a tool that is not in the
   surface), while `"none"` — or `{"type": "none"}` — drops the schemas before any
   of the tool machinery reads them and the turn is answered as text. Measured on
   the board, 8 Dec 2026: before, `tool_choice: "none"` plus a weather question
   returned `finish_reason: tool_calls` with a `get_weather` call (the router forced
   its own tool over the client's instruction; llama-server itself answers the same
   body with `<|tool_call_start|>[get_weather(city="Milano")]<|tool_call_end|>` in
   `content`, because it parses the field and ignores it); after, the same request
   is `assistant` + `finish_reason: stop` + prose in 8.7 s, `auto` still forces
   `get_weather` in 2.7 s, and an explicit `telegram_send_message` is the call
   emitted. `"required"` (also `"any"`, `{"type": "required"}`) is the opposite
   promise — the turn **is** a call — and llama-server ignores it too: measured on
   the board, 8 Dec 2026, a prose question with two schemas came back as prose in
   25 s and the client had nothing to run. The router now routes such a turn to
   `tools` whatever the intent, picks the tool itself (`force_tool`, else the
   first schema), and if the 1.2 B still answers in prose it retries once with the
   forced schema alone, a function-calling instruction and one user turn — the
   measured fix, 3/3 after 0/3 with a system nudge. Result on the same question:
   `tool_calls` + `get_weather({"city":"Paris"})`, 16.6 s.
6. **MCP meta-tools** — a client can expose ten flat tools plus `find_tool`/
   `run_tool` over a catalogue of 116. The 1.2 B cannot drive that indirection
   (measured 0/3 on each hop: it answers in prose with `tool_choice` forced), so the
   router drives it: it derives the capability from the question, **emits the
   `find_tool` call itself**, reads the returned schemas, asks the RAG model only for
   the JSON arguments (`{"expression": "128*2"}`, 2/2), validates them and **emits the
   `run_tool` call itself**. The tool runs on the MCP server the client owns — math is
   computed by SymPy there, never in this stack. `scripts/mcpcheck.py` is the client
   that proves the loop end to end.
7. **Call guard and file contract** — every tool call the model emits is checked
   against the schemas the client actually sent. A plausible invention (`research`,
   `calculator`, `telegram`) is remapped when its arguments fit the real tool; an
   unfixable name is dropped and the turn is re-issued with the forced schema. A
   `Tool "X" not found` reply is removed from the history instead of being
   summarised. Every path argument then goes through `router/files.py` (next
   section), and a file produced by one tool but invisible to the others is copied
   into `/tmp/llm-*` by a call emitted **before** the tool that needs it.
8. **Evidence ledger** — every `role: tool` message becomes numbered `[S1]…[Sn]` lines
   (URLs kept for the verifier, hidden from the model: it copied the footer into
   answers). The synthesis turn is rebuilt as *context + question* — the shape a RAG
   model was trained on — instead of forwarding the raw tool JSON. A structured
   result is flattened as `key: value`, numbers included, and a compact record
   whose lines are all shorter than the item floor becomes one item instead of
   none: measured on the board, 8 Dec 2026, `get_weather` returned
   `{"min_c": 4, "max_c": 13, …}`, the ledger came out empty and a correct answer
   was stamped `ratio=0.00 claims=0/2` with a user-visible caveat.
9. **Synthesis** — `tool` with thinking disabled, temperature 0.2, min 400 tokens,
   one citation per factual sentence. When the ledger holds a `calculation result`
   line, the prompt says that line *is* the requested quantity. That line is
   computed by `router/calc.py`, never by a model: a relation the evidence states
   in words (`il doppio`, `la metà`, `il triplo`, `N volte`, a percentage) becomes
   an expression directly, anything else is compiled by `chat` and validated — an
   operand that is not in the evidence, a bare result, an unsupported operator or
   two competing relations are all rejected, and the turn answers as before.
10. **Verification** — `router/grounding.py` splits the answer into claims and checks
   each one against the ledger: embedding similarity to its best evidence sentence
   (or to the whole ledger), every number present, most proper nouns present, and —
   on role claims (*"X è il corriere"*) — the role **and** the value in the same
   evidence line. A relation error alone triggers the rewrite; two or more failures
   leave an explicit *"⚠️ Verifica automatica"* caveat and `X-Verify: caveat`. The
   rewrite has to earn its place: it is kept only when the verifier supports at
   least as much of it as of the answer it replaces (`X-Verify: repaired`),
   otherwise the first answer stands and the caveat names what is unsupported
   (`repair-rejected`, measured on the board, 8 Dec 2026: one rewrite went
   3/5 → 4/5 and was kept, another went 4/6 → 3/6 after 32 s and was dropped).
   An answer with claims and no `[S#]` gets a deterministic source footer instead
   of a second 100-second regeneration (measured: a grounded 6/6 answer shipped
   with zero citations).
11. **Refusal** — a **factual** question about a named entity, with no tool surface
   and no evidence, is **refused** rather than answered from a model's memory. The
   wording is one RAG call (`ROUTER_REFUSAL_MODEL=1`, 7.3 s median measured 7 Dec
   2026); the guarantee is the guard around it. `refusal_usable` asks three things
   — it is a refusal, it adds no entity, it is in the question's language — and on
   rejection the fixed sentence keyed by the classifier's language goes out
   (`ROUTER_REFUSAL_MODEL=0` is that sentence in 0 ms). The language check is a
   predicate, not a hope: a 1.7B translated the first sentence and copied the
   second one from the English prompt — *"… non è stato verificato. You cannot
   verify it because no search results or documents were provided…"* — so an
   Italian user read two languages in one refusal, three runs out of three. A
   refusal dominated by the other language, or mixed by both, is replaced; a
   borrowed name, a URL or an unknown code is never judged. The code itself does
   not depend on the classifier being available: when it names nothing
   (`ROUTER_CLASSIFIER=0`, a timeout while another turn holds the model's only
   slot, or a failure the cache remembers) `policy.language_guess` reads the
   Italian function words deterministically, so an Italian question is still
   refused in Italian and a French one is not guessed as English. A label can
   also be present and wrong: the same day the classifier's first object said
   `"en"` for `Quanti giorni mancano a Natale 2026?` and then corrected itself in
   prose — a reply that is not one JSON object is no verdict, and three Italian
   function words override a contradictory code; and a bare name plus two Italian
   function words (*"Chi è Gerry Scotti?"*) outranks an `en` label when the text
   carries no English function word at all. The gate is
   narrow on purpose: an action (*"send me…"*), a
   meta question, a translation and a background task are never refused. A
   **definition is not a fact**: `policy.is_concept` answers what a thing *is*
   — *"che cosa è il DNS"*, *"what is a hash table"*, *"differenza tra TCP e
   UDP"*, *"come funziona X"* — from general knowledge, behind the same
   anti-invention note (no dates, names, figures or URLs it is not sure of). The
   rule is deterministic: a definition pattern *and* no proper name outside the
   first word of a sentence, where an all-caps 2–8 letter token is an acronym
   (DNS, HTTP, LLM) and a quoted work is an entity. Measured on the board, 8 Dec
   2026: before, *"Che cosa è il DNS?"* was refused while *"Cos'è il DNS?"* was
   answered, and *"Chi è Gerry Scotti?"* got an English refusal; after, DNS, hash
   table, LLM router, embedding and photosynthesis are answered accurately with
   no *"no documents"* hedge, and every named entity is still refused, in
   Italian. **The gate belongs to the question, not to the route.** Measured on
   the same board and day: *"Chi è il ministro dell'economia italiano?"* is six
   words with no capital letter in it, matched the `trivial` shortcut, landed on
   `fast` — where neither the note nor the refusal ran — and the chat model
   answered **«Giovanni Trebbiano»**, a person who does not exist. The gate now
   runs on every turn with no tools and no evidence, whatever tier it lands on,
   and only a *named or mutable entity* is refused: `policy.names_entity` wants
   a proper name, a role that changes with the news (*ministro, presidente, CEO,
   sindaco, prezzo, versione attuale*) or a year — so *"quanti giorni ha una
   settimana?"* is answered (7) while *"chi ha scritto la Divina Commedia?"* is
   not. Two further classes are **answered instead of refused**: a request for
   **advice** (`policy.is_advice` — *"quanto dovrei spendere per un regalo?"*,
   *"dove mi conviene andare in vacanza?"*, *"meglio fisso o variabile?"*, *"cosa
   le compro?"*), which has no source to cite and got the anti-hallucination
   sentence three times out of six; and a **short follow-up in a thread**
   (`policy.is_followup` — at most 12 words, no entity of its own, at least one
   earlier user turn, *"a che piano lavora?"*), whose referent is in the
   conversation: before, both turns after *"sto cercando un regalo per mia
   figlia"* were refused. Each intent gets exactly one frame, chosen by
   `closed_book_note`, a pure function the offline battery pins. A role the
   question asks for and no evidence states gets one deterministic closing line
   (*"Nei risultati non è indicato: corriere."*) — the verifier just proved the
   absence, so nothing is invented.
12. **Budget** — the last gate before the wire (`router/budget.py`). Whatever the
   client accumulated is fitted to the window of the model actually chosen:
   `min(ctx - max_tokens - 256, tier cap)`. The window says what *fits*, the cap
   says what is worth *waiting for* (7 Dec 2026): a 13 209-token prompt on
   `chat` fit the 16 384 window and spent **866 621 ms** in prefill (15.2 tok/s
   — the tri-hybrid cost per token rises with the context: 21.6 ms/token at
   2 247, 65.6 at 13 209), holding the model's only slot for fourteen minutes.
   `ROUTER_BUDGET_MAX_CHAT=4096`, `MAX_TOOL=4096` (schema room: up to 6
   schemas), `MAX_SYNTH=2048` on the synthesis turn; `vision` and `embedding`
   already run a window that equals their cap. A body
   the cap shortens is marked with a latency note, never silently.

   What those caps actually cost, measured on the board (7 Dec 2026, cold,
   `cache_prompt: false`): `chat` put **4 724** tokens on the wire and spent
   **131 s** in prefill (27.3 ms/token, two runs 131.1/131.7 s); `tool` put
   **10 096** tokens and spent **511 s** (50.5 ms/token, two runs 510.8/511.0);
   the then-`rag` tier put **6 460** and prefilled at 7.5-10 tok/s, i.e. **11-14 min**. The
   uncapped body was 13 209 tokens and 866 s. Two lessons: the cap is a
   3.5-chars/token *estimate*, and each model's tokenizer counts the same
   Italian text differently (LFM3 ~3.0 chars/token, Qwen3 ~2.2), so the wire
   count is not the target. The `tool` row is the next cap to
   recalibrate; they are not a claim that a capped turn is fast.

   That estimate error used to reach the client as a 400. On 7 Dec 2026 a
   44 157-char paste was classed as extraction, fitted to 3 703 tokens for
   `extract`'s 4 096 window, and reached llama.cpp as 4 592:
   `400 exceed_context_size_error`, the one thing the budget exists to prevent.
   A window-sized target has no room for the guess, so on the tiers where the
   window (not the cap) is the bound — `extract`, `vision`, `deep` — the router
   now counts the body with that model's own tokenizer and tightens the target
   by the measured ratio (`tokenizer_cap`; `budget.correct_target`). `chat`,
   `tool` and `rag` keep the estimate: their cap sits far below the window.
   The same paste now answers **200** with a real extraction, and the wire body
   is **3 366 tokens** against the 4 096 window (`timings.prompt_n`; 2 897 by
   the estimator after `15 239` counted on the 12 638-token guess — 1.206x).
   Latency, four cache-miss runs (fresh nonce each): 39.4, 50.0, 61.1, 62.2 s —
   median **55.6 s**, worst **62.2 s**. One caveat that is a different limit:
   the `extract` tier allows 256 output tokens, so a JSON answer that wants
   more is cut mid-object and does not parse (one of four runs here); the
   prompt fit is not involved.

   Fitting must never cost the question. A `response_format` request gets the
   router's JSON instruction appended as a second user message, and the ladder
   read that as "an earlier turn": it dropped the 44 157-char paste and kept the
   instruction, so the 350M answered about the note (measured 7 Dec 2026, 108
   tokens on the wire). Two adjacent user messages are now one turn — the
   fallback is truncating the paste with a marker, tail kept, instruction
   intact — and the last-resort step asks the current fit state instead of the
   flag from before the cuts, so a note only appears when a turn was really
   dropped.

   Older tool results are excerpted to 400 chars, then
   the oldest *exchanges* (one assistant reply plus the tool replies that answer
   it) are replaced by a single system note, then the newest results, then the
   question itself — each step marked in the text, never silent, and an
   assistant `tool_calls` message never leaves without its replies (llama.cpp
   re-parses the history on every request, so an orphan reply is a permanent 400).
   One log line per compaction: `[budget] 16100 -> 3760 tok (target 3776)`.

   This is the answer to a real failure (30 Nov 2026): a daily Open WebUI
   automation on `cheap/auto` sent 12 499 tokens against an 8 192 window after
   seven raw `web_url_read` dumps, and the proxy in front of the board answered
   `HTTP 413 prompt_too_large` before this router saw the request. Two changes
   since: the `chat`, `tool` and `rag` tiers run **`--ctx-size 16384`** (KV cost of
   a tri-hybrid backbone: ~+0.2 GB, and zero on a short prompt — prefill follows
   the tokens sent, not `n_ctx`), and the router compacts to a target well inside
   it, so the window is the door and the budget is the policy. `rag` joined them
   on 1 Dec 2026 when it also became the reasoning tier: it is the model a long
   chat reaches, so it must not be the one with half the window.

   The same rule applies to the router's **own** calls: `embed()` fits every text
   to the embedding model's window before the wire, and checks that fit with
   llama.cpp's tokenizer (the `/tokenize` route already exposed for the proxy
   clamp) because the char estimate is a guess — 13 440 chars of Italian are
   **4 294** tokens, not 3 840. The selector clips its question to 4 000 chars
   before embedding it: the 10-schema batch it scores against already costs
   17-18 s of CPU prefill on this board, and a full-window question costs over a
   minute — the window is the door, not the budget. On 2 Dec 2026 an Open WebUI
   turn (10 tool schemas, one long user message) sent a single 11 502-token input
   against a 4 096-token window, llama.cpp answered
   `400 exceed_context_size_error`, the exception escaped `do_POST` and the client
   got a closed socket — four times in a minute. The verifier's evidence items go
   through the same fit. A selection whose embedding fails is ranked by word
   overlap instead of taking the request down: measuring may fail, the request may
   not.

   The route the router **exposes** obeys the same rule. `POST /v1/embeddings`
   used to forward whatever the client sent, so on 4 Dec 2026 a single
   24 002-token passage reached llama.cpp and came back
   `400 exceed_context_size_error` in 0.18 s against a 4 096-token window — every
   body was fitted except the one a client's own text enters. `fit_embedding_input()`
   fits each element of the OpenAI `input` shape (a string, an array of strings, a
   token-id array, an array of token arrays) and marks the cut. The bound is per
   element, not per batch: llama.cpp applies `n_ctx` to each input sequence
   (measured: 1 500 inputs, 4 500 tokens, 200 OK), so a large batch of short texts
   is untouched. Fitting is a rescue, not a batch size — a full-window embedding
   costs 249 s on this board (median of three), so clients still chunk (Open WebUI
   already does).

   `dimensions` is **honoured, not dropped**: measured on the board, 8 Dec 2026,
   `{"input": "ciao", "dimensions": 8}` came back with a 1024-float vector because
   llama.cpp ignores the field and the router forwarded the body untouched — a
   client that sized an index column or a DB vector on 8 got 128× the width it
   asked for, silently. Qwen3-Embedding-0.6B is trained for Matryoshka
   representation learning, so `shape_embeddings()` answers the leading prefix,
   renormalised to unit length (a prefix that is already unit length is returned
   unchanged), and re-encodes it when `encoding_format: base64` was asked for.
   No `dimensions`, or the model's own 1024, returns the upstream bytes verbatim.
   A width larger than the model produces is a 400 (`invalid_request_error`)
   before a byte goes out — never a padded or silently resized vector. The
   model's `supported_parameters` now lists `input`, `encoding_format`,
   `dimensions`.

   `n` is **drawn, not rejected**. Measured on the board, 8 Dec 2026, a
   `{"n": 2}` chat request answered
   `400 Field 'n': Value must be between 1 <= value <= 1, but got 2` — the tier
   runs one llama-server slot (`--parallel 1`), so llama.cpp cannot fill more
   than one choice in a body. OpenAI's `n` is legal, and best-of is a normal
   thing to ask; the router now runs the whole pipeline once per choice (same
   route, same budget, same verification), merges the bodies with the choices
   re-indexed and the usage summed, and emits one reply — JSON, or one SSE
   stream that carries every choice under its own `index` and a single
   `[DONE]`. Measured on the candidate: `n: 2` on the assistant route took
   3.2 s, two distinct answers, indices `[0, 1]`, usage 270 tokens for the
   pair; `n: 2` with a forced `get_weather` returned two `tool_calls` choices;
   streamed, both choices arrived with their finish reasons. A choice is a full
   generation on a 2-core CPU, so `n` is bounded by `ROUTER_MAX_CHOICES` (4) and
   the work is sequential by necessity — the router never pretends its slot is
   parallel. `n: 0`, `n: "2"` and `n: true` are a 400 before a model is touched.

   A body the router **cannot read** is a 400, not a dead socket. On 8 Dec 2026
   `"messages": "ciao"`, `"tools": "x"` and `POST /v1/embeddings []` each raised
   where the routing code called `.get` on a string and the client got a closed
   connection with no status at all. `body_shape_error()` runs before any routing
   work, on both the chat and the embedding surface: messages required, an array,
   non-empty, every element an object with a known role, content present for every
   non-assistant role, `tools` an array when present — the checks OpenAI makes,
   answered in the OpenAI error shape (`invalid_request_error`, the message naming
   the offending element). Vision content parts, an assistant turn with `tool_calls`
   and a null content, and the legacy `/v1/completions` prompt shape all stay
   legal; anything else the upstream validates (a numeric `content`, a string
   `max_tokens`) still gets llama-server's own 400, forwarded verbatim.

   An image is decoded for the formats the vision runtime knows in-process —
   PNG, JPEG, BMP, GIF, TGA, PSD, PNM, HDR — and everything else (WebP, AVIF,
   HEIC, TIFF) is handed to an `ffmpeg`/`ffprobe` subprocess, which `install.sh`
   provisions. Measured on the board, 9 Dec 2026: the same 8×8 PNG answered 200
   in 4.5 s while a 30 KB WebP answered 400 in 11 ms (`Failed to load image or
   audio file`) because `ffprobe` was not on `PATH`; with ffmpeg 7.1.6 the WebP
   answered 200 in 5.0 s (median of 3, worst 14.5 s on the first call, decode
   plus cold prefill) with the right description of the picture, and PNG latency
   did not move. A decode that still fails — a corrupt upload, a codec no build
   knows — is answered as `invalid_image_error` with the format named and what
   to send instead, not as the runtime's sentence about audio.

### Shared files

Clients and MCP servers run in different containers. Only three host trees are
bind-mounted at the same path everywhere: **`/tmp`** (rw for open-terminal,
playwright, chrome-devtools, telegram-notify, local-image-reader and Open WebUI),
**`/opt/projects`** and **`/opt/docker/compose`**. Everything else is a name that
exists in one container only.

`router/files.py` makes the difference invisible:

| written by the client | the path every MCP server can open |
|---|---|
| `/app/backend/data/uploads/<id>_<name>` | `/tmp/openwebui-uploads/<id>_<name>` |
| `/app/backend/data/<x>` | `/opt/docker/compose/openwebui/data/<x>` |
| `../../tmp/page-….yml#L1` (playwright artifact) | `/tmp/page-….yml` |
| anything else private (`/home/user/…`) | `/tmp/llm-<hash>-<name>` (one `cp` first) |

Measured: `read_image` on the Open WebUI container path answers
`Error: File not found`; the same bytes under `/tmp/openwebui-uploads/` are read
correctly. `scripts/filecheck.py` is the battery.

An upstream error is a JSON error even on a stream: `stream: true` with a
parameter llama-server refuses (`n: 2`) used to be re-emitted through
`_sse_bytes`, which found no `choices` and sent `data: [DONE]` alone — HTTP 400
and no message (measured 8 Dec 2026). `_forward` now returns any upstream status
>= 400 as `application/json` with that status before any SSE conversion, the way
OpenAI answers an error; `scripts/wirecheck.py` pins the last-resort event too,
so a non-completion body can never become an empty stream again.

Response headers: `X-Route`, `X-Route-Model`, `X-Route-By`, `X-Route-Ms`,
`X-Route-Budget`, `X-Verify`, `X-Verify-Ratio`, `X-Verify-Claims`.
`X-Route-Model` and every response body / SSE event report the public model id
(`auto`, or `embedding-model` for `/v1/embeddings`); the internal tier llama-swap
ran stays in the router's journal. `X-Route` names the routing decision (`fast`,
`tools`, `synth`, ...) or `client` when the request pinned an id — it never
carries a model id. No header value is copied from the request unfiltered: CR/LF
and non-ASCII bytes are replaced, so a crafted model id cannot add a header.

Streaming is preserved end to end. The synthesis turn is buffered so it can be
verified, then re-emitted as SSE if the client asked for a stream (one delta per
line — the client still renders progressively, it just starts after verification).
The re-emitted stream carries the model's real `finish_reason` (a `length` cut is
not reported as `stop`) and, when the client set `stream_options.include_usage`,
the final usage chunk. `scripts/wirecheck.py` pins that contract offline.

`response_format` is a router contract, not an upstream one: llama.cpp accepts the
field and ignores it (measured through Open WebUI, 6 Dec 2026 — a fenced object,
then "**Rationale:**" prose, `finish_reason: length`). For a `json_object` or
`json_schema` request the answer is buffered, the JSON value is extracted from
whatever wrapper the model used, one cold rewrite runs when there is no value,
and a failure is labelled `X-Json: invalid` instead of being sent as if it were
JSON. `json_schema` is checked on validity plus its top-level `required` list
(the router is stdlib-only). `scripts/jsoncheck.py` pins it offline.

There is no extractor tier any more. A short "json con le chiavi …" is a JSON
**output format**, not an extraction; measured on the board, 7 Dec 2026, the then
350M extractor (after a 30 s cold load) answered
`{"lingua": "Italiano", "periodo": "Renaissance", …}` and never produced the asked
keys, while `chat` returned `{"capitale": "Roma", "paese": "Italia"}` in 9.6 s. JSON
is now a contract the router enforces on the answer (`X-Json`), not a model to keep
warm.

The tool surface follows intent, not availability: Open WebUI attaches its MCP
schemas to every message, so the router drops them for prompts answered from the
text itself — counting, arithmetic whose operands are given, reformatting,
chit-chat, capability questions, title/tag jobs. Anything that points outside the
prompt (a named entity, a price, a URL, a file, "today") keeps them.
`scripts/policycheck.py` pins both directions.

---

## Quick start

```bash
git clone https://github.com/blastbeng/cheap-llm-stack
cd cheap-llm-stack

sudo ./install.sh                # deps, llama.cpp build, models (~5 GB), units
sudo systemctl enable --now llama-swap llm-router
sudo systemctl enable --now llama-swap-update.timer   # weekly llama.cpp rebuild

./healthcheck.sh                 # models, services, memory, vision probe
./healthcheck.sh --tools         # + the 9-case tool-calling battery
```

`install.sh` flags: `--skip-build`, `--skip-models`, `--no-apt`, `--tune`,
`--prune-models`, `--dry-run`. Models download from Hugging Face and resume.
`install.sh` also installs `ffmpeg`: the image surface needs it for every still
format the runtime does not decode in-process (WebP, AVIF, HEIC), and without it
those uploads answer 400 while PNG/JPEG keep working.

Ports: router `:10000`, llama-swap `:10001`, llama-server children `10101+`.

---

## API

Any OpenAI client works. `model: auto` (or `router` / `orchestrator` as magic ids) means "let the
router decide"; a concrete id is forwarded verbatim.

```bash
curl -s http://127.0.0.1:10000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"auto",
       "messages":[{"role":"user","content":"Che tempo fa a Milano domani?"}],
       "tools":[…]}'
```

Endpoints: `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/embeddings`,
`GET /v1/models`, `/health`, `/stats`, plus passthrough `/props`, `/slots`, `/metrics`.

`GET /health` reports the route map, budgets, grounding/verification flags,
`context_length` and whether the embedding prototypes are ready.

---

## Configuration

Everything is an environment variable on `llm-router.service` (defaults in
`router/llm_router.py`):

| variable | default | meaning |
|---|---|---|
| `ROUTER_GROUNDING` | `1` | build and inject the `[S#]` ledger |
| `ROUTER_VERIFY` | `1` | verify claims before the client sees them |
| `ROUTER_VERIFY_MIN` | `0.55` | min similarity claim↔evidence |
| `ROUTER_VERIFY_MIN_RATIO` | `0.9` | supported share to pass unchanged |
| `ROUTER_VERIFY_REPAIR` | `1` | one bounded rewrite when ≥2 claims fail |
| `ROUTER_STRICT_FACTS` | `1` | deterministic refusal for named entities without evidence |
| `ROUTER_REFUSAL_MODEL` | `1` | let the RAG model word the refusal (guarded; `0` = the fixed sentence) |
| `ROUTER_CLOCK` | `1` | deterministic date answer + date context (`0` = model memory only) |
| `ROUTER_TZ` | local | IANA zone for "today"; the UTC offset is always reported |
| `ROUTER_TOOLS_DYNAMIC` | `1` | trim the tool surface to the relevant schemas |
| `ROUTER_TOOLS_MAX` | `4` | schemas kept per request |
| `ROUTER_MAX_QUERY_CHARS` | `4000` | selector's working budget for the question (marked cut) |
| `ROUTER_TOOL_FORCE` | `1` | policy picks the tool for single-intent requests |
| `ROUTER_METATOOLS` | `1` | drive `find_tool`/`run_tool` from the router |
| `ROUTER_QUERY_EXPAND` | `1` | for a "quale/il miglior X" question the router has the tool tier write an Italian and an English query and runs both searches itself (12-15 s, replaces the model's own 24 s tool turn) |
| `ROUTER_EXPAND_TIMEOUT` | `25` | seconds the expansion may take before the turn falls back to the model's own tool call |
| `ROUTER_PAGE_EXCERPT_CHARS` | `2500` | characters of a read page that reach the prompt, chosen heading-first then by word overlap; a page that never mentions the brands the search named gets one second page |
| `ROUTER_READ_RESULT_MAX_CHARS` | `40000` | cap for a reader reply in the request (a page is the payload, a search hit is a pointer at 1500) |
| `ROUTER_META_ARGS_MODEL` | `rag` | model that compiles the tool arguments |
| `ROUTER_CALL_GUARD` | `1` | validate/remap/drop names the client cannot execute |
| `ROUTER_AGENT` | `1` | deterministic research/image plans (router emits the calls) |
| `ROUTER_RESEARCH_MAX_HOPS` | `14` | tool batches before the plan answers |
| `ROUTER_RESEARCH_MAX_READS` | `9` | pages read per research run |
| `ROUTER_RESEARCH_BROWSER_PAGES` | `6` | navigations through Chromium (JS shops) |
| `ROUTER_RESEARCH_RESULT_CHARS` | `9000` | tool-result cap while a plan is active |
| `ROUTER_SYNTH_AFTER` | `2` | tool results before the turn becomes synthesis |
| `ROUTER_SYNTH_TEMPERATURE` | `0.2` | synthesis sampling |
| `ROUTER_TOOL_RESULT_MAX_CHARS` | `1500` | cap per tool result |
| `ROUTER_TOOL_LOOP_MAX_RESULTS` | `10` | loop guard |
| `ROUTER_CONTEXT_LENGTH` | `16384` | advertised window (`chat`/`tool`/`rag`; `ROUTER_CTX_*` per tier, `vision` 6144) |
| `ROUTER_BUDGET` | `1` | deterministic prompt budget before the wire |
| `ROUTER_BUDGET_RESERVE` | `1024` | output room reserved (client `max_tokens` wins, capped at ctx/3) |
| `ROUTER_BUDGET_SAFETY` | `256` | chat-template overhead |
| `ROUTER_BUDGET_SHRINK_CHARS` | `400` | excerpt size for a tool result the budget cuts |
| `ROUTER_BUDGET_MAX_TOKENS` | `4096` | latency cap on the prompt, per tier (`ROUTER_BUDGET_MAX_*`; `tool` 4096 inside a 16384 window; 0 = window only) |
| `ROUTER_BUDGET_FAST` | `16` | thinking budget on the `fast` route (chitchat, trivial, translate-short) |
| `ROUTER_BUDGET_CHITCHAT` | `0` | thinking budget for a social turn, keyed by the routing reason |
| `ROUTER_BUDGET_LOW_COMPLEXITY` | `32` | thinking budget on `reason` when the classifier graded the job `low` |
| `ROUTER_TIGHT_CAP_BUDGET` | `8` | smallest thought when the client's `max_tokens` cannot hold the route budget plus a one-liner |
| `ROUTER_BUDGET_DEFAULT` | `96` | budget any route without an entry gets, so none is unlimited |
| `ROUTER_BUDGET_EXTRACT` | `0` | thinking budget for the 350M field copier |
| `ROUTER_ANSWER_MAX_TOKENS` | `768` | answer ceiling on `assistant` when the client sends none (a missing cap is llama.cpp `-1`, i.e. generate to the context) |
| `ROUTER_FAST_MAX_TOKENS` | `192` | answer ceiling on `fast` (chitchat, trivia, short translation) |
| `ROUTER_EXTRACT_MAX_TOKENS` | `256` | answer ceiling on the 350M field copier |

Per-model knobs live in `config.yaml`. `ROUTER_DEBUG_BODY=1` logs the exact JSON sent
upstream (off by default: bodies carry user text).

---

## Measured performance

Board: Orange Pi Zero 3W, kernel 6.18, llama.cpp 1.1.0 (`-fa on`, KV `q8_0`,
`--parallel 1`, `--cache-ram 1024`). Effective bandwidth ~16 GB/s.

| workload | route | result | latency |
|---|---|---|---|
| tool calling, 9-case battery | `tools` | **9/9** (one argument warning: collection name typo) | 11-18 s/case |
| MCP end to end, 4-case battery | `tools`->`synth` | **4/4** (`find_tool`->`run_tool`->answer, incl. 128x2 via SymPy) | 25-60 s/case |
| grounded answers, 7-case battery | `synth` | **7/7** | 8-39 s/call, **24 s** average |
| worst grounded case (`synthweb`, live web ledger) | `synth` | 3 evidence lines, 8-10 claims | 120-264 s (was 320 s before the targeted rewrite) |
| named entity, no tools | `assistant` | refusal in the question's language | 7-13 s |
| named entity, tools attached | `tools` | a call, or the same refusal | 4-13 s |
| capability question | `assistant` | answer built from the connected surface | **0 ms** |
| calendar question | `assistant` | the board date in it/en | **0 ms** |
| research plan (fixtures) | `agent` | 4-8 hops, constraints respected, Telegram sent | instant (no model) |
| general question | `assistant` | correct, cited-less | 4-10 s |
| image + OCR | `vision` | on demand | seconds after load |
| resident set | — | **9.5 GB RSS** (2.49 chat + 5.61 tool + 1.36 embedding), 42 MB swap | — |

Full 9-case tool battery: `telegram`, `web`, `mem`, `vec`, `wx`, `multi`, `none`,
`synth`, `synthweb`. The 7-case grounded battery is `gs-grounded`, `gap`,
`conflict`, `middle`, `multihop`, `verbatim`, `length`: **7/7** on 8 Dec 2026, on
two runs. `multihop` (128 × 2 over two snippets) was the last red one and it was
never a language problem: every model of this size reads both snippets and quotes
both. `router/calc.py` computes the quantity from the stated relation and puts it
in the ledger as `calculation result: 256`, so the answer turn reports a number it
has a record for — 15 s and a repair turn before, 3.5 s and no repair after.

Cold load with the page cache warm: 4–10 s per model. From a cold microSD: 20–90 s.

The warm loop is what keeps the resident set resident: `ttl: 0` only promises a
model is not *evicted*, not that it is loaded after a `systemctl restart
llama-swap` (which evicts all of them). It probes each core tier in order —
the embedder first — and the probe has to reach the wire: the warm text is
memoised in the router's embedding cache, and the cached path once answered the
warm-up with the server still unloaded (`warm embedding-model in 0.0s`, the
first real embedding paying 4.95 s). Measured on the board, 8 Dec 2026, after a
restart: `warm embedding-model in 2.3s`, `/running` listing all five core tiers
before the first user request, first embedding 0.099 s.

A dependency that fails is a measurement that failed, not a request that failed:
a timed-out embedder ranks the tool surface lexically (`select_tools`), and the
verifier reports `X-Verify: unavailable` instead of scoring an answer it could
not read. A request that still fails inside the router answers 504 (a
dependency timed out) or 500 with the traceback in the journal — never a socket
closed in silence, which is what `http.server` does with an exception on its
own.

The embedder is one lane, and a client can hold it. Measured on the board,
8 Dec 2026: llama-server serialises embedding requests even with `--parallel 2`
(three 2-token inputs sent during one 3 200-token input all returned after
258 s), so the router cannot buy a second lane with a flag — and a second
resident copy costs ~750 MB, which the 16 k core set plus `vision` does not
have to spare. Backpressure is llama-swap's to choose, and in one day it chose
both ways: HTTP 429 `concurrency_limit` in 193 µs at 14:24, and at 17:55 a
second request queued behind the first (a 5 940-char embedding, 48.5 s) with
the late client still waiting when it gave up at 20 s. The router therefore
retries a busy lane twice (0.3 s, 0.9 s) before falling back, and bounds each
measurement by what the lane has measured (`~535 chars/s` for short texts,
12–90 s) instead of a flat 60 s — the window's end is slower than its start:
2 942 tokens took 150 s, the quadratic attention of a full window. A queued
request that gives up is not left behind either: the client watchdog closes its
upstream connection and llama-swap drops the work (board, 17:55:47 and
17:56:07, two probes gone, the running embedding still answered 200).
`healthcheck.sh` reports such a lane as `[busy]`, not `[FAIL]`: on a timeout it
asks llama-swap for the embedder's address and reads its slot state, so a
rate-limited or queued embedder is evidence it works.

A client that hangs up does not keep a slot busy. A non-streaming answer gets
its response headers only once the whole generation exists (measured on the
board, 8 Dec 2026: 300 tokens and `time_starttransfer` still 0 after 60 s), so
the long wait is the one *before* the headers, inside `http.client`; a
disconnect used to be noticed only by the write after the model had finished,
and three abandoned turns sat in `getresponse()` with their client sockets in
`CLOSE-WAIT`. The router now starts its client watchdog before the request
leaves and shuts the upstream down on the FIN, whether the turn is waiting for
the headers, reading the body or relaying the stream — measured: noticed in
1.1 s, slot `is_processing: false` right after, one log line, no status.

---

## Vision: one model for text and images (measured, not adopted)

Qwen3.5-4B ships a vision tower, so the obvious move is to drop the separate VLM
and serve images from the model that is already resident: `--mmproj
mmproj-Qwen3.5-4B-Q8_0.gguf` (366 MB, from `ggml-org/Qwen3.5-4B-GGUF`) next to
`tool`, ~1 GB of RAM freed by deleting LFM3-VL, and no swap of `chat` when a
screenshot arrives.

Measured 10 Dec 2026 on the same 640x260 invoice image, same prompt, both models
transcribing all three lines exactly (invoice number, total, due date):

| | transcript | wall clock |
|---|---|---|
| LFM3-VL-2B (on demand) | exact | **45.5 s** |
| Qwen3.5-4B + mmproj | exact | **212.3 s** |

Identical quality, 4.7x the latency, for ~1 GB. Not adopted: vision here is a
screenshot-and-read path, and three and a half minutes per image is worse than
the memory it saves. The mmproj is documented, not shipped - a future build with
a faster decoder (or a use case where an image answer must come from the same
model that read the ledger) would reopen it.

## Distillation (measured twice, rejected twice)

`scripts/distill_gen.py` + `training/train_qlora.py` + `training/merge_lora.py`
are the pipeline that turns a bigger teacher into a fine-tune of the 4B. Tool
calls are templated so their labels are exact, prose comes from the teacher and
must pass a mechanical check (a citation, no figure absent from its own
evidence), the no-call family is written down rather than asked, and the
held-out split is by scenario family so a paraphrase cannot leak an answer.

Three runs, gated exactly like the shipped model:

| | bakeoff v1 | toolcheck | grounded | p50 tool | tok/s |
|---|---|---|---|---|---|
| published 4B | 32/37 | 9/9 | 7/7 | 15.8 s | 2.15 |
| FT v1, 187 ex, 1e-4 x3, merged with PEFT | 32/37 direct, 31/37 via router | 8/9 | 6/7 | 33.1 s | 1.62 |
| FT v2, 200 ex, rebalanced | 29/37 | — | — | — | — |
| FT v3b, 140 ex, 5e-5 x2, tensor merge + MTP | **33/37** | 8/9 | 9/10 | 15.0 s | 2.25 |
| FT v4, 260 ex, teacher = local 35B-A3B, MTP | 29/37 | — | — | 10.8 s | 2.26 |

None shipped. v1 and v2 lost instruction-following (a tool call on "come posso
migliorare il mio sonno?", English on the multihop case). v3b is the first one
that beats the shipped model on the golden set, and it is still not enough: the
gain is one case inside a 37-case set, the same two behaviours regress, MTP
acceptance collapses from 86-90 % to 43 % because the draft head never saw the
shifted distribution, and one toolcheck case died with `proxy error: EOF` — a
llama-server crash under `draft-mtp` on that model. A candidate that crashes once
in nine cases does not earn a route.

What would change the verdict: a teacher with real quota (Groq TPD, Cloudflare
neurons and Gemini RPD were all exhausted mid-run; `openrouter/free` throttled to
~1.3 answers/minute), a set an order of magnitude larger than 140 rows, and
either the MTP head trained alongside the adapter or MTP dropped from the
candidate's command line so the comparison is not confounded by a broken draft.

## Test batteries

```bash
scripts/toolcheck.py                     # 9 cases through the router
scripts/toolcheck.py --quick             # tg, wx, none
scripts/toolcheck.py --url http://127.0.0.1:10001 --model tool   # one tier directly
scripts/factcheck.py                     # closed-book + surface + grounded
scripts/factcheck.py --condition grounded
scripts/factcheck.py --only gap,multihop
scripts/mcpcheck.py --token "$MCP_GATEWAY_AUTH_TOKEN"   # the whole MCP loop
scripts/researchcheck.py --url http://127.0.0.1:10999   # agent plans (no model needed)
scripts/filecheck.py                                    # shared-filesystem contract
scripts/guardcheck.py                                   # refusal guard (offline, no model)
scripts/wirecheck.py                                    # SSE finish/usage contract (offline)
scripts/jsoncheck.py                                    # response_format contract (offline)
scripts/policycheck.py                                  # tool-surface intent gate (offline)
scripts/clockcheck.py                                   # calendar answers (offline, frozen clock)
scripts/calccheck.py                                    # arithmetic: evidence + literal (offline)
benchmark.sh --all
```

All three talk plain OpenAI. `factcheck.py` scores exact facts and refuses to
score a missing detail as correct; `toolcheck.py` checks the emitted call, its
arguments and the negative case; `mcpcheck.py` is a real MCP client — it lists the
tools from the proxy, executes every call the router returns (`find_tool`,
`run_tool`, `web_search`) and feeds the results back, so it grades the loop that a
single-turn battery cannot (capability discovery, argument compilation, the final
answer). `researchcheck.py` drives the real router while *it* executes the tool
calls from fixtures: the research loop, the image chain, the capability answer,
the background-task passthrough and the refusal gate are all graded offline, with
no internet and no llama.cpp. `filecheck.py` pins the path mapping and the
staging rule. `guardcheck.py` needs nothing at all: it pins the two predicates
that decide what a refusal says and the language of every sentence the pipeline
writes itself — the fixed fallback, the denial of an unstated role, the repair note,
and the model-written refusal (a bilingual answer is replaced by the sentence in the
question's language, and the language survives a silent classifier or a polluted,
self-contradicting verdict) — so a guard regression fails in a second instead of
after a three-minute board run. `clockcheck.py` freezes the calendar and pins the
date answer, the requested `YYYY-MM-DD` form, the year/leap-day boundaries and the
relative-time gate; it is the only battery that can fail on a wrong weekday.
`wirecheck.py` is offline too: it pushes buffered payloads through `_sse_bytes` and
asserts that the real `finish_reason`, the usage chunk (only when requested) and
`[DONE]` survive the re-emission. `jsoncheck.py` and `policycheck.py` are the same
kind of offline gate for the two router contracts that a small model breaks by
default: the JSON value a `response_format` request asked for, and the decision
not to offer a tool surface to a prompt the text already answers.

---

## Operations

- `healthcheck.sh` — liveness of both services, model lists, embedding dims, two
  vision probes (PNG decoded in-process, WebP through the ffmpeg fallback), memory,
  temperature, OS tuning, routing-group invariants, earlyoom.
- `update-llama.cpp.sh` + `llama-swap-update.timer` — weekly rebuild, backup, warm-up
  and a tool-battery gate before the new build is kept.
- **early OOM protection** — `systemd/earlyoom.default`, installed by `install.sh`.
  This kernel (6.6.98-vendor) has no `CONFIG_PSI` (`/proc/pressure` is absent), so
  `systemd-oomd` cannot be used: PSI is its only input. earlyoom reads
  `MemAvailable` and `SwapFree` and kills the largest process (`--prefer
  llama-server`, `--avoid` systemd/sshd/llama-swap/router) when **both** fall below
  8 %, escalating to SIGKILL at 6 %. A model is stateless and llama-swap reloads it
  on the next request, so the worst case is one cold load, not a dead board.
  Measured 6 Dec 2026 with a hog pinned at `oom_score_adj=1000`: earlyoom killed the
  hog at the threshold and SSH and all four core models stayed up.
- `webcheck.py` — the web answer chain (expansion, second hop, excerpt, follow-up) and
  its negative case; needs `MCP_GATEWAY_AUTH_TOKEN`.
- `benchmark.sh` — llama-bench for every model, plus end-to-end and embedding latency.
- Logs: `journalctl -u llm-router -u llama-swap -f`.
- `--prune-models` deletes GGUFs that are not part of the stack.

---

## Web answers: the chain the router drives

A question that needs the web is not left to the model. Each step is deterministic and
exists because the previous one failed on a real question (all measured 10 Dec 2026,
Open WebUI `cheap/auto`):

1. **A selection question is a web question** even without the word *cerca*:
   `force_tool` knows "quale/il miglior X", "sul mercato", "conviene comprare".
   Without it the same question searched on one run and answered in prose - i.e. with a
   refusal - on the next.
2. **Two queries, one Italian and one English.** The Italian result list is affiliate
   prose that names six no-name models; the English one names the products that
   actually exist. The tool tier writes both in 12-15 s and the router emits the
   searches itself, which also removes the model's 24 s tool turn
   (`ROUTER_QUERY_EXPAND`, `ROUTER_EXPAND_TIMEOUT`).
3. **The page is read by the router**, never by the model: one hop, no loops, never a
   search engine's own result page. The reader is asked for the whole article
   (`ROUTER_READ_RESULT_MAX_CHARS`) because a guide puts its products at character
   39 000.
4. **The prompt gets the part that answers**, not the article: headings first (a guide
   names its products in them), then the paragraphs that share words with the question
   (`ROUTER_PAGE_EXCERPT_CHARS`). A page that never mentions the brands the search
   named is the wrong page: one second candidate, never three.
5. **The ledger prefers the newest reply** and always keeps the line with the most
   product names; marketplace listings are dropped (a title is not a source), and the
   note lists the product names the evidence repeats, because the 4B hedges with
   *"il contesto non elenca i nomi"* when the names are not in front of it.
6. **A follow-up that names something new searches again** instead of answering from
   the old ledger: *"So che esiste un Huawei che lo fa"* must not be met with
   *"il contesto non menziona un Huawei"*.

The battery for this chain is `scripts/webcheck.py` (needs `MCP_GATEWAY_AUTH_TOKEN`):
`--only selection`, `followup`, `fact`, `no-tool`. `no-tool` is the negative case: a
definition must reach the model without touching the web.

---

## Limitations (measured, not hypothetical)

- **Role relations are checked by a lexicon and a judge, not by a trained NLI
  model.** The verifier requires the role (*corriere*, *fornitore*, *produttore*…)
  and the value in the same evidence line, and otherwise appends a deterministic
  *"not stated"* line; the `gap` case went from a confident wrong name to a correct
  denial. When the lexicon *does* find role and name together — a compact record that
  carries both, so the binding could still be wrong — the 4B answers one closed
  question about that sentence (`ROUTER_VERIFY_JUDGE=1`, ~4 s, no extra RAM). The
  candidate that was supposed to do this without a model was an ONNX
  mDeBERTa-v3-xnli sidecar: `scripts/nlicheck.py` scores it 28/31 on the Italian set
  but it calls **both** role-swap pairs entailment (P=0.915 on
  *"il corriere del contratto 99 è ACME"*), i.e. it accepts exactly the fabrication
  it was added to catch, for 750 MB of RSS. The sidecar stays installed and
  disabled, and `nli_cases.json` is the bar any future candidate — a better NLI
  model, a reranker used as a judge — has to pass, critical pairs included.
  A relation expressed with a synonym outside the lexicon still depends on the
  judge reading it correctly.
- **A compact record needs the label check.** A one-line record ("Ordine 7TK-4199 …
  Lotto: B-3. Voci: 4.") embeds as one opaque blob: measured 9 Dec 2026, three exact
  strings scored 1/3 supported and a correct answer carried *"2 di 3 frasi non sono
  confermate"*. A number is therefore also supported when it is in the ledger **and**
  one of the claim's own field words sits within 48 characters of it — an invented
  figure is still absent from the ledger, so the rescue cannot launder a fabrication.
- **Arithmetic is computed, but only what the evidence proves.** `128 × 2 = 256` is
  never computed by a model: an explicit calculation goes to `math_eval` on the MCP
  server, and a quantity the evidence states as a relation is evaluated by
  `router/calc.py` and enters the ledger as a record. The grammar is a closed
  whitelist, an operand must appear in the evidence (or be a plain multiplier), and
  the router abstains when two records state a relation — which is a reading, not
  arithmetic. A chain spread over three sentences that no relation word names still
  depends on the model's own reading.
- **No NPU.** The A733 has a 3 TOPS NPU, but there is no driver in this kernel
  (`dmesg` is silent) and the mainline work covers the GPU, not the NPU.
- **No vLLM/SGLang.** They need AVX/GPU; llama.cpp is the right runtime here.
- **A closed-book named fact is refused on purpose; almost everything else is
  answered.** With no tools and no evidence, the answer is "I cannot verify this"
  only when the question is about a *named or mutable entity* — a person, a place,
  a work, a role that changes with the news, a price, a current version, a year —
  because that is the class the model gets wrong and confident (measured: two of
  six named facts wrong, and *"chi è il ministro dell'economia?"* answered with a
  name that does not exist). A definition, a request for advice and a short
  follow-up whose referent is in the thread are answered from general knowledge
  or from the conversation, and general knowledge with nothing to name (*"quanti giorni ha una
  settimana?"*) is answered too. The line is drawn by `policy.names_entity` /
  `is_concept` / `is_advice` / `is_followup`, all deterministic and pinned by the
  offline guard battery, so the stack never drifts into refusing a whole
  conversation because one turn asked about a person.
- **The fact gate reads the ask, not its first word.** Measured on the board,
  9 Dec 2026: anchored at the start of the message, the gate refused *"Qual è il
  capoluogo della Sardegna?"* but let *"In che anno l'Italia è entrata nella
  Seconda guerra mondiale?"* through, and the chat tier answered `7 settembre
  1940 … Pacto d'Alliance`. The same four closed-book questions, no tools,
  temperature 0, asked straight at both text tiers: chat `1941` / *D'Annunzio* /
  Courmayeur `1 538 m`, reason `1941` / *Boccaccio* / Courmayeur `2 450 m` **in
  Switzerland** — three wrong of four on both, against the true `1940`,
  *Pirandello* and `1 224 m`. So the question word is recognised at the start of
  any clause (a greeting or a *"Rispondi in tre righe:"* preamble does not change
  the question), `in che anno` and `a che altitudine` are the same question as
  `quando`/`quanto`, and `si trova` is the locative, not the action verb `trova`
  ("cerca dove si trova X" keeps its tool turn). On a turn where the client
  attached a surface — every Open WebUI message — the only allowed answers are a
  call (the client runs it, the synthesis reads evidence) and the refusal: the
  tool turn is buffered, a call is forwarded, and prose to a closed-book fact is
  replaced by the refusal (`X-Verify: refused`) instead of the invented sentence
  a turn without tools would have refused. `factcheck.py` grades both shapes
  (`refuse-*`, `surface-*`) and keeps three answerable controls (`know-*`: the
  days of a week, a definition, advice) so a gate that over-refuses fails too.
- **Research is deterministic, not open-ended.** The agent plan understands a
  shopping/comparison instruction (a product category, numeric constraints, shops,
  brands, "top N"), and it can only report the fields it could extract: price,
  depth, capacity, energy class, brand. It cannot judge build quality, read a
  review's argument or compare five sources on an abstract topic — for that, the
  request stays on the one-hop path and the answer says less.
- **A verified price needs a page that states one.** Measured on the shops this
  plan reads: Unieuro publishes the full spec table (depth in millimetres) but
  renders the price with JavaScript; ePrice is behind Akamai (403 for both the
  reader and Chromium); Amazon opens in Chromium but its `innerText` mixes
  carousels, instalments and other products, so its price is not used. The plan
  therefore reports specs without a price as *incomplete*, quotes a price from a
  shop's own search snippet only for a product URL and marks it `(*)`, and never
  falls back to "the first euro amount on the page" (measured: it was an
  accessory's price).
- **The browser fallback is slow.** A Chromium navigation is ~18 s on this board, so
  the two pages per run are a real cost. Without them an Amazon price is simply
  unavailable: `web_url_read` returns 5 953 characters of menus and no price.
- **microSD.** Cold loads and swap are slow; a USB SSD is the single best hardware
  upgrade for this board.

---

## Repository layout

```
config.yaml               llama-swap: macros, groups, model commands (no aliases)
router/llm_router.py      the orchestrator (stdlib only)
router/grounding.py       evidence ledger, claim verification, tool selection
router/metatools.py       find_tool -> run_tool driven by the router, not the model
router/policy.py          intent policy: task prompts, capability, tool need, refusal
router/research.py        deterministic research/image plans (plan -> calls -> report)
router/extract.py         price / depth / class extraction, product records
router/files.py           shared-filesystem contract (client path -> /tmp, staging)
router/budget.py          deterministic prompt budget (fits the body to the window)
router/clock.py           board clock as evidence (date answer, relative-time context)
router/calc.py            arithmetic: evidence relations -> [S#] record, literal questions answered
systemd/                  llama-swap, llm-router, update timer, earlyoom args
scripts/toolcheck.py      9-case tool-calling battery
scripts/factcheck.py      closed-book, surface and grounded factuality battery
scripts/mcpcheck.py       end-to-end MCP client battery (finds + runs real tools)
scripts/researchcheck.py  agent-plan battery (research loop, image chain, policy)
scripts/filecheck.py      shared-filesystem contract battery
scripts/budgetcheck.py    prompt-budget battery (fits, pairing, markers, idempotence)
scripts/guardcheck.py     refusal-guard battery (markers, entities, fallback language)
scripts/wirecheck.py      streaming wire battery (finish_reason, usage, [DONE])
scripts/jsoncheck.py      response_format battery (extraction, repair, schema keys)
scripts/policycheck.py    tool-surface intent battery (local jobs vs lookups)
scripts/clockcheck.py     calendar battery (frozen clock, formats, boundaries)
scripts/configcheck.py    routing-group battery (residency, heavy-tier mutual exclusion)
scripts/bench_models.py   per-model throughput probe
install.sh                install, build, download, tune, prune
update-llama.cpp.sh       weekly rebuild + gate
healthcheck.sh            liveness and sanity
benchmark.sh              llama-bench / HTTP / embeddings
```

## License

MIT — see `LICENSE`.
