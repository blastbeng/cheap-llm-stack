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
                 └───┬────────┬────────┬────────┬────────┬──────┘
                     │        │        │        │        │
                  embedding  fast     tool     rag     extract / deep / vision
                  Qwen3     LFM3     LFM2     Qwen3    LFM2-350M / Qwen3-4B / LFM3-VL
                  0.6B      1.7B     1.2B-T   1.7B     (on demand)
```

`core` group (always resident): embedding + fast + tool + rag + extract = **3.8 GB**.
`deep` and `vision` load on demand; the rest of the 12 GB is page cache and KV.

---

## Models

| id | model | size | decode | prefill | role |
|---|---|---|---|---|---|
| `embedding-model` | Qwen3-Embedding-0.6B Q8_0 | 0.64 GB | — | — | routing prototypes, RAG, memory (1024-d) |
| `chat` | LFM3-1.7B Q4_0 | 1.05 GB | 10 tok/s | 60 tok/s | chitchat, query rewriting, general answers |
| `tool` | LFM2-1.2B-Tool Q4_0 | 0.66 GB | 14 tok/s | 87 tok/s | emits one native tool call, non-thinking |
| `rag` | Qwen3-1.7B Q4_K_M | 1.22 GB | 7.3 tok/s | 30 tok/s | synthesis from the evidence pack, thinking off |
| `extract` | LFM2-350M-Extract Q4_0 | 0.21 GB | 42 tok/s | 278 tok/s | schema-shaped JSON extraction |
| `deep` | Qwen3-4B-Instruct-2507 Q4_K_M | 2.38 GB | 3.4 tok/s | 12 tok/s | opt-in precision, on demand |
| `vision` | LFM3-VL-2B + mmproj | 1.25 GB | — | — | images, OCR, screenshots |

Aliases are kept for old client configs: `bolt`, `reasoner`, `moe`, `assistant`,
`quality`, `default` → `rag`; `tools`, `agent`, `fc` → `tool`; `fast`, `tiny`, `lfm3`,
`lfm2`, `general`, `router` (legacy) → `chat`.

Why these sizes: decode is bandwidth-bound, so halving a model doubles its speed. The
1.2 B tier prefills at ~90 tok/s against 14 for the 7.5 B it replaced — the difference
between a 2 k-token tool prompt costing 6 s or 42 s. Accuracy is not lost because the
model is not asked to remember facts; it is asked to read the evidence in front of it.

---

## Request pipeline

1. **Hygiene** — tool results are capped (`ROUTER_TOOL_RESULT_MAX_CHARS`), truncated
   tool-call JSON in the history is closed, text-emitted calls are repaired.
2. **Intent** — deterministic rules first (tools present, image, translation, extract,
   code, chit-chat), then embedding similarity against route prototypes. No model call.
3. **Tool surface** — if the request carries tools, the router keeps the
   most relevant `ROUTER_TOOLS_MAX` schemas plus any tool already used in the loop.
   31 MCP schemas are 7 640 prompt tokens on this board; dynamic retrieval is reported
   to improve call accuracy by 23–104 % (arXiv 2512.17052).
4. **Tool forcing** — for intents with exactly one right tool (weather, memory save,
   vector search, web search, read URL) the policy layer picks the tool, exposes it
   first with one neighbour, and calls at temperature 0. Measured on the 9-case
   battery: the 1.2 B model alone scored 6/9; with forcing it is 9/9.
5. **MCP meta-tools** — a client can expose ten flat tools plus `find_tool`/
   `run_tool` over a catalogue of 116. The 1.2 B cannot drive that indirection
   (measured 0/3 on each hop: it answers in prose with `tool_choice` forced), so the
   router drives it: it derives the capability from the question, **emits the
   `find_tool` call itself**, reads the returned schemas, asks the RAG model only for
   the JSON arguments (`{"expression": "128*2"}`, 2/2), validates them and **emits the
   `run_tool` call itself**. The tool runs on the MCP server the client owns — math is
   computed by SymPy there, never in this stack. `scripts/mcpcheck.py` is the client
   that proves the loop end to end.
6. **Call guard** — every tool call the model emits is checked against the schemas
   the client actually sent. A plausible invention (`research`, `calculator`,
   `telegram`) is remapped when its arguments fit the real tool; an unfixable name is
   dropped and the turn is re-issued with the forced schema. A `Tool "X" not found`
   reply is removed from the history instead of being summarised. Measured cause: a
   scheduled Open WebUI run asked for `research`, got "tool not found", and the
   synthesis wrote a manual guide — no search, no Telegram message.
7. **Evidence ledger** — every `role: tool` message becomes numbered `[S1]…[Sn]` lines
   (URLs kept for the verifier, hidden from the model: it copied the footer into
   answers). The synthesis turn is rebuilt as *context + question* — the shape a RAG
   model was trained on — instead of forwarding the raw tool JSON.
8. **Synthesis** — `rag` with thinking disabled, temperature 0.2, min 400 tokens,
   one citation per factual sentence. When the ledger holds a `calculation result`
   line, the prompt says that line *is* the requested quantity.
9. **Verification** — `router/grounding.py` splits the answer into claims and checks
   each one against the ledger: embedding similarity to its best evidence sentence
   (or to the whole ledger), every number present, most proper nouns present, and —
   on role claims (*"X è il corriere"*) — the role **and** the value in the same
   evidence line. A relation error alone triggers the rewrite; two or more failures
   leave an explicit *"⚠️ Verifica automatica"* caveat and `X-Verify: caveat`.
10. **Refusal** — a question about a named entity, with no tool surface and no
   evidence, is answered by a **deterministic refusal in 0 ms** rather than by a
   model's memory (measured: the models invent, even with a prompt instruction). A
   role the question asks for and no evidence states gets one deterministic closing
   line (*"Nei risultati non è indicato: corriere."*) — the verifier just proved the
   absence, so nothing is invented.

Response headers: `X-Route`, `X-Route-Model`, `X-Route-By`, `X-Route-Ms`,
`X-Route-Budget`, `X-Verify`, `X-Verify-Ratio`, `X-Verify-Claims`.

Streaming is preserved end to end. The synthesis turn is buffered so it can be
verified, then re-emitted as SSE if the client asked for a stream (one delta per
line — the client still renders progressively, it just starts after verification).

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
| `ROUTER_TOOLS_DYNAMIC` | `1` | trim the tool surface to the relevant schemas |
| `ROUTER_TOOLS_MAX` | `4` | schemas kept per request |
| `ROUTER_TOOL_FORCE` | `1` | policy picks the tool for single-intent requests |
| `ROUTER_METATOOLS` | `1` | drive `find_tool`/`run_tool` from the router |
| `ROUTER_META_ARGS_MODEL` | `rag` | model that compiles the tool arguments |
| `ROUTER_CALL_GUARD` | `1` | validate/remap/drop names the client cannot execute |
| `ROUTER_SYNTH_AFTER` | `2` | tool results before the turn becomes synthesis |
| `ROUTER_SYNTH_TEMPERATURE` | `0.2` | synthesis sampling |
| `ROUTER_TOOL_RESULT_MAX_CHARS` | `1500` | cap per tool result |
| `ROUTER_TOOL_LOOP_MAX_RESULTS` | `10` | loop guard |
| `ROUTER_CONTEXT_LENGTH` | `8192` | advertised window |

Per-model knobs live in `config.yaml`. `ROUTER_DEBUG_BODY=1` logs the exact JSON sent
upstream (off by default: bodies carry user text).

---

## Measured performance

Board: Orange Pi Zero 3W, kernel 6.18, llama.cpp 1.1.0 (`-fa on`, KV `q8_0`,
`--parallel 1`). Effective bandwidth ~16 GB/s.

| workload | route | result | latency |
|---|---|---|---|
| tool calling, 9-case battery | `tools` | **9/9** (one argument warning: collection name typo) | 4.3–23 s/case |
| MCP end to end, 4-case battery | `tools`→`synth` | **4/4** (`find_tool`→`run_tool`→answer, incl. 128×2 via SymPy) | 25–60 s/case |
| grounded answers, 7-case battery | `synth` | **6/7** | 9–85 s/call |
| named entity, no tools | `assistant` | deterministic refusal | **0 ms** |
| general question | `assistant` | correct, cited-less | 4–10 s |
| image + OCR | `vision` | on demand | seconds after load |
| resident set | — | **3.8 GB** + 1.25 GB when vision is loaded | — |

Full 9-case tool battery: `telegram`, `web`, `mem`, `vec`, `wx`, `multi`, `none`,
`synth`, `synthweb`. The 7-case grounded battery is `gs-grounded`, `gap`,
`conflict`, `middle`, `multihop`, `verbatim`, `length`: only `multihop` fails, and
only because that battery is a **single turn** — with no MCP surface there is no
`math_eval` to call. The same fixture, played through a real client, is
`mcpcheck.py math_evidence` and passes.

Cold load with the page cache warm: 4–10 s per model. From a cold microSD: 20–90 s.

---

## Test batteries

```bash
scripts/toolcheck.py                     # 9 cases through the router
scripts/toolcheck.py --quick             # tg, wx, none
scripts/toolcheck.py --url http://127.0.0.1:10001 --model tool   # one tier directly
scripts/factcheck.py                     # memory + grounded
scripts/factcheck.py --condition grounded
scripts/factcheck.py --only gap,multihop
scripts/mcpcheck.py --token "$MCP_GATEWAY_AUTH_TOKEN"   # the whole MCP loop
benchmark.sh --all
```

All three talk plain OpenAI. `factcheck.py` scores exact facts and refuses to
score a missing detail as correct; `toolcheck.py` checks the emitted call, its
arguments and the negative case; `mcpcheck.py` is a real MCP client — it lists the
tools from the proxy, executes every call the router returns (`find_tool`,
`run_tool`, `web_search`) and feeds the results back, so it grades the loop that a
single-turn battery cannot (capability discovery, argument compilation, the final
answer).

---

## Operations

- `healthcheck.sh` — liveness of both services, model lists, embedding dims, vision
  probe, memory, temperature, OS tuning.
- `update-llama.cpp.sh` + `llama-swap-update.timer` — weekly rebuild, backup, warm-up
  and a tool-battery gate before the new build is kept.
- `benchmark.sh` — llama-bench for every model, plus end-to-end and embedding latency.
- Logs: `journalctl -u llm-router -u llama-swap -f`.
- `--prune-models` deletes GGUFs that are not part of the stack.

---

## Limitations (measured, not hypothetical)

- **Role relations are checked by a lexicon, not by entailment.** The verifier now
  requires the role (*corriere*, *fornitore*, *produttore*…) and the value in the
  same evidence line, and otherwise appends a deterministic *"not stated"* line; the
  `gap` case went from a confident wrong name to a correct denial. A relation
  expressed with a synonym outside that lexicon, or spread over two sentences, is
  still invisible. A trained entailment checker (MiniCheck / HHEM) remains the next
  step and needs ONNX + tokenizers on aarch64.
- **Arithmetic needs the MCP surface.** `128 × 2 = 256` is never computed by a model
  here: the router discovers `math_eval`, has the RAG model write the expression and
  emits the `run_tool` call, so SymPy computes it. That requires the client to expose
  `find_tool`/`run_tool` (or `math_*` directly). A single-turn API call with no MCP
  surface still cannot compute, and says so instead of guessing.
- **No NPU.** The A733 has a 3 TOPS NPU, but there is no driver in this kernel
  (`dmesg` is silent) and the mainline work covers the GPU, not the NPU.
- **No vLLM/SGLang.** They need AVX/GPU; llama.cpp is the right runtime here.
- **Closed-book facts are refused on purpose.** If the client sends no tools and asks
  about a named entity, the answer is "I cannot verify this" — by design.
- **microSD.** Cold loads and swap are slow; a USB SSD is the single best hardware
  upgrade for this board.

---

## Repository layout

```
config.yaml               llama-swap: macros, groups, model commands, aliases
router/llm_router.py      the orchestrator (stdlib only)
router/grounding.py       evidence ledger, claim verification, tool selection
router/metatools.py       find_tool -> run_tool driven by the router, not the model
systemd/                  llama-swap, llm-router, update timer
scripts/toolcheck.py      9-case tool-calling battery
scripts/factcheck.py      memory + grounded factuality battery
scripts/mcpcheck.py       end-to-end MCP client battery (finds + runs real tools)
scripts/bench_models.py   per-model throughput probe
install.sh                install, build, download, tune, prune
update-llama.cpp.sh       weekly rebuild + gate
healthcheck.sh            liveness and sanity
benchmark.sh              llama-bench / HTTP / embeddings
```

## License

MIT — see `LICENSE`.
