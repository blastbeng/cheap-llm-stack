# cheap-llm-stack

A deliberately small, CPU-only, OpenAI-compatible inference stack for a 12 GB
ARM single-board computer (Orange Pi Zero 3W: 2x Cortex-A76 + 6x Cortex-A55,
aarch64). It does two things and nothing else:

- **`embedding-model`** — `Qwen3-Embedding-0.6B` (`Q8_0`), always resident,
  4096-token context, 1024-dim vectors.
- **`auto`** — one on-demand LLM, `Moon-Beam-8B-A1B` (`Q4_K_M`), 32768-token
  context, tool calling and reasoning, unloaded after **60 seconds** of idle.

The public surface is exactly those two ids. There is no router, no Python
service in the request path, no vision model and no cloud dependency.

## Architecture

```
 clients / Open WebUI / LiteLLM
              |
              |  OpenAI-compatible HTTP  :10001
              v
        llama-swap (Go binary)
        /                    \
 core group (persistent)    ondemand group (ttl 60 s)
 embedding-model            auto
 ttl: 0, mmap+mlock         Moon-Beam-8B-A1B Q4_K_M
 0.6 GB weights, 4k ctx     4.94 GB, 32k ctx, tools + reasoning
```

- `llama-swap` owns both `llama-server` children and binds `0.0.0.0:10001`.
  Its backend children bind `10101+`.
- The `embedding-model` is warmed by `scripts/warm-embedding.sh` from the
  systemd `ExecStartPost` hook, so it is resident at boot and after every
  restart. `ttl: 0` + `persistent: true` means no request or timeout evicts it.
- `auto` is loaded on the first chat/tool request and unloaded by llama-swap
  after 60 s without requests. Loading it never touches the embedding model
  (`exclusive: false`).
- LiteLLM (or any OpenAI client) points at `http://<board-host>:10001/v1` and
  sends `model="auto"` or `model="embedding-model"`. In the reference LiteLLM
  deployment the public chat model is `cheap/auto` (the `cheap/` prefix is
  resolved to the board's `auto`), and the embedding fallback is
  `embedding-model-cheap`.
- On the reference board the stack is checked out and deployed at
  `/var/lib/cheap-llm-stack`, on the NVMe-backed `/var` filesystem (mounted at
  boot with `fsck` pass 2), so GGUF loads do not go through the microSD.

## Models

| id | weights | size | context | role |
|---|---|---|---|---|
| `embedding-model` | `Qwen3-Embedding-0.6B-Q8_0.gguf` | ~0.6 GB | 4096 | always-resident embeddings (1024 dims) |
| `auto` | `Moon-Beam-8B-A1B-Q4_K_M.gguf` | 4.94 GB | 32768 served (131k trained) | chat, tool calling, reasoning |

### Why `Moon-Beam-8B-A1B Q4_K_M`

The board's RAM bandwidth makes dense models too slow: every 4-bit dense model
measured here decodes at roughly 2–3 tok/s. Only a sparse MoE with a small
active parameter count stays usable. The candidates measured on this exact
board at 32k context, q8_0 KV, `-t 2 -tb 8`, reasoning budget 32, one model at
a time:

| candidate | load (microSD) | short prompt pp / tg | tool battery | note |
|---|---:|---:|---:|---|
| `LFM2.5-8B-A1B Q4_0` (4.84 GB) | 86 s | 25.0 / 10.2 tok/s | 8/9 | good speed, one synthesis failure |
| **`Moon-Beam-8B-A1B Q4_K_M` (4.94 GB)** | **97 s** | **23.9 / 8.4 tok/s** | **9/9** | chosen: best tool calls, clean Italian, faster tool turns |
| `Moon-Beam-8B-A1B Q4_K_M` + MTP head (0.55 GB) | 26 s warm | 20.1 / 6.1 tok/s | 9/9 | MTP is slower on this CPU; not used |
| `Qwen3.5-9B Q4_K_M` dense (5.87 GB) | 118 s | 5.1 / 1.34 tok/s | — | too slow; rejected |
| `Qwen3.5-35B-A3B` (any quant) | — | — | — | smallest quants are >10 GB, no room beside embedding and KV |

`Moon-Beam-8B-A1B` is MIT licensed, has ~1B active parameters per token, and
its tool battery completed in 140 s (8–27 s per call) with `9/9`, including the
post-tool synthesis turn. The `load` column above is the bakeoff measured on
the microSD root; on the NVMe-backed `/var` the same cold load is ~27 s. `Q4_K_M` was chosen over `Q5_K_M`: earlier board
measurements on the same class of model showed the larger quant halves
prefill/decode speed on this CPU without improving the tool battery.

### Measured runtime on this board

With `auto` and `embedding-model` both loaded (`--ctx-size 32768`, q8_0 KV,
`-t 2 -tb 8`, `--parallel 1`, `--cache-ram 1024`):

- short prompt: **pp 23.9 tok/s, tg 8.4 tok/s**
- 905-token prompt: **pp 28.7 tok/s, tg 7.3 tok/s**
- 1734-token prompt through LiteLLM: HTTP 200, **74 s** prefill
- memory: ~7.5 GB used of 11.9 GB, **~4.4 GB available**, swap ~22 MB used
- after `auto` unloads: ~2.5 GB used, ~9.4 GB available, swap unchanged
- embedding model alone: ~1.39 GB RSS
- temperature under load: ~51 °C, no throttling
- cold load of `auto` from NVMe (after `drop_caches`): **~27 s** wall
  (llama-swap logs 23.6 s for the model load); the same cold load from the
  microSD before the `/var` move was ~97 s. Reloading is faster when the GGUF
  is still in page cache. TTL unload was verified at 60 s with the embedding
  still loaded.
- cold load of `embedding-model` from NVMe: ~2.4 s

## Configuration

`config.yaml` is the single source of truth:

- `embedding-model`: `--ctx-size 4096`, `--embedding --pooling last`,
  `--load-mode mmap+mlock`, `ttl: 0`, `persistent: true`, `swap: false`.
- `auto`: `--ctx-size 32768`, `--cache-type-k/v q8_0` (with `--flash-attn on`),
  `--cache-ram 1024`, `--jinja`, `--reasoning-format deepseek`,
  `--reasoning on --reasoning-budget 96`, `--load-mode mmap`, `ttl: 60`.
- `--threads 2 --threads-batch 8 --parallel 1` for both models.
- `gen_args` keeps `--no-webui`; the UI is disabled to avoid extra assets.

Reasoning notes:

- `--reasoning-format deepseek` puts chain-of-thought in
  `message.reasoning_content`; `message.content` carries only the answer.
- Budget **96** is the measured safe default: it produced 9/9 on the tool
  battery and clean answers. A budget of 128 on this model let the tail of the
  monologue spill into `content`; lower values (32–96) stayed clean.
- Clients may override per request with `reasoning_budget_tokens` (the tool
  battery used 32; longer reasoning questions can ask for more).

## Install

On the board (root, or passwordless sudo), from `/var/lib/cheap-llm-stack`:

```bash
sudo ./install.sh                 # full install: deps, llama.cpp, llama-swap, models, units
sudo ./install.sh --tune          # also apply OS tuning (sysctl, governor, noatime, zram check)
sudo ./install.sh --skip-build    # reuse the installed llama.cpp build
sudo ./install.sh --skip-models   # reinstall files/units only
sudo ./install.sh --prune-models  # delete GGUFs not named in config.yaml
sudo ./install.sh --dry-run       # print actions, change nothing
```

The installer is idempotent. It removes the legacy router files/units
(`router/`, `scripts/*.py`, `llm-router.service`, `llama-swap-update.*`) and
converges to the two-model stack. Environment overrides: `STACK_DIR`,
`LLAMA_CPP_TAG`, `LLAMA_SWAP_VERSION`, `HF_TOKEN`. Secrets belong in a local
`.env` (mode 600, never committed).

### Services

| unit | role |
|---|---|
| `llama-swap.service` | orchestrator on `:10001`; warms `embedding-model` via `ExecStartPost` |
| `cheap-llm-stack-update.timer` | weekly Sun 03:00 → `cheap-llm-stack-update.service` |
| `earlyoom.service` | kills a `llama-server` before the board loses SSH |
| `cheap-llm-stack-governor.service` | CPU governor `performance` (created by `scripts/tune.sh`) |

Check:

```bash
systemctl status llama-swap
systemctl list-timers cheap-llm-stack-update.timer
curl -s http://127.0.0.1:10001/v1/models
```

## API

All endpoints are OpenAI-compatible on `http://<board-host>:10001`:

```bash
# health / model list
curl -s http://<board-host>:10001/v1/models

# chat (loads `auto` if it has been idle for >60 s)
curl -s http://<board-host>:10001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"Rispondi in italiano in una frase."}]}'

# tool calling
curl -s http://<board-host>:10001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model":"auto",
    "messages":[{"role":"user","content":"Che tempo fa a Milano?"}],
    "tools":[{"type":"function","function":{
      "name":"get_weather","description":"Current weather",
      "parameters":{"type":"object","properties":{"city":{"type":"string"}},
                    "required":["city"]}}}],
    "tool_choice":"auto"
  }'

# structured output (JSON Schema)
curl -s http://<board-host>:10001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"Estrai nome e citta da: Mario Rossi vive a Torino."}],
       "response_format":{"type":"json_schema","json_schema":{
         "name":"person","strict":true,
         "schema":{"type":"object","properties":{"nome":{"type":"string"},"citta":{"type":"string"}},
                   "required":["nome","citta"],"additionalProperties":false}}}}'

# embeddings
curl -s http://<board-host>:10001/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"embedding-model","input":"ciao mondo"}'
```

Streaming (`"stream": true`) is passed through with SSE deltas, a final
`finish_reason`, a usage chunk when requested (`stream_options.include_usage`)
and `data: [DONE]`. Tool calls arrive as real `tool_calls` (not text).

### Reasoning, tools and limits

- Tool calling works natively via `--jinja`; the model uses the chat template's
  tool parser. A malformed/unknown tool call is not silently rendered as text.
- `reasoning_content` is populated when thinking is active; for clients that
  do not understand it, `content` still contains the answer only.
- The context is 32768 tokens. The prompt is **not** silently truncated by the
  board: an over-window request is rejected by llama.cpp. In the reference
  LiteLLM deployment, `reasoning_clamp` compacts/prunes oversized `cheap/*`
  requests before they reach the wire.
- Prefill is the latency budget: ~24–35 tok/s means a 2k prompt costs roughly
  1–1.5 minutes, a full 32k prompt much longer. Keep tool results and context
  compact; the 1-minute TTL keeps the model warm during active sessions.

### LiteLLM reference mapping

The board no longer runs `llm-router`; the LiteLLM gate must target `:10001`:

- chat entry `cheap/auto`: `model: openai/auto`, `api_base: http://<litellm-gate>/v1`
- embedding entry `embedding-model-cheap`: `model: openai/embedding-model`, same gate
- model metadata context: 32768 input / 16384 max output
- the old `:10000/tokenize` endpoint no longer exists; `reasoning_clamp` falls
  back to its token estimator (leave `REASONING_CLAMP_TOKENIZE_URL` empty).

## Updates

`cheap-llm-stack-update.timer` runs `update-runtime.sh` weekly:

1. resolves the tip of `ggml-org/llama.cpp` master (or `LLAMA_CPP_SOURCE=release`,
   or an explicit `LLAMA_CPP_TAG`) and the latest `mostlygeek/llama-swap` release;
2. skips an upstream id already recorded as broken;
3. backs up `bin/` to `.build-backup/`;
4. rebuilds llama.cpp via `install.sh --build-only` with the exact measured
   flags, and installs the new llama-swap binary;
5. restarts `llama-swap` and proves the stack: `/v1/models` is exactly
   `auto` + `embedding-model`, embeddings return 1024 dims, and `auto` emits a
   real `telegram_send_message` tool call;
6. on failure restores `bin/` and the version files, restarts, and records the
   failed id in `.llama-cpp-broken` / `.llama-swap-broken` so the next run does
   not rebuild the same bad tip.

Manual runs:

```bash
sudo ./update-runtime.sh                    # both, llama.cpp master
sudo ./update-runtime.sh --llama-cpp-only
sudo ./update-runtime.sh --llama-swap-only
sudo LLAMA_CPP_TAG=v1.0.0 ./update-runtime.sh
```

### Rollback

- Runtime update: automatic (`.build-backup/`), or restore the backup directory
  by hand (`bin/` + version files).
- Full stack: check out the previous git commit and rerun `sudo ./install.sh
  --skip-build --skip-models` (models are re-downloaded by the installer if
  missing).
- OS tuning: `sudo ./scripts/tune.sh --revert`.

## OS tuning

`scripts/tune.sh` is idempotent:

- `vm.swappiness=10`, `vm.page-cluster=0`, `vm.vfs_cache_pressure=50`,
  `vm.dirty_ratio=10`, `vm.dirty_background_ratio=5`,
  `vm.min_free_kbytes=262144`, `vm.overcommit_memory=1`;
- root mount `noatime` (remount; fstab may use UUID on Armbian);
- CPU governor `performance` via `cheap-llm-stack-governor.service`;
- earlyoom thresholds `-m 8,6 -s 8,6 --prefer ^llama-server$`, avoiding
  systemd/sshd/llama-swap.

```bash
sudo ./scripts/tune.sh --check
sudo ./scripts/tune.sh --apply
sudo ./scripts/tune.sh --revert
```

## Repository layout

```
config.yaml                  llama-swap: two models + persistent/ondemand groups
install.sh                   full installer, legacy cleanup, model download
update-runtime.sh            weekly llama.cpp + llama-swap updater with gate/rollback
scripts/tune.sh              OS tuning (sysctl, noatime, governor)
scripts/warm-embedding.sh    ExecStartPost warm request for embedding-model
systemd/                     llama-swap, update service/timer, earlyoom args
```

Deployed at `/var/lib/cheap-llm-stack` (the repo checkout, models and runtime
artefacts); systemd units live in `/etc/systemd/system`. Board-local
(gitignored): `bin/`, `models/`, `llama.cpp/`, `.llama-build/`,
`.build-backup/`, `.llama-cpp-version`, `.llama-swap-version`, `.env`.

## Troubleshooting

- **`auto` takes ~30 s to answer after idle** — expected: that is the
  60 s TTL unload plus a cold NVMe load (~27 s). The embedding model is still
  loaded; after the first request `auto` stays warm until 1 idle minute.
- **`/v1/models` shows `auto unloaded`** — normal between sessions; the next
  chat request loads it.
- **`llama-swap` restarts with 404 on `/tokenize`** — expected: the old router
  is gone; LiteLLM uses its fallback tokenizer when
  `REASONING_CLAMP_TOKENIZE_URL` is empty.
- **Tools arrive as text** — verify the llama.cpp build supports the model's
  chat template and that `--jinja` is present in `config.yaml`; run the tool
  probe from `update-runtime.sh` by hand.
- **Logs**: `journalctl -u llama-swap -f`,
  `journalctl -u cheap-llm-stack-update.service`.
- **Model list** must contain exactly `auto` and `embedding-model`. Anything
  else means the wrong config or an old router process is still around.
