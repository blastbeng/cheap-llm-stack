#!/usr/bin/env bash
#
# healthcheck.sh - one glance at the whole stack.
#   router (:10000) -> llama-swap (:10001) -> models
#
#   ./healthcheck.sh            # endpoints, models, embeddings, vision, services
#   ./healthcheck.sh --tools    # also the 9-case tool-calling battery (~4 min)
#
set -uo pipefail

ROUTER="${ROUTER_URL:-http://127.0.0.1:10000}"
SWAP="${LLAMA_SWAP_URL:-http://127.0.0.1:10001}"
fail=0

check() {
    local name="$1" url="$2"
    if curl -fsS --max-time 8 "$url" >/dev/null 2>&1; then
        printf '  [ok]   %s\n' "${name}"
    else
        printf '  [FAIL] %s (%s)\n' "${name}" "${url}"
        fail=1
    fi
}

echo "router ${ROUTER}"
if curl -fsS --max-time 8 "${ROUTER}/health" 2>/dev/null | python3 -c '
import json, sys
d = json.load(sys.stdin)
print("  status=%s prototypes_ready=%s" % (d.get("status"), d.get("prototypes_ready")))
if d.get("upstream_error"):
    print("  upstream_error:", d["upstream_error"]); sys.exit(1)
' 2>/dev/null; then :; else
    echo "  [FAIL] router /health"; fail=1
fi

echo "llama-swap ${SWAP}"
check "orchestrator /v1/models" "${SWAP}/v1/models"

# Two lists on purpose. llama-swap knows the real model ids; `auto` exists only in
# the router's answer, so requiring it against ${SWAP} would fail forever.
#
# The expected ids are read from config.yaml, which is the file llama-swap itself
# loads: a second hardcoded list here is how this check went red for a week. The
# 9 Dec 2026 two-tier rewrite dropped `rag`, `extract` and `deep` from the config
# but not from this tuple, so `[FAIL] not configured: rag, extract, deep` was the
# first line of every run - and the image probe failing right below it looked
# like more of the same noise while every image turn was answering 500.
echo "models (llama-swap)"
STACK_CONFIG="$(cd "$(dirname "$0")" && pwd)/config.yaml"
curl -fsS --max-time 8 "${SWAP}/v1/models" 2>/dev/null | STACK_CONFIG="${STACK_CONFIG}" python3 -c '
import json, os, re, sys


def configured(path):
    """Ids under the top-level `models:` block, by indentation (no YAML dep)."""
    ids, inside = [], False
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if re.match(r"^models:\s*$", line):
                inside = True
                continue
            if inside:
                if re.match(r"^\S", line):
                    break
                found = re.match(r"^  ([A-Za-z0-9._-]+):\s*(#.*)?$", line)
                if found:
                    ids.append(found.group(1))
    return ids


try:
    served = [m["id"] for m in json.load(sys.stdin)["data"]]
    for i in served:
        print("  -", i)
    want = configured(os.environ["STACK_CONFIG"])
    if not want:
        print("  [FAIL] no model ids found in", os.environ["STACK_CONFIG"]); sys.exit(1)
    missing = [m for m in want if m not in served]
    extra = [m for m in served if m not in want]
    if missing or extra:
        print("  [FAIL] config.yaml and llama-swap disagree:"
              + ((" missing " + ", ".join(missing)) if missing else "")
              + ((" unconfigured " + ", ".join(extra)) if extra else ""))
        sys.exit(1)
except Exception as exc:
    print("  [FAIL] cannot list models:", exc); sys.exit(1)
' || fail=1

# The router's list is the product surface, not llama-swap's catalogue: exactly
# `auto` and `embedding-model`. Measured on the board, 7 Dec 2026: the router
# forwarded all eight ids, so a client's model picker offered `chat`, `tool`,
# `rag`, `deep`, `extract`, `vision` — each of them a way to bypass routing.
echo "models (router, what a client sees)"
curl -fsS --max-time 8 "${ROUTER}/v1/models" 2>/dev/null | python3 -c '
import json, sys
try:
    d = json.load(sys.stdin)["data"]
    ids = [m["id"] for m in d]
    print("  -", ", ".join(sorted(ids)))
    if sorted(ids) != ["auto", "embedding-model"]:
        print("  [FAIL] the public surface is auto + embedding-model, got:", ", ".join(ids))
        sys.exit(1)
    auto = [m for m in d if m["id"] == "auto"]
    cap = (auto[0].get("capabilities") or {}) if auto else {}
    if not cap.get("function_calling") or not cap.get("vision"):
        print("  [FAIL] auto does not advertise function_calling + vision"); sys.exit(1)
except Exception as exc:
    print("  [FAIL] cannot list models through the router:", exc); sys.exit(1)
' || fail=1

# Since the auto-only contract (ROUTER_TIERS_PUBLIC=0) a tier id is not a
# public model: it must 404. An operator who needs to pin one sets the flag to 1
# and the same request answers 200; the regression is a tier answering by default.
echo "ops tier id (model: chat is 404 by default)"
code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 120 \
    "${ROUTER}/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"chat","max_tokens":4,"messages":[{"role":"user","content":"ping"}]}' \
    2>/dev/null)
if [ "${code}" = "404" ]; then
    echo "  [ok]   model=chat -> 404 (auto-only)"
else
    echo "  [FAIL] model=chat -> HTTP ${code} (expected 404)"; fail=1
fi

# A client whose OpenAI connection carries a prefix sends `cheap/auto`, not
# `auto` (measured live 4 Dec 2026: the router answered 404). This probe is the
# regression: it must be the same id, resolved before llama-swap sees it.
echo "proxy prefix (cheap/auto == auto)"
code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 90 \
    "${ROUTER}/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"cheap/auto","max_tokens":4,"messages":[{"role":"user","content":"ping"}]}' \
    2>/dev/null)
if [ "${code}" = "200" ]; then
    echo "  [ok]   cheap/auto answered 200"
else
    echo "  [FAIL] cheap/auto -> HTTP ${code}"; fail=1
fi

# The public surface is exactly `auto` and `embedding-model`: the tier llama-swap
# actually ran (`chat`, `tool`, `rag`, ...) is ops-only. Measured live 6 Dec 2026:
# `cheap/auto` returned `model=chat`, `"model":"chat"` in the stream and
# `X-Route-Model: chat`. These three probes are the regression.
echo "public model id (body, stream, header)"
public=$(curl -s --max-time 90 "${ROUTER}/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"cheap/auto","max_tokens":200,"messages":[{"role":"user","content":"ping"}]}' \
    2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin).get("model",""))' 2>/dev/null)
if [ "${public}" = "auto" ]; then
    echo "  [ok]   response model=auto"
else
    echo "  [FAIL] response model=${public:-?} (expected auto)"; fail=1
fi
public=$(curl -s -N --max-time 90 "${ROUTER}/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"cheap/auto","max_tokens":8,"stream":true,"messages":[{"role":"user","content":"ping"}]}' \
    2>/dev/null | sed -n 's/^data: \({.*}\)$/\1/p' | head -1 \
    | python3 -c 'import json,sys; print(json.load(sys.stdin).get("model",""))' 2>/dev/null)
if [ "${public}" = "auto" ]; then
    echo "  [ok]   stream model=auto"
else
    echo "  [FAIL] stream model=${public:-?} (expected auto)"; fail=1
fi
public=$(curl -s -D - -o /dev/null --max-time 90 "${ROUTER}/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"cheap/auto","max_tokens":4,"messages":[{"role":"user","content":"ping"}]}' \
    2>/dev/null | sed -n 's/^[Xx]-[Rr]oute-[Mm]odel: *\(.*\)\r$/\1/p')
if [ "${public}" = "auto" ]; then
    echo "  [ok]   X-Route-Model: auto"
else
    echo "  [FAIL] X-Route-Model: ${public:-?} (expected auto)"; fail=1
fi

echo "embedding-model (mandatory, always online)"
# The failure has to say why: a bare "[FAIL] embeddings" cost an afternoon on
# 8 Dec 2026, when the same check passed by hand minutes later. curl's own
# message (a timeout, a refused connection) and the assertion it broke are the
# evidence, so neither stderr is discarded here.
#
# And "busy" is not "broken": the embedder is one lane, and a client indexing job
# holds it for minutes (a 2 942-token input takes 150 s). Backpressure is
# llama-swap's to choose, and it has chosen both ways in one day (board,
# 8 Dec 2026): HTTP 429 `concurrency_limit` in 193 us at 14:24, and at 17:55 a
# second request queued behind the first, still unanswered after 20 s. The probe
# therefore retries a 429 a few times, and on a timeout asks llama-swap for the
# embedder's address and reads its slot state: a lane that is processing means
# the service works and is busy, which is `[busy]`, not `[FAIL]`. Only a real
# error (refused, 5xx, wrong model or shape, a timeout with an idle lane) fails.
emb_lane_busy() {
    # True when the embedder is demonstrably working on a request right now.
    local proxy
    proxy=$(curl -fsS --max-time 4 "${SWAP}/running" 2>/dev/null | python3 -c '
import json, sys
try:
    for m in json.load(sys.stdin).get("running", []):
        if m.get("model") == "embedding-model":
            print(m.get("proxy") or "")
            break
except Exception:
    pass
' 2>/dev/null)
    [ -n "${proxy}" ] || return 1
    curl -fsS --max-time 4 "${proxy}/slots" 2>/dev/null | python3 -c '
import json, sys
try:
    sys.exit(0 if any(s.get("is_processing") for s in json.load(sys.stdin)) else 1)
except Exception:
    sys.exit(1)
'
}

emb_err=$(mktemp)
emb_out=""
emb_code=000
for attempt in 1 2 3; do
    emb_out=$(curl -sS --max-time 90 -w '\n%{http_code}' "${ROUTER}/v1/embeddings" \
                     -H 'Content-Type: application/json' \
                     -d '{"model":"embedding-model","input":"ping"}' 2>"${emb_err}")
    emb_code=${emb_out##*$'\n'}
    emb_out=${emb_out%$'\n'*}
    [ "${emb_code}" = "200" ] || [ "${emb_code}" != "429" ] && break
    sleep 4
done
if [ "${emb_code}" = "200" ]; then
    printf '%s' "${emb_out}" | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d.get("model") == "embedding-model", "model=%r" % d.get("model"); print("  dims=%d model=%s" % (len(d["data"][0]["embedding"]), d["model"]))' \
        && { [ "${attempt}" -gt 1 ] && echo "  (attempt ${attempt})" || true; } || { echo "  [FAIL] embeddings: bad response"; fail=1; }
elif [ "${emb_code}" = "429" ]; then
    echo "  [busy] embedding-model is serving another request (HTTP 429 after ${attempt} tries)"
    echo "         the lane is alive and rate limiting - not a failure; re-run to measure it"
elif [ "${emb_code}" = "000" ] && emb_lane_busy; then
    echo "  [busy] embedding-model is serving a long request (no answer within 90 s, lane processing)"
    echo "         the lane is alive and working - not a failure; re-run to measure it"
else
    echo "  [FAIL] embeddings (HTTP ${emb_code}): $(cat "${emb_err}" 2>/dev/null | head -n 2 | tr '\n' ' ')"
    fail=1
fi
rm -f "${emb_err}"

echo "vision"
if curl -fsS --max-time 300 "${ROUTER}/v1/chat/completions" -H 'Content-Type: application/json' \
     -d '{"model":"auto","max_tokens":1,"messages":[{"role":"user","content":[{"type":"text","text":"ok?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg=="}}]}]}' \
     >/dev/null 2>&1; then
    echo "  [ok]   vision accepts image_url"
else
    echo "  [FAIL] vision request"; fail=1
fi

# PNG is decoded in-process (stb_image); WebP/AVIF/HEIC go through an ffmpeg
# subprocess that install.sh provisions. Measured on the board, 9 Dec 2026:
# without ffmpeg this exact request answered 400 in 11 ms with "Failed to load
# image or audio file" while the PNG probe above stayed green — a broken image
# surface the battery could not see.
echo "vision (webp, needs ffmpeg)"
if curl -fsS --max-time 300 "${ROUTER}/v1/chat/completions" -H 'Content-Type: application/json' \
     -d '{"model":"auto","max_tokens":1,"messages":[{"role":"user","content":[{"type":"text","text":"ok?"},{"type":"image_url","image_url":{"url":"data:image/webp;base64,UklGRjwAAABXRUJQVlA4IDAAAADQAQCdASoIAAgAAgA0JaACdLoB+AADsAD+8Oj3/yC5YXXI1/8gP+QH/ID/+PIAAAA="}}]}]}' \
     >/dev/null 2>&1; then
    echo "  [ok]   vision decodes webp"
else
    echo "  [FAIL] vision cannot decode webp - ffmpeg missing (sudo ./install.sh)"; fail=1
fi

if [ "${1:-}" = "--tools" ]; then
    echo "tool calling (9 cases, via the router)"
    if [ -x "${0%/*}/scripts/toolcheck.py" ]; then
        "${0%/*}/scripts/toolcheck.py" --url "${ROUTER}" || fail=1
    else
        python3 "$(dirname "$0")/scripts/toolcheck.py" --url "${ROUTER}" || fail=1
    fi
fi

echo "services"
for u in llama-swap.service llm-router.service; do
    if systemctl is-active --quiet "${u}"; then echo "  [ok]   ${u}"; else echo "  [FAIL] ${u}"; fail=1; fi
done
if systemctl is-active --quiet llama-swap-update.timer; then
    echo "  [ok]   llama-swap-update.timer (next: $(systemctl show -p NextElapseUSecRealtime --value llama-swap-update.timer 2>/dev/null))"
else
    echo "  [warn] llama-swap-update.timer inactive"
fi

echo "system"
free -h | sed 's/^/  /'
awk '{printf "  temp: %.0f C\n", $1/1000}' /sys/class/thermal/thermal_zone0/temp 2>/dev/null

# Both of these are silent performance bugs, not breakage: at swappiness 100 the
# kernel evicts the mmap'd weights to zram mid-run (measured: -9 % decode plus
# 715/492 pages/s of swap I/O), and a stack that swaps cannot be trusted to serve
# at the rates the README quotes.
echo "os tuning"
want=$(sed -n 's/^vm\.swappiness[[:space:]]*=[[:space:]]*//p' \
       /etc/sysctl.d/99-zzz-cheap-llm-stack.conf \
       /etc/sysctl.d/90-cheap-llm-stack.conf 2>/dev/null | head -1)
have=$(cat /proc/sys/vm/swappiness 2>/dev/null)
if [ -n "${want}" ] && [ "${want}" != "${have}" ]; then
    echo "  [warn] vm.swappiness is ${have:-?}, tune.sh wants ${want} - sudo scripts/tune.sh --apply"
else
    echo "  [ok]   vm.swappiness ${have:-?}"
fi
swap_pct=$(awk '/^SwapTotal:/{t=$2} /^SwapFree:/{f=$2} \
                END{if (t>0) printf "%d", (t-f)*100/t; else printf "0"}' /proc/meminfo)
if [ "${swap_pct:-0}" -gt 20 ]; then
    echo "  [warn] swap ${swap_pct}% used - model pages are being evicted"
else
    echo "  [ok]   swap ${swap_pct}% used"
fi

# The routing groups decide what can be resident together. An on-demand tier in
# a group that cannot evict its sibling is how the board reached 100 % zram and
# stopped answering SSH (6 Dec 2026); configcheck pins the invariant offline.
echo "config groups"
if [ -x "${0%/*}/scripts/configcheck.py" ]; then
    python3 "${0%/*}/scripts/configcheck.py" || fail=1
elif [ -f "$(dirname "$0")/scripts/configcheck.py" ]; then
    python3 "$(dirname "$0")/scripts/configcheck.py" || fail=1
else
    echo "  [warn] scripts/configcheck.py not found"
fi

# The kernel on this board has no CONFIG_PSI, so systemd-oomd is not an option:
# earlyoom is the only userspace OOM guard. It is reported, not failed, because
# the stack still serves without it - it just cannot survive a memory storm.
echo "oom protection"
# Read the live cmdline, not the unit file: ExecStart is `/usr/bin/earlyoom
# $EARLYOOM_ARGS`, so the unit never contains "llama-server" - the regex is
# expanded from /etc/default/earlyoom at exec time and only /proc shows it.
oom_pid=$(pgrep -x earlyoom 2>/dev/null | head -n 1)
oom_args=""
if [ -n "${oom_pid}" ]; then
    oom_args=$(tr '\0' ' ' < "/proc/${oom_pid}/cmdline" 2>/dev/null || true)
fi
if [ -z "${oom_pid}" ]; then
    echo "  [warn] earlyoom inactive - a memory storm can freeze the board (sudo ./install.sh)"
elif printf '%s' "${oom_args}" | grep -q -- '--prefer' &&
     printf '%s' "${oom_args}" | grep -q 'llama-server'; then
    echo "  [ok]   earlyoom active, prefers llama-server"
else
    echo "  [warn] earlyoom active but does not prefer llama-server"
fi

exit "${fail}"
