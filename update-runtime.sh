#!/usr/bin/env bash
#
# update-runtime.sh - update llama.cpp and llama-swap when upstream has moved,
# then prove the stack still answers with tools and embeddings.
#
# Run weekly by cheap-llm-stack-update.timer (Sun 03:00) or by hand:
#   sudo ./update-runtime.sh                              # both, llama.cpp master
#   sudo ./update-runtime.sh --llama-cpp-only
#   sudo ./update-runtime.sh --llama-swap-only
#   sudo LLAMA_CPP_SOURCE=release ./update-runtime.sh     # newest release tag
#   sudo LLAMA_CPP_TAG=v1.0.0 ./update-runtime.sh         # one exact ref
#
# The build is delegated to install.sh --build-only so the compile flags can
# never drift between a first install and an update. The old bin/ is copied to
# .build-backup first; if the new runtime fails to start or fails the functional
# gate, it is restored automatically and the failed upstream id is recorded so
# the next Sunday does not rebuild the same broken tip.
#
# Verification is functional, not just /health:
#   * llama-swap must serve /v1/models with exactly auto + embedding-model;
#   * embedding-model must return a 1024-dim vector;
#   * auto must emit a real OpenAI tool_calls entry for a tool-shaped request
#     (a broken chat-template parser silently turns calls into plain text).
#
set -euo pipefail

STACK_DIR="${STACK_DIR:-/var/lib/cheap-llm-stack}"
VERSION_FILE="${STACK_DIR}/.llama-cpp-version"
SWAP_VERSION_FILE="${STACK_DIR}/.llama-swap-version"
BROKEN_FILE="${STACK_DIR}/.llama-cpp-broken"
SWAP_BROKEN_FILE="${STACK_DIR}/.llama-swap-broken"
BACKUP_DIR="${STACK_DIR}/.build-backup"
LLAMA_SWAP_PORT="${LLAMA_SWAP_PORT:-10001}"
LLAMA_CPP_SOURCE="${LLAMA_CPP_SOURCE:-master}"
CPP_REPO="ggml-org/llama.cpp"
CPP_URL="https://github.com/${CPP_REPO}.git"
SWAP_REPO="mostlygeek/llama-swap"

DO_CPP=1
DO_SWAP=1
for arg in "$@"; do
    case "${arg}" in
        --llama-cpp-only)  DO_SWAP=0 ;;
        --llama-swap-only) DO_CPP=0 ;;
        -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
        *) echo "unknown option: ${arg}" >&2; exit 2 ;;
    esac
done

short() { printf '%s' "${1:0:9}"; }
log()   { printf '\033[1;32m[update]\033[0m %s\n' "$*"; }
warn()  { printf '\033[1;33m[warn]\033[0m %s\n' "$*"; }
die()   { printf '\033[1;31m[error]\033[0m %s\n' "$*" >&2; exit 1; }

[ "$(id -u)" -eq 0 ] || die "run as root (sudo $0)"
[ -x "${STACK_DIR}/bin/llama-server" ] || die "${STACK_DIR}/bin/llama-server missing; run install.sh first"
[ -x "${STACK_DIR}/bin/llama-swap" ] || die "${STACK_DIR}/bin/llama-swap missing; run install.sh first"
[ -x "${STACK_DIR}/install.sh" ] || die "${STACK_DIR}/install.sh missing; run install.sh first"

current_cpp="$(cat "${VERSION_FILE}" 2>/dev/null || echo none)"

swap_version_of() {
    if [ -s "${SWAP_VERSION_FILE}" ]; then
        cat "${SWAP_VERSION_FILE}"
        return 0
    fi
    local v
    v="$("${STACK_DIR}/bin/llama-swap" --version 2>/dev/null | grep -oE '[0-9]+' | head -1 || true)"
    if [ -n "${v}" ]; then printf 'v%s' "${v}"; else printf 'none'; fi
}

current_swap="$(swap_version_of)"

resolve_cpp_target() {
    if [ -n "${LLAMA_CPP_TAG:-}" ]; then
        printf '%s' "${LLAMA_CPP_TAG}"
    elif [ "${LLAMA_CPP_SOURCE}" = "release" ]; then
        curl -fsSL --max-time 30 "https://api.github.com/repos/${CPP_REPO}/releases/latest" \
            | jq -r '.tag_name'
    elif [ "${LLAMA_CPP_SOURCE}" = "master" ]; then
        git ls-remote "${CPP_URL}" master | awk 'NR==1{print $1}'
    else
        die "LLAMA_CPP_SOURCE must be 'master' or 'release' (got '${LLAMA_CPP_SOURCE}')"
    fi
}

resolve_swap_target() {
    curl -fsSL --max-time 30 "https://api.github.com/repos/${SWAP_REPO}/releases/latest" \
        | jq -r '.tag_name'
}

wait_swap() {
    for _ in $(seq 1 "${1:-90}"); do
        curl -fsS --max-time 3 "http://127.0.0.1:${LLAMA_SWAP_PORT}/v1/models" >/dev/null 2>&1 && return 0
        sleep 2
    done
    return 1
}

probe_embedding() {
    curl -fsS --max-time 180 -H 'Content-Type: application/json' \
        -d '{"model":"embedding-model","input":"warm"}' \
        "http://127.0.0.1:${LLAMA_SWAP_PORT}/v1/embeddings" \
        | jq -e '.data[0].embedding | length == 1024' >/dev/null
}

probe_models() {
    local ids
    ids="$(curl -fsS --max-time 10 "http://127.0.0.1:${LLAMA_SWAP_PORT}/v1/models" \
        | jq -r '.data[].id' | sort | tr '\n' ' ')"
    [ "${ids}" = "auto embedding-model " ]
}

probe_tool() {
    local payload response
    payload='{"model":"auto","messages":[{"role":"user","content":"Manda un messaggio su Telegram dicendo che arrivo alle 20."}],"tools":[{"type":"function","function":{"name":"telegram_send_message","description":"Send a text message to the user on Telegram.","parameters":{"type":"object","properties":{"text":{"type":"string","description":"Message text"}},"required":["text"]}}}],"tool_choice":"auto","temperature":0.6,"max_tokens":400,"seed":1234,"reasoning_budget_tokens":32}'
    response="$(curl -fsS --max-time 900 -H 'Content-Type: application/json' \
        -d "${payload}" "http://127.0.0.1:${LLAMA_SWAP_PORT}/v1/chat/completions")" || return 1
    printf '%s' "${response}" \
        | jq -e '.choices[0].message.tool_calls[0].function.name == "telegram_send_message"' >/dev/null
}

verify_stack() {
    probe_models || { warn "model list is not exactly auto + embedding-model"; return 1; }
    probe_embedding || { warn "embedding probe failed"; return 1; }
    probe_tool || { warn "tool-call probe failed"; return 1; }
    return 0
}

backup_build() {
    rm -rf "${BACKUP_DIR}.tmp"
    mkdir -p "${BACKUP_DIR}.tmp"
    cp -a "${STACK_DIR}/bin" "${BACKUP_DIR}.tmp/bin"
    printf '%s\n' "${current_cpp}" > "${BACKUP_DIR}.tmp/llama-cpp-version"
    printf '%s\n' "${current_swap}" > "${BACKUP_DIR}.tmp/llama-swap-version"
    rm -rf "${BACKUP_DIR}"
    mv "${BACKUP_DIR}.tmp" "${BACKUP_DIR}"
}

restore_build() {
    [ -d "${BACKUP_DIR}/bin" ] || return 1
    rm -rf "${STACK_DIR:?}/bin"
    cp -a "${BACKUP_DIR}/bin" "${STACK_DIR}/bin"
    [ -f "${BACKUP_DIR}/llama-cpp-version" ] && cp -a "${BACKUP_DIR}/llama-cpp-version" "${VERSION_FILE}"
    [ -f "${BACKUP_DIR}/llama-swap-version" ] && cp -a "${BACKUP_DIR}/llama-swap-version" "${SWAP_VERSION_FILE}"
    return 0
}

cpp_target=""
swap_target=""

if [ "${DO_CPP}" = 1 ]; then
    cpp_target="$(resolve_cpp_target)" || die "cannot resolve llama.cpp target"
    [ "${#cpp_target}" -gt 0 ] || die "empty llama.cpp target"
fi
if [ "${DO_SWAP}" = 1 ]; then
    swap_target="$(resolve_swap_target)" || die "cannot resolve llama-swap latest release"
    [ -n "${swap_target}" ] || die "empty llama-swap target"
fi

need_cpp=0
need_swap=0
if [ "${DO_CPP}" = 1 ] && [ "${cpp_target}" != "${current_cpp}" ]; then
    if [ -f "${BROKEN_FILE}" ] && [ "$(cat "${BROKEN_FILE}")" = "${cpp_target}" ]; then
        warn "llama.cpp $(short "${cpp_target}") is the commit that broke the last build; staying on $(short "${current_cpp}")"
    else
        need_cpp=1
    fi
fi
if [ "${DO_SWAP}" = 1 ] && [ "${swap_target}" != "${current_swap}" ]; then
    if [ -f "${SWAP_BROKEN_FILE}" ] && [ "$(cat "${SWAP_BROKEN_FILE}")" = "${swap_target}" ]; then
        warn "llama-swap ${swap_target} is the release that broke the last build; staying on ${current_swap}"
    else
        need_swap=1
    fi
fi

log "llama.cpp installed $(short "${current_cpp}") upstream $(short "${cpp_target:-skipped}")"
log "llama-swap installed ${current_swap} latest ${swap_target:-skipped}"
if [ "${need_cpp}" = 0 ] && [ "${need_swap}" = 0 ]; then
    log "already up to date"
    exit 0
fi

was_active=0
systemctl is-active --quiet llama-swap.service && was_active=1

log "backing up bin/ to ${BACKUP_DIR}"
backup_build

if [ "${need_cpp}" = 1 ]; then
    log "rebuilding llama.cpp $(short "${cpp_target}") (this takes ~20-40 min on this board)"
    if LLAMA_CPP_TAG="${cpp_target}" "${STACK_DIR}/install.sh" --build-only; then
        built="$("${STACK_DIR}/bin/llama-server" --version 2>&1 | head -n1 || true)"
        log "llama.cpp build ok: ${built:-$(cat "${VERSION_FILE}" 2>/dev/null)}"
    else
        warn "llama.cpp build failed - keeping $(short "${current_cpp}")"
        printf '%s\n' "${cpp_target}" > "${BROKEN_FILE}"
        restore_build || true
        exit 1
    fi
fi

if [ "${need_swap}" = 1 ]; then
    log "installing llama-swap ${swap_target}"
    tmp="$(mktemp -d)"
    ver="${swap_target#v}"
    url="https://github.com/${SWAP_REPO}/releases/download/${swap_target}/llama-swap_${ver}_linux_arm64.tar.gz"
    if ! curl -fsSL --max-time 300 "${url}" -o "${tmp}/ls.tgz"; then
        rm -rf "${tmp}"
        warn "could not download llama-swap ${swap_target}; keeping ${current_swap}"
        printf '%s\n' "${swap_target}" > "${SWAP_BROKEN_FILE}"
        exit 1
    fi
    tar -xzf "${tmp}/ls.tgz" -C "${tmp}"
    newbin="$(find "${tmp}" -type f -name 'llama-swap*' ! -name '*.tgz' | head -1 || true)"
    if [ -z "${newbin}" ] || ! "${newbin}" --version >/dev/null 2>&1; then
        rm -rf "${tmp}"
        warn "downloaded llama-swap ${swap_target} does not run; keeping ${current_swap}"
        printf '%s\n' "${swap_target}" > "${SWAP_BROKEN_FILE}"
        restore_build || true
        exit 1
    fi
    install -m 0755 "${newbin}" "${STACK_DIR}/bin/llama-swap"
    printf '%s\n' "${swap_target}" > "${SWAP_VERSION_FILE}"
    rm -rf "${tmp}"
    log "llama-swap ${swap_target} installed: $("${STACK_DIR}/bin/llama-swap" --version 2>&1 | head -n1 || true)"
fi

log "restarting llama-swap"
systemctl restart llama-swap.service
if ! wait_swap 90; then
    warn "llama-swap did not come back; restoring the previous runtime"
    restore_build || die "no backup in ${BACKUP_DIR}; check journalctl -u llama-swap"
    [ "${need_cpp}" = 1 ] && printf '%s\n' "${cpp_target}" > "${BROKEN_FILE}"
    [ "${need_swap}" = 1 ] && printf '%s\n' "${swap_target}" > "${SWAP_BROKEN_FILE}"
    systemctl restart llama-swap.service || true
    wait_swap 90 || die "llama-swap did not come back even on the previous runtime"
    die "rolled back to $(short "${current_cpp}") / ${current_swap}"
fi

log "verifying stack (models, embedding, tool call)"
if ! verify_stack; then
    warn "verification failed; retrying once"
    sleep 5
    if ! verify_stack; then
        warn "still failing; restoring the previous runtime"
        restore_build || die "no backup in ${BACKUP_DIR}; cannot roll back"
        [ "${need_cpp}" = 1 ] && printf '%s\n' "${cpp_target}" > "${BROKEN_FILE}"
        [ "${need_swap}" = 1 ] && printf '%s\n' "${swap_target}" > "${SWAP_BROKEN_FILE}"
        systemctl restart llama-swap.service || die "restart failed after rollback"
        wait_swap 90 || die "llama-swap did not come back after the rollback"
        verify_stack || warn "previous runtime also failed verification; inspect journalctl -u llama-swap"
        die "rolled back to $(short "${current_cpp}") / ${current_swap}"
    fi
fi

[ "${need_cpp}" = 1 ] && rm -f "${BROKEN_FILE}"
[ "${need_swap}" = 1 ] && rm -f "${SWAP_BROKEN_FILE}"
log "update complete and verified"
exit 0
