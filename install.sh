#!/usr/bin/env bash
#
# install.sh - installer for cheap-llm-stack
#              Orange Pi Zero 3W (Allwinner A733: 2x A76 + 6x A55, 12 GB, aarch64)
#
# The stack is deliberately small: one always-resident embedding model and one
# on-demand LLM named "auto", both served by llama-swap on :10001.
#
# It does everything:
#   1. installs build/runtime dependencies
#   2. builds llama.cpp for this exact CPU (CPU-only: no CUDA/Vulkan/NPU)
#   3. installs llama-swap (aarch64 release binary)
#   4. downloads the two GGUF models (resumable)
#   5. installs config, update-runtime.sh and the systemd units/timer
#   6. installs early OOM protection (earlyoom; the kernel has no CONFIG_PSI)
#   7. optionally applies OS-level tuning (see scripts/tune.sh)
#   8. removes files and units belonging to the old router stack
#
# Usage (on the board, passwordless sudo):
#   sudo ./install.sh                  # full install
#   sudo ./install.sh --skip-models    # reinstall binaries/config only
#   sudo ./install.sh --skip-build     # reuse the existing llama.cpp build
#   sudo ./install.sh --skip-swap      # keep the installed llama-swap binary
#   sudo ./install.sh --tune           # also apply sysctl/IO/CPU tuning
#   sudo ./install.sh --prune-models   # delete GGUFs that are not part of the stack
#   sudo ./install.sh --no-restart     # install files but do not restart services
#   sudo ./install.sh --dry-run        # print actions, change nothing
#   sudo ./install.sh --build-only     # only rebuild/install llama.cpp, then exit
#
# Environment overrides:
#   LLAMA_CPP_TAG=v1.0.0  LLAMA_SWAP_VERSION=v284  STACK_DIR=/var/lib/cheap-llm-stack
#
set -euo pipefail

STACK_DIR="${STACK_DIR:-/var/lib/cheap-llm-stack}"
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLAMA_DIR="${STACK_DIR}/llama.cpp"
LLAMA_BUILD_DIR="${STACK_DIR}/.llama-build"
MODELS_DIR="${STACK_DIR}/models"
BIN_DIR="${STACK_DIR}/bin"
CPP_VERSION_FILE="${STACK_DIR}/.llama-cpp-version"
SWAP_VERSION_FILE="${STACK_DIR}/.llama-swap-version"
TAG_EXPLICIT=0
if [ -n "${LLAMA_CPP_TAG:-}" ]; then
    TAG_EXPLICIT=1
else
    LLAMA_CPP_TAG="v1.0.0"
fi
LLAMA_SWAP_VERSION="${LLAMA_SWAP_VERSION:-v284}"
HF_BASE="https://huggingface.co"

SKIP_BUILD=0
SKIP_MODELS=0
SKIP_SWAP=0
SKIP_APT=0
DO_TUNE=0
DRY_RUN=0
PRUNE_MODELS=0
NO_RESTART=0
BUILD_ONLY=0
for arg in "$@"; do
    case "${arg}" in
        --skip-build)   SKIP_BUILD=1 ;;
        --skip-models)  SKIP_MODELS=1 ;;
        --skip-swap)    SKIP_SWAP=1 ;;
        --no-apt)       SKIP_APT=1 ;;
        --tune)         DO_TUNE=1 ;;
        --prune-models) PRUNE_MODELS=1 ;;
        --no-restart)   NO_RESTART=1 ;;
        --build-only)   BUILD_ONLY=1 ;;
        --dry-run)      DRY_RUN=1 ;;
        -h|--help)      sed -n '2,32p' "$0"; exit 0 ;;
        *) echo "unknown option: ${arg}" >&2; exit 2 ;;
    esac
done

log()  { printf '\033[1;32m[install]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[warn]\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31m[error]\033[0m %s\n' "$*" >&2; exit 1; }
run()  { if [ "${DRY_RUN}" = 1 ]; then printf '  + %s\n' "$*"; else "$@"; fi; }

[ "$(id -u)" -eq 0 ] || die "run as root (sudo ./install.sh)"

ARCH="$(uname -m)"
[ "${ARCH}" = "aarch64" ] || warn "architecture is ${ARCH}; the tuning below assumes aarch64/A733"

run mkdir -p "${STACK_DIR}" "${BIN_DIR}" "${MODELS_DIR}"

# ---------------------------------------------------------------------------
# 1. llama.cpp (CPU only — this SoC has no i8mm/SVE and no usable NPU)
# ---------------------------------------------------------------------------
# Measured on this board (llama-bench, LFM2-8B-A1B Q4_0, q8_0 KV, -fa on):
#
#   -march=armv8.2-a+dotprod+fp16   t2: pp512 22.2  tg96 11.7 | t8: pp512 35.0  tg96 9.8
#   GGML_NATIVE=ON (cortex-a76/55)  t2: pp512 22.1  tg96 11.7 | t8: pp512 34.8  tg96 9.8
#   GGML_CPU_KLEIDIAI=ON            t2: pp512 21.8  tg96 11.7 | t8: pp512 33.0  tg96 9.7
#
# So: the explicit arch flag is kept (as fast as -mcpu=native and independent of
# the toolchain's idea of "native"), and KleidiAI is *not* used — its int8
# micro-kernels need i8mm to beat ggml's own repack, and A76 here has none.
# ggml's runtime repack stays enabled: it covers Q4_0/Q8_0/K-quants and is worth
# ~+30 % decode and ~2x prefill on this CPU.
LLAMA_CMAKE_FLAGS=(
    -DCMAKE_BUILD_TYPE=Release
    -DGGML_OPENMP=ON
    -DGGML_NATIVE=OFF
    -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16
    -DGGML_CUDA=OFF
    -DGGML_VULKAN=OFF
    -DGGML_HIP=OFF
    -DLLAMA_CURL=OFF
    -DLLAMA_BUILD_TESTS=OFF
    -DLLAMA_USE_PREBUILT_UI=OFF
    -DLLAMA_BUILD_EXAMPLES=OFF
    -DLLAMA_BUILD_SERVER=ON
    # v1.0.0 links the tools against shared ggml/llama libraries and resolves
    # them through RUNPATH; pin it to $ORIGIN so the binaries run from ${BIN_DIR}.
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
    -DCMAKE_INSTALL_RPATH=\$ORIGIN
)

build_llama() {
    local tag="$1"
    log "Building llama.cpp ${tag} (CPU only, A76/A55: armv8.2-a+dotprod+fp16)..."
    run rm -rf "${LLAMA_DIR}"
    if [[ "${tag}" =~ ^[0-9a-fA-F]{40}$ ]]; then
        run git clone --depth 1 \
            https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
        run git -C "${LLAMA_DIR}" fetch --depth 1 origin "${tag}"
        run git -C "${LLAMA_DIR}" checkout --detach FETCH_HEAD
    else
        run git clone --depth 1 --branch "${tag}" \
            https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
    fi
    run rm -rf "${LLAMA_BUILD_DIR}"
    run mkdir -p "${LLAMA_BUILD_DIR}"
    run cmake -S "${LLAMA_DIR}" -B "${LLAMA_BUILD_DIR}" -G Ninja \
        "${LLAMA_CMAKE_FLAGS[@]}"
    run cmake --build "${LLAMA_BUILD_DIR}" --config Release -j"$(nproc)"
    if compgen -G "${LLAMA_BUILD_DIR}/bin/*.so*" >/dev/null; then
        run sh -c "cp -a '${LLAMA_BUILD_DIR}/bin/'*.so* '${BIN_DIR}/'"
    fi
    run install -m 0755 "${LLAMA_BUILD_DIR}/bin/llama-server" "${BIN_DIR}/llama-server"
    run install -m 0755 "${LLAMA_BUILD_DIR}/bin/llama-bench"  "${BIN_DIR}/llama-bench"
    [ -x "${LLAMA_BUILD_DIR}/bin/llama-cli" ] && \
        run install -m 0755 "${LLAMA_BUILD_DIR}/bin/llama-cli" "${BIN_DIR}/llama-cli"
    run sh -c "echo '${tag}' > '${CPP_VERSION_FILE}'"
}

if [ "${BUILD_ONLY}" = 1 ]; then
    build_llama "${LLAMA_CPP_TAG}"
    exit 0
fi

# ---------------------------------------------------------------------------
# 2. Dependencies
# ---------------------------------------------------------------------------
if [ "${SKIP_APT}" = 1 ]; then
    log "Skipping apt (--no-apt)"
else
    log "Installing build and runtime dependencies..."
    export DEBIAN_FRONTEND=noninteractive
    run apt-get update -y
    run apt-get install -y --no-install-recommends \
        git cmake build-essential ninja-build pkg-config libgomp1 \
        ca-certificates curl tar xz-utils jq procps psmisc
fi

if [ "${SKIP_BUILD}" = 0 ]; then
    installed_tag="$(cat "${CPP_VERSION_FILE}" 2>/dev/null || echo none)"
    server_ok=0
    "${BIN_DIR}/llama-server" --version >/dev/null 2>&1 && server_ok=1
    if [ "${server_ok}" = 1 ] && { [ "${TAG_EXPLICIT}" = 0 ] || [ "${installed_tag}" = "${LLAMA_CPP_TAG}" ]; }; then
        log "llama.cpp ${installed_tag} already installed — skipping build"
    else
        build_llama "${LLAMA_CPP_TAG}"
    fi
else
    [ -x "${BIN_DIR}/llama-server" ] || die "--skip-build given but ${BIN_DIR}/llama-server is missing"
    log "Skipping llama.cpp build (--skip-build)"
fi
"${BIN_DIR}/llama-server" --version 2>&1 | head -1 || true

# ---------------------------------------------------------------------------
# 3. llama-swap (aarch64 release binary)
# ---------------------------------------------------------------------------
if [ "${SKIP_SWAP}" = 1 ]; then
    [ -x "${BIN_DIR}/llama-swap" ] || die "--skip-swap given but ${BIN_DIR}/llama-swap is missing"
    log "Skipping llama-swap install (--skip-swap)"
else
    have_swap="$("${BIN_DIR}/llama-swap" --version 2>/dev/null | grep -oE '[0-9]+' | head -1 || true)"
    if [ ! -x "${BIN_DIR}/llama-swap" ] || [ "${have_swap}" != "${LLAMA_SWAP_VERSION#v}" ]; then
        log "Installing llama-swap ${LLAMA_SWAP_VERSION} (aarch64)..."
        tmp="$(mktemp -d)"
        ver="${LLAMA_SWAP_VERSION#v}"
        url="https://github.com/mostlygeek/llama-swap/releases/download/${LLAMA_SWAP_VERSION}/llama-swap_${ver}_linux_arm64.tar.gz"
        if ! curl -fsSL "${url}" -o "${tmp}/ls.tgz"; then
            rm -rf "${tmp}"
            die "could not download llama-swap from ${url}"
        fi
        tar -xzf "${tmp}/ls.tgz" -C "${tmp}"
        run install -m 0755 "$(find "${tmp}" -type f -name 'llama-swap*' ! -name '*.tgz' | head -1)" "${BIN_DIR}/llama-swap"
        rm -rf "${tmp}"
        run sh -c "echo '${LLAMA_SWAP_VERSION}' > '${SWAP_VERSION_FILE}'"
        "${BIN_DIR}/llama-swap" --version || true
    else
        log "llama-swap ${LLAMA_SWAP_VERSION} already installed"
        [ -s "${SWAP_VERSION_FILE}" ] || run sh -c "echo '${LLAMA_SWAP_VERSION}' > '${SWAP_VERSION_FILE}'"
    fi
fi

# ---------------------------------------------------------------------------
# 4. Models
# ---------------------------------------------------------------------------
fetch() { # repo remote_file local_file
    local repo="$1" remote="$2" local_file="${3:-$2}"
    local out="${MODELS_DIR}/${local_file}"
    if [ -s "${out}" ]; then
        log "  present: ${local_file}"
        return 0
    fi
    log "  fetching ${repo}/${remote} -> ${local_file}"
    run curl -fL --retry 5 --retry-delay 3 --retry-all-errors -C - \
        "${HF_BASE}/${repo}/resolve/main/${remote}" -o "${out}"
}

# The two files config.yaml names, and nothing else.
# auto: Moon-Beam-8B-A1B Q4_K_M (MIT, 8B total / ~1B active MoE, 4.94 GB).
AUTO_MODEL_FILE="Moon-Beam-8B-A1B-Q4_K_M.gguf"
AUTO_MODEL_REPO="tablinum/Moon-Beam-8B-A1B-GGUF"
AUTO_MODEL_REMOTE="Moon-Beam-8B-A1B-Q4_K_M.gguf"
REQUIRED_MODELS=(
    "Qwen3-Embedding-0.6B-Q8_0.gguf"       # embedding-model  (always resident, 1024 dims)
    "${AUTO_MODEL_FILE}"                   # auto             (on demand, ttl 60)
)

config_models() {
    local path="${STACK_DIR}/config.yaml" name
    [ -s "${path}" ] || path="${SRC_DIR}/config.yaml"
    [ -s "${path}" ] || return 1
    sed -n '/^models:[[:space:]]*$/,/^[^[:space:]]/p' "${path}" \
        | grep -oE '\$\{models_dir\}/[^[:space:]]+\.gguf' \
        | sed 's#.*/##' | sort -u
}

if [ "${SKIP_MODELS}" = 0 ]; then
    log "Downloading models into ${MODELS_DIR} (long step, resumes if interrupted)..."
    fetch "Qwen/Qwen3-Embedding-0.6B-GGUF" "Qwen3-Embedding-0.6B-Q8_0.gguf"
    fetch "${AUTO_MODEL_REPO}" "${AUTO_MODEL_REMOTE}" "${AUTO_MODEL_FILE}"
else
    log "Skipping model downloads (--skip-models)"
fi

missing_models=()
for want in "${REQUIRED_MODELS[@]}"; do
    [ -s "${MODELS_DIR}/${want}" ] || missing_models+=("${want}")
done
if [ "${#missing_models[@]}" -gt 0 ]; then
    die "missing model file(s) in ${MODELS_DIR}: ${missing_models[*]}"
fi

if [ "${PRUNE_MODELS}" = 1 ]; then
    keep_list="$(config_models || true)"
    if [ -z "${keep_list}" ]; then
        die "refusing to prune: config.yaml names no model files"
    fi
    log "Pruning models that are not in use..."
    for f in "${MODELS_DIR}"/*.gguf; do
        [ -e "${f}" ] || continue
        keep=0
        for want in ${keep_list}; do
            [ "$(basename "${f}")" = "${want}" ] && keep=1
        done
        if [ "${keep}" = 0 ]; then
            log "  removing $(basename "${f}") ($(du -h "${f}" | cut -f1))"
            run rm -f "${f}"
        fi
    done
fi

# ---------------------------------------------------------------------------
# 5. Config, scripts, systemd; remove the old router stack
# ---------------------------------------------------------------------------
log "Deploying configuration and systemd units..."

place() {
    local mode="$1" src="$2" dst="$3"
    if [ "$(readlink -f "${src}")" = "$(readlink -f "${dst}" 2>/dev/null)" ]; then
        return 0
    fi
    run install -m "${mode}" "${src}" "${dst}"
}

# Old stack units and files: idempotent removal so a board upgraded in place
# converges to the same tree as a fresh install.
systemctl disable --now llm-router.service 2>/dev/null || true
systemctl disable --now llama-swap-update.timer llama-swap-update.service 2>/dev/null || true
run rm -f /etc/systemd/system/llm-router.service \
           /etc/systemd/system/llama-swap-update.service \
           /etc/systemd/system/llama-swap-update.timer
run rm -rf "${STACK_DIR}/router" "${STACK_DIR}/training"
run rm -f "${STACK_DIR}/onnx_sidecar.py" \
           "${STACK_DIR}/benchmark.sh" \
           "${STACK_DIR}/healthcheck.sh" \
           "${STACK_DIR}/update-llama.cpp.sh"
# scripts/: keep only the two files this stack owns, drop every old test/helper.
for f in "${STACK_DIR}"/scripts/*; do
    [ -e "${f}" ] || continue
    case "$(basename "${f}")" in
        tune.sh|warm-embedding.sh) ;;
        *) run rm -f "${f}" ;;
    esac
done

run install -d -m 0755 "${STACK_DIR}/scripts"
place 0644 "${SRC_DIR}/config.yaml"             "${STACK_DIR}/config.yaml"
place 0755 "${SRC_DIR}/install.sh"              "${STACK_DIR}/install.sh"
place 0755 "${SRC_DIR}/update-runtime.sh"       "${STACK_DIR}/update-runtime.sh"
place 0755 "${SRC_DIR}/scripts/tune.sh"         "${STACK_DIR}/scripts/tune.sh"
place 0755 "${SRC_DIR}/scripts/warm-embedding.sh" "${STACK_DIR}/scripts/warm-embedding.sh"
place 0644 "${SRC_DIR}/README.md"               "${STACK_DIR}/README.md"

run install -m 0755 "${SRC_DIR}/systemd/llama-swap.service"             /etc/systemd/system/llama-swap.service
run install -m 0755 "${SRC_DIR}/systemd/cheap-llm-stack-update.service" /etc/systemd/system/cheap-llm-stack-update.service
run install -m 0755 "${SRC_DIR}/systemd/cheap-llm-stack-update.timer"   /etc/systemd/system/cheap-llm-stack-update.timer

if [ "${DO_TUNE}" = 1 ]; then
    log "Applying OS-level tuning..."
    run "${SRC_DIR}/scripts/tune.sh" --apply
else
    log "OS tuning not applied (add --tune, or run ${SRC_DIR}/scripts/tune.sh --check)"
fi

# ---------------------------------------------------------------------------
# 5b. Early OOM protection
# ---------------------------------------------------------------------------
log "Installing early OOM protection (earlyoom)..."
if command -v earlyoom >/dev/null 2>&1; then
    log "earlyoom already installed"
elif [ "${DRY_RUN}" = 1 ]; then
    printf '  + apt-get install -y --no-install-recommends earlyoom\n'
else
    if apt-get install -y --no-install-recommends earlyoom; then
        log "earlyoom installed"
    else
        warn "earlyoom not available; the kernel OOM killer is the only guard left"
    fi
fi
if command -v earlyoom >/dev/null 2>&1 || [ "${DRY_RUN}" = 1 ]; then
    place 0644 "${SRC_DIR}/systemd/earlyoom.default" /etc/default/earlyoom
    run systemctl enable --now earlyoom.service
    run systemctl restart earlyoom.service
fi

run systemctl daemon-reload
if [ "${NO_RESTART}" = 0 ]; then
    run systemctl enable llama-swap.service
    run systemctl enable --now cheap-llm-stack-update.timer
    systemctl reset-failed llama-swap.service 2>/dev/null || true
    run systemctl restart llama-swap.service
    run sleep 2
fi

# ---------------------------------------------------------------------------
# 6. Verify
# ---------------------------------------------------------------------------
if [ "${DRY_RUN}" = 0 ] && [ "${NO_RESTART}" = 0 ]; then
    log "Waiting for llama-swap and the resident embedding model..."
    ok=0
    for _ in $(seq 1 90); do
        if curl -fsS --max-time 10 "http://127.0.0.1:10001/v1/models" >/dev/null 2>&1 \
           && curl -fsS --max-time 120 -H 'Content-Type: application/json' \
                -d '{"model":"embedding-model","input":"warm"}' \
                "http://127.0.0.1:10001/v1/embeddings" >/dev/null 2>&1; then
            ok=1; break
        fi
        sleep 2
    done
    if [ "${ok}" = 1 ]; then
        log "Stack is up; exposed models: $(curl -fsS http://127.0.0.1:10001/v1/models | jq -r '.data[].id' | sort | tr '\n' ' ')"
    else
        warn "Stack did not answer in 180 s. Inspect: journalctl -u llama-swap -n 100"
    fi
fi

log "Install complete."
log "  OpenAI-compatible endpoint:  http://<board>:10001/v1   models: auto, embedding-model"
log "  Health/models (internal):   curl http://127.0.0.1:10001/v1/models"
log "  Update timer:               systemctl list-timers cheap-llm-stack-update.timer"
