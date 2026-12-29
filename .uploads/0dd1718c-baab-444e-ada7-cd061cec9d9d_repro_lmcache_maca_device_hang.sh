#!/usr/bin/env bash
# Self-contained reproducer for the LMCache MetaX/MACA non-zero-device
# REGISTER_KV_CACHE / CUDA IPC hang.
#
# What it does
#   1. Starts a minimal `lmcache server` process (L1, lmcache_driven).
#   2. Starts a minimal engine client (LMCache's built-in server bench client)
#      that allocates a small GPU KV cache on a NON-ZERO device (default cuda:1)
#      and sends REGISTER_KV_CACHE over the same lmcache_driven/CUDA-IPC path
#      used by vLLM's Step5LMCacheConnector.
#   3. On an unpatched LMCache 0.5.x MACA build, the server gets stuck inside
#      REGISTER_KV_CACHE (GPUCacheContext / CudaIPCWrapper device-binding /
#      bind_ringbuf issue) and never logs "Registered KV cache".
#      On a patched build the registration succeeds.
#
# Usage
#   bash repro_lmcache_maca_device_hang.sh
#
# Optional environment variables
#   LMCACHE_REPRO_DEVICE=1       Non-zero GPU index to use for the engine worker
#   LMCACHE_REPRO_TIMEOUT=60     Seconds to wait for engine registration
#   LMCACHE_REPRO_LOG_DIR=DIR    Directory for server.log / engine.log
#   LMCACHE_REPRO_PORT=PORT      Override RPC port (default: random free port)
#   LMCACHE_REPRO_HTTP_PORT=PORT Override HTTP port (default: random free port)
#   LMCACHE_REPRO_PYTHON=PATH    Python interpreter containing torch + lmcache
#
# Exit codes
#   0  BUG REPRODUCED (server stuck / crashed during REGISTER_KV_CACHE)
#   1  NOT REPRODUCED (registration completed; e.g. image already has patch)
#   2  Environment / script setup error
set -uo pipefail

# ---- environment -----------------------------------------------------------
if [ -f /etc/profile.d/99-maca-env.sh ]; then
    # shellcheck source=/dev/null
    . /etc/profile.d/99-maca-env.sh || true
fi
for d in /opt/conda/bin /opt/conda/condabin; do
    if [ -d "$d" ]; then
        case ":${PATH}:" in
            *":${d}:"*) ;;
            *) PATH="${d}:${PATH}" ;;
        esac
    fi
done
export PATH
export PYTHONUNBUFFERED=1
export LMCACHE_DISABLE_BANNER=1
export LMCACHE_TRACK_USAGE=false

PYTHON_BIN="${LMCACHE_REPRO_PYTHON:-}"
if [ -z "$PYTHON_BIN" ]; then
    if command -v python3 >/dev/null 2>&1 && python3 -c 'import torch, lmcache' >/dev/null 2>&1; then
        PYTHON_BIN="$(command -v python3)"
    elif [ -x /opt/conda/bin/python3 ] && /opt/conda/bin/python3 -c 'import torch, lmcache' >/dev/null 2>&1; then
        PYTHON_BIN="/opt/conda/bin/python3"
    elif [ -x /opt/conda/bin/python ] && /opt/conda/bin/python -c 'import torch, lmcache' >/dev/null 2>&1; then
        PYTHON_BIN="/opt/conda/bin/python"
    fi
fi
if [ -z "$PYTHON_BIN" ] || [ ! -x "$PYTHON_BIN" ]; then
    echo "ERROR: cannot find a Python with torch + lmcache (set LMCACHE_REPRO_PYTHON)" >&2
    exit 2
fi

LOG_DIR="${LMCACHE_REPRO_LOG_DIR:-$PWD/lmcache_maca_hang_logs/$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$LOG_DIR" || { echo "ERROR: cannot create log dir: $LOG_DIR" >&2; exit 2; }
SERVER_LOG="$LOG_DIR/server.log"
ENGINE_LOG="$LOG_DIR/engine.log"
ENV_INFO="$LOG_DIR/environment.txt"

SERVER_PID=""
cleanup() {
    trap - EXIT INT TERM
    if [ -n "${SERVER_PID:-}" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill -TERM "$SERVER_PID" 2>/dev/null || true
        for _ in $(seq 1 20); do
            kill -0 "$SERVER_PID" 2>/dev/null || break
            sleep 0.2
        done
        if kill -0 "$SERVER_PID" 2>/dev/null; then
            kill -KILL "$SERVER_PID" 2>/dev/null || true
        fi
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

echo "============================================================"
echo " LMCache MACA device-binding REGISTER_KV_CACHE reproducer"
echo " log dir: $LOG_DIR"
echo "============================================================"

# ---- inspect installed lmcache / torch ------------------------------------
"$PYTHON_BIN" - >"$ENV_INFO" 2>"$LOG_DIR/env.err" <<'PY'
import importlib.util
import pathlib
import sys
try:
    import torch
except Exception as exc:
    print(f"torch_import_error={exc}")
    sys.exit(1)
try:
    import lmcache
except Exception as exc:
    print(f"lmcache_import_error={exc}")
    sys.exit(1)

root = pathlib.Path(lmcache.__file__).resolve().parent
ipc = root / "v1" / "platform" / "cuda" / "ipc_wrapper.py"
ctx = root / "v1" / "platform" / "cuda" / "cache_context.py"
ipc_txt = ipc.read_text(encoding="utf-8", errors="ignore") if ipc.exists() else ""
ctx_txt = ctx.read_text(encoding="utf-8", errors="ignore") if ctx.exists() else ""
patched = (
    "MetaX/MACA: IPC handle attach" in ipc_txt
    or "MetaX/MACA: set the IPC target device before attach" in ipc_txt
    or "MetaX/MACA: the MP server runs each worker's registration" in ctx_txt
)
print(f"python={sys.executable}")
print(f"lmcache_root={root}")
print(f"lmcache_version={getattr(lmcache, '__version__', 'unknown')}")
print(f"torch_version={getattr(torch, '__version__', 'unknown')}")
try:
    print(f"torch_device_type={torch.cuda.get_device_name(0) if torch.cuda.device_count() else 'none'}")
except Exception as exc:
    print(f"device_info_error={exc}")
print(f"device_count={torch.cuda.device_count()}")
print(f"patched_markers={'yes' if patched else 'no'}")
PY
ENV_RC=$?
cat "$ENV_INFO"
if [ "$ENV_RC" -ne 0 ]; then
    echo "ERROR: failed to import torch/lmcache:" >&2
    cat "$LOG_DIR/env.err" >&2 || true
    exit 2
fi

DEVICE_COUNT="$(sed -n 's/^device_count=//p' "$ENV_INFO" | tail -n 1)"
PATCHED="$(sed -n 's/^patched_markers=//p' "$ENV_INFO" | tail -n 1)"
if ! [[ "${DEVICE_COUNT:-}" =~ ^[0-9]+$ ]] || [ "${DEVICE_COUNT:-0}" -lt 2 ]; then
    echo "ERROR: need at least 2 visible GPU devices to reproduce the non-zero-device bug (found ${DEVICE_COUNT:-unknown})." >&2
    echo "       Run in the multi-GPU pipeline/image with all MACA devices visible." >&2
    exit 2
fi
if [ "$PATCHED" = "yes" ]; then
    echo "WARNING: installed LMCache already contains MetaX/MACA patch markers;"
    echo "         this unpatched-path reproducer is expected NOT to reproduce the hang."
fi

DEVICE="${LMCACHE_REPRO_DEVICE:-1}"
if ! [[ "$DEVICE" =~ ^[0-9]+$ ]] || [ "$DEVICE" -le 0 ] || [ "$DEVICE" -ge "$DEVICE_COUNT" ]; then
    echo "ERROR: LMCACHE_REPRO_DEVICE must be a non-zero device < $DEVICE_COUNT (got '$DEVICE')" >&2
    exit 2
fi
TIMEOUT="${LMCACHE_REPRO_TIMEOUT:-60}"

pick_port() {
    "$PYTHON_BIN" - <<'PY'
import socket
s = socket.socket()
s.bind(("127.0.0.1", 0))
print(s.getsockname()[1])
s.close()
PY
}
PORT="${LMCACHE_REPRO_PORT:-$(pick_port)}"
HTTP_PORT="${LMCACHE_REPRO_HTTP_PORT:-$(pick_port)}"
if [ "$PORT" = "$HTTP_PORT" ]; then
    HTTP_PORT="$(pick_port)"
fi
RPC_URL="tcp://127.0.0.1:${PORT}"
HTTP_URL="http://127.0.0.1:${HTTP_PORT}"
echo "Using lmcache device: cuda:${DEVICE} (device_count=${DEVICE_COUNT})"
echo "LMCache server: rpc=${RPC_URL} http=${HTTP_URL}"

# ---- 1) start LMCache server ----------------------------------------------
echo "[1/3] Starting lmcache server ..."
"$PYTHON_BIN" -m lmcache.cli.main server \
    --host 127.0.0.1 --port "$PORT" \
    --http-host 127.0.0.1 --http-port "$HTTP_PORT" \
    --l1-size-gb 1 --l1-use-lazy \
    --eviction-policy LRU --eviction-trigger-watermark 0.8 --eviction-ratio 0.2 \
    --chunk-size 256 --supported-transfer-mode lmcache_driven \
    --max-workers 4 --max-gpu-workers 4 --max-cpu-workers 4 \
    >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!
echo "      server pid=$SERVER_PID -> $SERVER_LOG"

# wait for both RPC and HTTP ports
wait_port() {
    "$PYTHON_BIN" - "$1" <<'PY'
import socket, sys, time
port = int(sys.argv[1])
deadline = time.time() + 15
while time.time() < deadline:
    try:
        s = socket.create_connection(("127.0.0.1", port), timeout=0.5)
        s.close()
        sys.exit(0)
    except OSError:
        time.sleep(0.1)
sys.exit(1)
PY
}
READY=0
for _ in $(seq 1 120); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "ERROR: lmcache server exited during startup:" >&2
        tail -n 60 "$SERVER_LOG" >&2 || true
        exit 2
    fi
    if wait_port "$PORT" && wait_port "$HTTP_PORT"; then
        READY=1
        break
    fi
    sleep 0.5
done
if [ "$READY" != "1" ]; then
    echo "ERROR: lmcache server did not become ready within 60s:" >&2
    tail -n 60 "$SERVER_LOG" >&2 || true
    exit 2
fi
echo "      lmcache server is ready"

# ---- 2) start minimal engine client ---------------------------------------
ENGINE_PY="$LOG_DIR/repro_engine.py"
cat >"$ENGINE_PY" <<'PY'
import os
import sys

import torch

# Match the real vLLM worker import order: lmcache/platform modules are
# imported before the worker selects its GPU device.
import lmcache

print(
    f"[engine] lmcache={lmcache.__file__} version={getattr(lmcache, '__version__', 'unknown')}",
    flush=True,
)
dev = int(os.environ["LMCACHE_REPRO_DEVICE"])
print(f"[engine] torch.cuda.set_device({dev})", flush=True)
torch.cuda.set_device(dev)
print(
    f"[engine] current_device={torch.cuda.current_device()} "
    f"device_count={torch.cuda.device_count()}",
    flush=True,
)
sys.argv = [
    "lmcache", "bench", "server",
    "--rpc-url", os.environ["LMCACHE_REPRO_RPC_URL"],
    "--url", os.environ["LMCACHE_REPRO_HTTP_URL"],
    "--mode", "gpu",
    "--transfer-mode", "lmcache_driven",
    "--tp-size", "1",
    "--num-tokens", "256",
    "--num-blocks", "64",
    "--block-size", "16",
    "--kvcache-shape-spec", "(2,64,16,8,128):float16:4",
    "--start", "0", "--end", "1",
]
from lmcache.cli.main import main  # noqa: E402

main()
PY
echo "[2/3] Starting minimal engine client on cuda:${DEVICE} (timeout ${TIMEOUT}s) ..."
LMCACHE_REPRO_DEVICE="$DEVICE" \
LMCACHE_REPRO_RPC_URL="$RPC_URL" \
LMCACHE_REPRO_HTTP_URL="$HTTP_URL" \
timeout -k 5s "${TIMEOUT}s" "$PYTHON_BIN" "$ENGINE_PY" >"$ENGINE_LOG" 2>&1
ENGINE_RC=$?
echo "      engine client exited with rc=$ENGINE_RC"

# ---- 3) inspect server / engine outcome -----------------------------------
sleep 0.5
SERVER_ALIVE=no
if kill -0 "$SERVER_PID" 2>/dev/null; then SERVER_ALIVE=yes; fi
REGISTERED_LINES="$(grep -a -c 'Registered KV cache' "$SERVER_LOG" 2>/dev/null || true)"
if ! [[ "${REGISTERED_LINES:-}" =~ ^[0-9]+$ ]]; then REGISTERED_LINES=0; fi
SERVER_REACHED="$(grep -a -c 'KV layer groups' "$SERVER_LOG" 2>/dev/null || true)"
if ! [[ "${SERVER_REACHED:-}" =~ ^[0-9]+$ ]]; then SERVER_REACHED=0; fi
CLIENT_ALLOCATED="$(grep -a -c 'Allocated .* GPU tensors on cuda:' "$ENGINE_LOG" 2>/dev/null || true)"
if ! [[ "${CLIENT_ALLOCATED:-}" =~ ^[0-9]+$ ]]; then CLIENT_ALLOCATED=0; fi

echo "[3/3] Result"
echo "------------------------------------------------------------"
echo "server_alive_after_engine_exit=$SERVER_ALIVE"
echo "server_registered_kv_cache_log_lines=$REGISTERED_LINES"
echo "server_reached_kv_layer_groups_log_lines=$SERVER_REACHED"
echo "engine_allocated_kv_cache_log_lines=$CLIENT_ALLOCATED"
echo "engine_timeout_rc=$ENGINE_RC"
echo "server.log: $SERVER_LOG"
echo "engine.log: $ENGINE_LOG"
echo "------------------------------------------------------------"
echo "----- server.log (tail) -----"
tail -n 40 "$SERVER_LOG" || true
echo "----- engine.log (tail) -----"
tail -n 40 "$ENGINE_LOG" || true
echo "------------------------------------------------------------"

if [ "$REGISTERED_LINES" -ge 1 ]; then
    echo "RESULT: NOT REPRODUCED (REGISTER_KV_CACHE completed; see server.log)"
    exit 1
fi

if [ "$SERVER_REACHED" -ge 1 ] || [ "$CLIENT_ALLOCATED" -ge 1 ]; then
    if [ "$SERVER_ALIVE" = "yes" ]; then
        echo "RESULT: BUG REPRODUCED — LMCache server is hung during REGISTER_KV_CACHE"
        echo "        (no 'Registered KV cache' log; server still alive after engine timeout/error)"
    else
        echo "RESULT: BUG REPRODUCED — LMCache server crashed during REGISTER_KV_CACHE"
    fi
    exit 0
fi

echo "RESULT: NOT REPRODUCED — registration path was not reached (see logs; likely setup/config issue)"
exit 1
