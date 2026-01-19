#!/usr/bin/env bash
set -euo pipefail

cd ~

echo "Compute node: $(hostname)"

cat > "$HOME/bin/gpt-server" <<'SCRIPT'
#!/usr/bin/env bash
set -euo pipefail

ENV_DIR="/scratch/ak2530/conda/envs/gpt-oss"
PYTHON="$ENV_DIR/bin/python"
if [ ! -x "$PYTHON" ]; then
  echo "Missing Python at $PYTHON. Expected conda env in /scratch/ak2530/conda/envs/gpt-oss." >&2
  exit 1
fi

export PATH="$ENV_DIR/bin:$PATH"

# Hook GCC and GLIBC from home.
GCC_HOME="$HOME/opt/gcc-11.1.0"
GLIBC_HOME="$HOME/opt/glibc-2.27"

if [ -d "$GCC_HOME" ]; then
  export PATH="$GCC_HOME/bin:$PATH"
  export CC="$GCC_HOME/bin/gcc"
  export CXX="$GCC_HOME/bin/g++"
  export LIBRARY_PATH="$GCC_HOME/lib64:$GCC_HOME/lib:${LIBRARY_PATH:-}"
fi

LD_PATHS=""
if [ -d "$GLIBC_HOME" ]; then
  LD_PATHS="$GLIBC_HOME/lib:$GLIBC_HOME/lib64"
fi
if [ -d "$GCC_HOME" ]; then
  LD_PATHS="${LD_PATHS:+$LD_PATHS:}$GCC_HOME/lib64:$GCC_HOME/lib"
fi
if [ -n "$LD_PATHS" ]; then
  export LD_LIBRARY_PATH="$LD_PATHS:${LD_LIBRARY_PATH:-}"
fi

# Cache and offline settings.
export HF_HOME="/scratch/ak2530/hf"
export TRANSFORMERS_CACHE="/scratch/ak2530/hf"
export HF_HUB_CACHE="/scratch/ak2530/hf"
export HF_DATASETS_CACHE="/scratch/ak2530/hf"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

# Model location.
export GPT_SERVER_MODEL_DIR="/scratch/ak2530/models/gpt-oss-20b"

# Default to CPU unless overridden.
: "${GPT_SERVER_FORCE_CPU:=1}"
if [ "$GPT_SERVER_FORCE_CPU" = "1" ]; then
  export CUDA_VISIBLE_DEVICES=""
fi

RUN_WITH_GLIBC="$HOME/run-with-glibc-2.27.sh"
if [ -x "$RUN_WITH_GLIBC" ]; then
  exec "$RUN_WITH_GLIBC" "$PYTHON" "$HOME/.gpt_server.py" "$@"
fi

exec "$PYTHON" "$HOME/.gpt_server.py" "$@"
SCRIPT

chmod +x "$HOME/bin/gpt-server"

if ! command -v gpt-server >/dev/null 2>&1; then
  echo "gpt-server is not on PATH; current PATH is:"
  echo "$PATH"
fi

# Start server
gpt-server > "$HOME/gpt-server.log" 2>&1 &
SERVER_PID=$!

health_check() {
  local py_cmd
  if command -v python >/dev/null 2>&1; then
    py_cmd=python
  else
    py_cmd=python3
  fi
  "$py_cmd" - <<'PY'
import sys
import urllib.request
try:
    urllib.request.urlopen("http://127.0.0.1:5000/health", timeout=2).read()
    sys.exit(0)
except Exception:
    sys.exit(1)
PY
}

ready=0
start=$SECONDS
timeout=300
while [ $((SECONDS - start)) -lt $timeout ]; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "gpt-server exited early"
    tail -n 50 "$HOME/gpt-server.log" || true
    exit 1
  fi
  if health_check; then
    ready=1
    break
  fi
  sleep 5
done

if [ "$ready" -ne 1 ]; then
  echo "gpt-server did not become ready within ${timeout}s"
  tail -n 50 "$HOME/gpt-server.log" || true
  exit 1
fi

echo "gpt response:"
if command -v gpt >/dev/null 2>&1; then
  gpt 'what is the capital of namibia?'
else
  "$HOME/bin/gpt" 'what is the capital of namibia?'
fi

kill "$SERVER_PID" 2>/dev/null || true
wait "$SERVER_PID" 2>/dev/null || true
