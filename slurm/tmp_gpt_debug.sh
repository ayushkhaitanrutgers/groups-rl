#!/usr/bin/env bash
set -euo pipefail

cd ~

echo "Compute node: $(hostname)"

ENV_DIR="/scratch/ak2530/conda/envs/gpt-oss"
PYTHON="$ENV_DIR/bin/python"

if [ ! -x "$PYTHON" ]; then
  echo "Missing Python at $PYTHON" >&2
  exit 1
fi

echo "=== python (no extra env) ==="
"$PYTHON" - <<'PY'
import sys
print(sys.version)
PY

echo "=== python with GCC/GLIBC env ==="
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

"$PYTHON" - <<'PY'
import sys
print(sys.version)
PY

if [ -x "$HOME/run-with-glibc-2.27.sh" ]; then
  echo "=== python via run-with-glibc-2.27.sh ==="
  "$HOME/run-with-glibc-2.27.sh" "$PYTHON" - <<'PY'
import sys
print(sys.version)
PY
fi
