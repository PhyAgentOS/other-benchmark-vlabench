#!/usr/bin/env bash
# Self-contained relocatable launcher for the PAOS `vlabench_benchmark` Node.
#
# Layout inside `vlabench_benchmark-<version>-linux-x86_64.tar.gz`:
#   vlabench_benchmark/
#   ├── vlabench_benchmark          # this script (0755)
#   ├── app/
#   │   ├── main.py
#   │   ├── config.py
#   │   ├── result.py
#   │   ├── _core/
#   │   ├── bench_tool/
#   │   └── adapters/
#   └── runtime/
#       ├── verify.py
#       └── env/
#           ├── .python-version
#           ├── pyproject.toml
#           ├── uv.lock
#           ├── python/             # bundled standalone CPython 3.12 (when --bundle-env)
#           └── venv/               # bundled relocatable venv (when --bundle-env)
#
# Supported CLI flags:
#   --check-env        Verify runtime imports (and optional assets dir) and exit.
#   --require-assets   Used with --check-env to also verify VLABench obj/ & scenes/.
#   --prepare          Ensure unbundled uv venv is synced (no-op if bundled) and exit.
set -euo pipefail

NODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="${NODE_ROOT}/app"
RUNTIME_DIR="${NODE_ROOT}/runtime"
ENV_DIR="${RUNTIME_DIR}/env"

# Isolate from host Python site-packages and Conda/venv overrides.
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP PYTHONUSERBASE CONDA_PREFIX VIRTUAL_ENV || true
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1

# Default headless EGL rendering on Linux unless caller explicitly selects osmesa/glfw.
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

# Prepend bundled standalone Python lib directory if present (for libpython3.12.so).
if [[ -d "${ENV_DIR}/python" ]]; then
  while IFS= read -r libdir; do
    export LD_LIBRARY_PATH="${libdir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  done < <(find "${ENV_DIR}/python" -maxdepth 3 -type d -name lib 2>/dev/null || true)
fi

resolve_python() {
  if [[ -x "${ENV_DIR}/venv/bin/python" ]]; then
    echo "${ENV_DIR}/venv/bin/python"
    return 0
  fi

  # Fallback for --unbundled archives: create a content-addressed cache venv via uv.
  if ! command -v uv >/dev/null 2>&1; then
    echo "[vlabench_benchmark] ERROR: bundled venv not found and 'uv' is not in PATH." >&2
    return 1
  fi

  local lock_hash="nolock"
  if [[ -f "${ENV_DIR}/uv.lock" ]]; then
    lock_hash="$(sha256sum "${ENV_DIR}/uv.lock" 2>/dev/null | awk '{print substr($1,1,16)}' || shasum -a 256 "${ENV_DIR}/uv.lock" | awk '{print substr($1,1,16)}')"
  fi
  local cache_root="${XDG_CACHE_HOME:-${HOME}/.cache}/phyagentos/vlabench_benchmark/${lock_hash}"
  local venv_dir="${cache_root}/venv"
  local stamp="${venv_dir}/.synced"

  if [[ ! -x "${venv_dir}/bin/python" || ! -f "${stamp}" ]]; then
    mkdir -p "${cache_root}"
    local sync_args=(sync --project "${ENV_DIR}" --no-dev)
    if [[ -f "${ENV_DIR}/uv.lock" ]]; then
      sync_args+=(--frozen)
    fi
    UV_PROJECT_ENVIRONMENT="${venv_dir}" uv "${sync_args[@]}" >&2
    touch "${stamp}"
  fi
  echo "${venv_dir}/bin/python"
}

MODE="run"
CHECK_ARGS=()
PASSTHROUGH=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check-env)
      MODE="check"
      shift
      ;;
    --require-assets)
      CHECK_ARGS+=("--require-assets")
      shift
      ;;
    --prepare)
      MODE="prepare"
      shift
      ;;
    *)
      PASSTHROUGH+=("$1")
      shift
      ;;
  esac
done

PYTHON_BIN="$(resolve_python)"

if [[ "${MODE}" == "prepare" ]]; then
  echo "[vlabench_benchmark] runtime ready: ${PYTHON_BIN}"
  exit 0
fi

if [[ "${MODE}" == "check" ]]; then
  exec "${PYTHON_BIN}" -s -u "${RUNTIME_DIR}/verify.py" --app-dir "${APP_DIR}" "${CHECK_ARGS[@]}" "${PASSTHROUGH[@]}"
fi

exec "${PYTHON_BIN}" -s -u "${APP_DIR}/main.py" "${PASSTHROUGH[@]}"
