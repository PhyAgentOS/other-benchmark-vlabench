#!/usr/bin/env bash
# DSH / Forge policy Node launcher wrapper:
# 1) Ensures profile weights + offline HF_HOME backbone exist (idempotent fast-path).
# 2) Supports optional dedicated GPU via POLICY_CUDA_VISIBLE_DEVICES.
# 3) Replaces itself with `lerobot_infer` via exec (preserving FORGE_FLOW_ID).
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
skill_root="$(cd -- "$script_dir/.." && pwd)"
profile="${VLABENCH_PROFILE:?VLABENCH_PROFILE must be set in dataflow.yaml}"
python_bin="${PAOS_HOOK_PYTHON:-python3}"

if [[ "$profile" == "pi05" ]]; then
  export VLABENCH_PI05_MODEL_DIR="${VLABENCH_PI05_MODEL_DIR:-$HOME/.PhyAgentOS/weights/vlabench/pi05_primitive_10task/lerobot}"
fi

if [[ "${VLABENCH_SKIP_POLICY_PREPARE:-0}" != "1" ]]; then
  env -u HF_HUB_OFFLINE "$python_bin" -I -B "$skill_root/scripts/prepare.py" \
    --skill-root "$skill_root" \
    --profile "$profile" \
    --skip-assets
fi

if [[ -n "${POLICY_CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$POLICY_CUDA_VISIBLE_DEVICES"
fi

if [[ "${HF_HOME:-}" == "~/"* ]]; then
  export HF_HOME="$HOME/${HF_HOME#\~/}"
fi

exec "${FORGE_RUNTIME_BIN}/lerobot_infer" "$@"
