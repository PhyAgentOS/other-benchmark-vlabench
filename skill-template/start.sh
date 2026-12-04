#!/usr/bin/env bash
# PAOS start hook: prepare VLABench simulation assets and selected profile weights.
# The Skill bundle contains zero Node source code; Nodes launch via FORGE_RUNTIME_BIN.
set -euo pipefail
bundle_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python="${PAOS_HOOK_PYTHON:-python3}"
exec "$python" -I -B "$bundle_root/scripts/prepare.py" \
  --skill-root "$bundle_root" \
  --profile "${PAOS_SKILL_PROFILE:-smolvla}"
