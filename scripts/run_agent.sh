#!/usr/bin/env bash
# 一键运行自主优化闭环。
# 用法: TAG=round9 bash scripts/run_agent.sh [额外 CLI 参数]
set -euo pipefail

cd "$(dirname "$0")/.."

export INFINI_ROOT="${INFINI_ROOT:-/data/infini}"
export LD_LIBRARY_PATH="${INFINI_ROOT}/lib:${LD_LIBRARY_PATH:-}"
export PATH="/usr/local/cuda/bin:${PATH}"
export PYTHONPATH="${PWD}/agent:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

TAG="${TAG:-run_$(date +%Y%m%d_%H%M%S)}"
python3 -m infinilm_agent.cli --config "${CONFIG:-agent/configs/default.json}" \
  run --tag "${TAG}" "$@"
