#!/usr/bin/env bash
# InfiniLM 增量构建脚本（Agent 调用，保证构建命令唯一、可复现）。
#
# 环境要求：
#   INFINI_ROOT 指向已安装的 InfiniRT/InfiniOps 前缀
#   PATH 包含 CUDA nvcc
set -euo pipefail

cd "$(dirname "$0")/.."

export INFINI_ROOT="${INFINI_ROOT:-/data/infini}"
export PATH="/usr/local/cuda/bin:${PATH}"
export LD_LIBRARY_PATH="${INFINI_ROOT}/lib:${LD_LIBRARY_PATH:-}"
export INFINILM_CXX11_ABI=0

JOBS="${JOBS:-16}"

# 首次构建需要生成 xmake 配置；已存在时该命令是幂等的
xmake f -y -m release --cxx11-abi=0 --capability-profile=release >/dev/null

xmake build -j "${JOBS}" _infinilm infinilm_runtime
xmake install _infinilm infinilm_runtime

echo "BUILD_OK"
