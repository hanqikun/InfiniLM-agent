#!/usr/bin/env bash
# InfiniLM 增量构建脚本（Agent 调用，保证构建命令唯一、可复现）。
#
# 环境：
#   INFINI_ROOT 指向已安装的 InfiniRT/InfiniOps/InfiniCCL 前缀
#   xmake 2.9.x（Ubuntu/Debian 发行版包）或 3.x 均可（见 xmake.lua 兼容分支）
set -euo pipefail

cd "$(dirname "$0")/.."

export XMAKE_ROOT="${XMAKE_ROOT:-y}"
export INFINI_ROOT="${INFINI_ROOT:-/data/infini}"
export PATH="/usr/local/cuda/bin:${PATH}"
export LD_LIBRARY_PATH="${INFINI_ROOT}/lib:${LD_LIBRARY_PATH:-}"
export PYBIND11_INCLUDE="${PYBIND11_INCLUDE:-$(python3 -c 'import pybind11;print(pybind11.get_include())')}"
export PYTHON_INCLUDE_DIR="${PYTHON_INCLUDE_DIR:-$(python3 -c 'import sysconfig;print(sysconfig.get_paths()["include"])')}"

JOBS="${JOBS:-16}"
# 与 InfiniOps / PyTorch（NGC 镜像）保持一致的 C++ ABI，默认 ABI=1。
CXX11_ABI="${CXX11_ABI:-1}"

xmake f -y -m release --cxx11-abi="${CXX11_ABI}"

xmake build -j "${JOBS}" infinilm_runtime
xmake build -j "${JOBS}" _infinilm
xmake install infinilm_runtime
xmake install _infinilm

echo "BUILD_OK"
