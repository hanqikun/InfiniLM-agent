#!/usr/bin/env bash
# 多配置对照基准：系统比较 bf16 基线、CUDA Graph、Graph+max_batch、W4 量化、W4+Graph。
# 用法: bash scripts/bench_compare.sh [输出目录]
# 环境变量:
#   MODEL       默认 /data/models/Qwen2.5-0.5B-Instruct
#   QUANT_MODEL 默认 /data/models/Qwen2.5-0.5B-Instruct-GPTQ-Int4
#   REPEAT      默认 5（取值中位数更稳）
#   PYTHON      默认 python3
# 输出: <out>/<config>/<case>.json + <out>/compare.md
set -euo pipefail

MODEL="${MODEL:-/data/models/Qwen2.5-0.5B-Instruct}"
QUANT_MODEL="${QUANT_MODEL:-/data/models/Qwen2.5-0.5B-Instruct-GPTQ-Int4}"
REPEAT="${REPEAT:-5}"
OUT="${1:-bench_results}"
PY="${PYTHON:-python3}"

export INFINI_ROOT="${INFINI_ROOT:-/data/infini}"
export LD_LIBRARY_PATH="${INFINI_ROOT}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${PWD}/python:${PYTHONPATH:-}"

mkdir -p "$OUT"
CASES=("1 128 128 bs1" "8 128 128 bs8" "1 1024 64 prefill")

# 配置矩阵: "name|model|extra_args"（extra 会按空格拆成独立参数）
CONFIGS=(
  "bf16|${MODEL}|"
  "bf16_graph|${MODEL}|--enable-graph"
  "bf16_graph_maxbs16|${MODEL}|--enable-graph --max-batch-size 16"
  "w4|${QUANT_MODEL}|"
  "w4_graph|${QUANT_MODEL}|--enable-graph"
)

for cfg in "${CONFIGS[@]}"; do
  IFS='|' read -r name model extra <<< "$cfg"
  mkdir -p "$OUT/$name"
  for c in "${CASES[@]}"; do
    set -- $c
    echo "[$name] case=$4 bs=$1 in=$2 out=$3 ..."
    # shellcheck disable=SC2086
    "$PY" bench/harness.py --model "$model" --device cuda --dtype bfloat16 \
      --batch-size "$1" --input-len "$2" --output-len "$3" \
      --repeat "$REPEAT" --warmup 1 --tag "${name}_$4" \
      --out "$OUT/$name/$4.json" $extra > "$OUT/$name/$4.log" 2>&1 \
      || echo "  WARN: $name/$4 失败，详见 $OUT/$name/$4.log"
  done
done

"$PY" - "$OUT" "$REPEAT" <<'PY'
import json, os, sys
out, repeat = sys.argv[1], sys.argv[2]
configs = sorted(d for d in os.listdir(out)
                 if os.path.isdir(os.path.join(out, d)))
cases = ["bs1", "bs8", "prefill"]
data = {}
for cfg in configs:
    data[cfg] = {}
    for c in cases:
        p = os.path.join(out, cfg, c + ".json")
        if os.path.isfile(p):
            try:
                data[cfg][c] = json.load(open(p))
            except Exception:
                pass
base = data.get("bf16", {})
hdr = ("| 配置 | " + " | ".join(f"{c} tok/s" for c in cases)
       + " | " + " | ".join(f"{c} 显存MB" for c in cases) + " |")
sep = "|" + "---|" * (1 + 2 * len(cases))
rows = [hdr, sep]
for cfg in configs:
    cells = [cfg]
    for c in cases:
        v = data[cfg].get(c)
        if v and v.get("decode_tok_s"):
            b = base.get(c, {}).get("decode_tok_s")
            gain = f" ({v['decode_tok_s'] / b - 1:+.1%})" if b else ""
            cells.append(f"{v['decode_tok_s']:.1f}{gain}")
        else:
            cells.append("-")
    for c in cases:
        v = data[cfg].get(c)
        cells.append(f"{v['gpu_peak_mb']:.0f}" if v and v.get("gpu_peak_mb") else "-")
    rows.append("| " + " | ".join(cells) + " |")
table = "\n".join(rows)
md = (f"# 多配置对照（repeat={repeat}）\n\n"
      "提升百分比相对 bf16 基线。显存为峰值 GPU 占用。\n\n" + table + "\n")
open(os.path.join(out, "compare.md"), "w", encoding="utf-8").write(md)
print(table)
PY
echo "对比表已写入 $OUT/compare.md"
