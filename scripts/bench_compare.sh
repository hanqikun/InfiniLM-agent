#!/usr/bin/env bash
# 基线 vs 优化配置 对照基准。
# 用法: bash scripts/bench_compare.sh [输出目录]
# 环境变量: MODEL(默认 /data/models/Qwen2.5-0.5B-Instruct), REPEAT(默认 5)
set -euo pipefail

MODEL="${MODEL:-/data/models/Qwen2.5-0.5B-Instruct}"
REPEAT="${REPEAT:-5}"
OUT="${1:-bench_results}"
PY="${PYTHON:-python3}"
export LD_LIBRARY_PATH="${INFINI_ROOT:-/data/infini}/lib:${LD_LIBRARY_PATH:-}"

mkdir -p "$OUT/baseline" "$OUT/optimized"
CASES=("1 128 128 bs1" "8 128 128 bs8" "1 1024 64 prefill")

for variant in baseline optimized; do
  extra=""
  [ "$variant" = "optimized" ] && extra="--enable-graph"
  for c in "${CASES[@]}"; do
    set -- $c
    "$PY" bench/harness.py --model "$MODEL" --device cuda --dtype bfloat16 \
      --batch-size "$1" --input-len "$2" --output-len "$3" \
      --repeat "$REPEAT" --warmup 1 --tag "${variant}_$4" \
      --out "$OUT/$variant/$4.json" $extra > "$OUT/$variant/$4.log" 2>&1
  done
done

"$PY" - "$OUT" <<'PY'
import json, os, sys
out = sys.argv[1]
rows = ["| 用例 | 基线 decode tok/s | 优化 decode tok/s | 提升 | 基线显存(MB) | 优化显存(MB) |",
        "| --- | --- | --- | --- | --- | --- |"]
for tag in ("bs1", "bs8", "prefill"):
    b = json.load(open(os.path.join(out, "baseline", tag + ".json")))
    o = json.load(open(os.path.join(out, "optimized", tag + ".json")))
    gain = o["decode_tok_s"] / b["decode_tok_s"] - 1
    rows.append(f"| {tag} | {b['decode_tok_s']:.1f} | {o['decode_tok_s']:.1f} | "
                f"{gain:+.2%} | {b['gpu_peak_mb']} | {o['gpu_peak_mb']} |")
table = "\n".join(rows)
open(os.path.join(out, "compare.md"), "w", encoding="utf-8").write(
    "# 基线 vs CUDA Graph 优化\n\n" + table + "\n")
print(table)
PY
