"""性能诊断：把基准指标与 kernel profile 转成「瓶颈清单」。

诊断输出是 Agent 决策的输入，格式固定，既可读也可机读：
    {
      "bottlenecks": [{"id":..., "evidence":..., "share":..., "candidates":[...]}],
      "metrics": {...},
      "summary": "..."
    }
"""

from __future__ import annotations

import json
import os
import statistics

# 4090 级设备理论带宽（GB/s）；用于估算 memory-bound 下限
_DEVICE_BW_GBPS = 1008.0


def _case_map(results: list[dict]) -> dict:
    return {(r.get("case_tag") or r["tag"]): r for r in results if r.get("ok", True)}


def load_model_bytes(model_dir: str) -> float | None:
    """模型权重总字节数（safetensors 文件求和），用于计算理论下限。"""
    total = 0
    if not os.path.isdir(model_dir):
        return None
    for name in os.listdir(model_dir):
        if name.endswith(".safetensors"):
            total += os.path.getsize(os.path.join(model_dir, name))
    return total or None


def diagnose(baseline: list[dict], profile: dict | None,
             model_dir: str | None = None) -> dict:
    cases = _case_map(baseline)
    metrics = {}
    for tag, r in cases.items():
        metrics[tag] = {
            "ttft_ms": r.get("ttft_ms_mean"),
            "tpot_ms": r.get("tpot_ms_mean"),
            "decode_tok_s": r.get("decode_tok_s"),
            "total_tok_s": r.get("total_tok_s"),
            "gpu_util": r.get("gpu_util_mean"),
            "gpu_mem_mb": r.get("gpu_peak_mb"),
        }

    bottlenecks = []

    # 1) decode 是否显著高于 memory-bound 下限 → launch/框架开销主导
    weights = load_model_bytes(model_dir) if model_dir else None
    if weights and cases:
        floor_ms = weights / (_DEVICE_BW_GBPS * 1e9) * 1000
        for tag, r in cases.items():
            tpot = r.get("tpot_ms_mean")
            if not tpot:
                continue
            ratio = tpot / floor_ms
            if ratio > 2.5:
                bottlenecks.append({
                    "id": "decode_overhead",
                    "evidence": (f"{tag}: TPOT={tpot:.2f}ms vs 权重带宽下限≈{floor_ms:.2f}ms "
                                 f"({ratio:.1f}x)，说明每 step 固定开销（kernel launch / "
                                 f"Python 调度 / 小 kernel 低效）占主导"),
                    "share": round(min(1.0, 1 - 1 / ratio), 3),
                    "candidates": ["cuda_graph", "kernel_fusion", "launch_amp"],
                })
                break

    # 2) GPU 利用率低
    utils = [r.get("gpu_util_mean") for r in cases.values() if r.get("gpu_util_mean") is not None]
    if utils and statistics.fmean(utils) < 55:
        bottlenecks.append({
            "id": "low_gpu_util",
            "evidence": f"平均 GPU 利用率 {statistics.fmean(utils):.1f}%，SM 存在空闲，属于 latency-bound",
            "share": 0.2,
            "candidates": ["cuda_graph", "batch_scheduling", "attention_backend"],
        })

    # 3) 首 token 延迟（prefill 效率）
    for tag, r in cases.items():
        ttft, in_len = r.get("ttft_ms_mean"), r.get("input_len")
        if ttft and in_len and in_len >= 512:
            ms_per_1k = ttft / in_len * 1000
            if ms_per_1k > 60:
                bottlenecks.append({
                    "id": "prefill_slow",
                    "evidence": f"{tag}: TTFT={ttft:.1f}ms for {in_len} tokens "
                                f"({ms_per_1k:.0f} ms/1k tok)",
                    "share": 0.25,
                    "candidates": ["attention_backend", "chunked_prefill", "kernel_fusion"],
                })

    # 4) 量化收益机会（AWQ/Marlin, MLSys 2024）：TPOT 仍显著高于权重带宽下限
    if weights and cases:
        floor_ms = weights / (_DEVICE_BW_GBPS * 1e9) * 1000
        q_ev = []
        for tag, r in cases.items():
            tpot = r.get("tpot_ms_mean")
            if not tpot:
                continue
            ratio = tpot / floor_ms
            if ratio > 1.5:
                q_ev.append(
                    f"{tag}: TPOT={tpot:.2f}ms / 权重带宽下限≈{floor_ms:.2f}ms "
                    f"({ratio:.1f}x)")
        if q_ev:
            bottlenecks.append({
                "id": "quant_opportunity",
                "evidence": ("decode 仍受权重读取影响（" + "; ".join(q_ev) +
                             "）；W4 权重量化（Marlin kernel）把权重读取量降至约 1/4，"
                             "对长上下文/带宽受限场景收益明显，小 batch 小模型需实测验证"),
                "share": 0.15,
                "candidates": ["w4_gptq", "kv_cache_int8"],
            })

    # 5) kernel 级热点（nsys）
    kernels = (profile or {}).get("kernels") or []
    if kernels:
        groups = {"gemm": 0.0, "attention": 0.0, "norm": 0.0, "rope": 0.0,
                  "elementwise": 0.0, "sampling": 0.0, "other": 0.0}
        for k in kernels:
            name = (k.get("name") or "").lower()
            pct = k.get("time_pct") or 0
            if any(t in name for t in ("gemm", "cutlass", "matmul", "cublas")):
                groups["gemm"] += pct
            elif "attn" in name or "attention" in name or "flash" in name or "paged" in name:
                groups["attention"] += pct
            elif "rms" in name or "norm" in name:
                groups["norm"] += pct
            elif "rope" in name or "rotary" in name:
                groups["rope"] += pct
            elif "copy" in name or "elementwise" in name or "cat" in name or "add" in name:
                groups["elementwise"] += pct
            elif "sample" in name or "argmax" in name or "topk" in name:
                groups["sampling"] += pct
            else:
                groups["other"] += pct
        top = max(groups.items(), key=lambda kv: kv[1])
        bottlenecks.append({
            "id": "kernel_hotspot",
            "evidence": "kernel 时间占比: " + ", ".join(
                f"{k}={v:.1f}%" for k, v in sorted(groups.items(), key=lambda kv: -kv[1])
                if v > 0.5),
            "share": round(top[1] / 100.0, 3),
            "candidates": ["kernel_fusion"],
            "top_kernels": kernels[:8],
        })

    summary = _summary(metrics, bottlenecks)
    return {
        "metrics": metrics,
        "bottlenecks": bottlenecks,
        "summary": summary,
        "model_weights_gb": round(weights / 1e9, 3) if weights else None,
    }


def _summary(metrics: dict, bottlenecks: list[dict]) -> str:
    parts = []
    for tag, m in metrics.items():
        parts.append(f"{tag}: TPOT={m['tpot_ms']:.2f}ms, "
                     f"decode={m['decode_tok_s'] if m['decode_tok_s'] else 0:.1f} tok/s, "
                     f"total={m['total_tok_s']:.1f} tok/s")
    head = "; ".join(parts)
    if bottlenecks:
        top = sorted(bottlenecks, key=lambda b: -(b.get("share") or 0))[0]
        return f"{head} | 首要瓶颈: {top['id']} ({top['evidence'][:120]})"
    return head


def to_markdown(diag: dict) -> str:
    lines = ["## 性能诊断", "", "| 用例 | TTFT(ms) | TPOT(ms) | decode tok/s | 总吞吐 tok/s | GPU 利用率 | 显存(MB) |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for tag, m in diag["metrics"].items():
        f = lambda v, nd=1: "-" if v is None else f"{v:.{nd}f}"
        lines.append(f"| {tag} | {f(m['ttft_ms'])} | {f(m['tpot_ms'])} | "
                     f"{f(m['decode_tok_s'])} | {f(m['total_tok_s'])} | "
                     f"{f(m['gpu_util'])} | {f(m['gpu_mem_mb'], 0)} |")
    lines += ["", "### 瓶颈假设", ""]
    for b in sorted(diag["bottlenecks"], key=lambda x: -(x.get("share") or 0)):
        lines.append(f"- **{b['id']}**（权重 {b.get('share', 0):.2f}）：{b['evidence']}")
        lines.append(f"  - 候选方案: {', '.join(b.get('candidates', []))}")
    if diag.get("model_weights_gb"):
        lines.append(f"\n模型权重 {diag['model_weights_gb']} GB。")
    return "\n".join(lines)


def dump(diag: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(diag, f, ensure_ascii=False, indent=2)
