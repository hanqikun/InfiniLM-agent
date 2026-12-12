"""实验报告生成：把 run 目录的产物整理成技术报告所需的证据链。"""

from __future__ import annotations

import json
import os


def render(summary_path: str, out_path: str) -> str:
    with open(summary_path, "r", encoding="utf-8") as f:
        s = json.load(f)

    lines = [
        f"# InfiniLM 自主优化实验报告（{s.get('run_id')}）",
        "",
        f"- 工作分支: `agent/auto`，最佳提交: `{s.get('best_commit')}`",
        f"- 已接受配置: `{(' '.join(s.get('best_config') or [])) or '(无)'}`",
        f"- 迭代轮数: {len(s.get('rounds', []))}",
        "",
        "## 1. 基线性能（当前已接受配置）",
        "",
        f"基线命令参数: `{(' '.join(s.get('best_config') or [])) or '（原始配置，无额外参数）'}`",
        "",
        "| 用例 | TTFT(ms) | TPOT(ms) | decode tok/s | 总吞吐 tok/s | 显存(MB) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for tag, r in s.get("baseline", {}).items():
        f1 = lambda v: "-" if v is None else f"{v:.2f}"
        lines.append(f"| {tag} | {f1(r.get('ttft_ms_mean'))} | {f1(r.get('tpot_ms_mean'))} | "
                     f"{f1(r.get('decode_tok_s'))} | {f1(r.get('total_tok_s'))} | "
                     f"{f1(r.get('gpu_peak_mb'))} |")

    best = s.get("best") or {}
    base = s.get("baseline") or {}
    lines += ["", "## 2. 最佳配置性能", ""]
    if best:
        lines += [
            "| 用例 | decode tok/s | 相对基线 | 显存(MB) | 相对基线 |",
            "| --- | --- | --- | --- | --- |",
        ]
        for tag, r in best.items():
            b = base.get(tag) or {}
            sp = "-"
            if b.get("decode_tok_s") and r.get("decode_tok_s"):
                sp = f"{r['decode_tok_s'] / b['decode_tok_s'] - 1:+.2%}"
            mem = "-"
            if b.get("gpu_peak_mb") and r.get("gpu_peak_mb"):
                mem = f"{r['gpu_peak_mb'] / b['gpu_peak_mb'] - 1:+.2%}"
            lines.append(f"| {tag} | {r.get('decode_tok_s', 0):.1f} | {sp} | "
                         f"{r.get('gpu_peak_mb')} | {mem} |")
    else:
        lines.append("（无可用结果）")

    lines += ["", "## 3. 迭代过程", ""]
    for rnd in s.get("rounds", []):
        lines.append(f"### Round {rnd['round']}")
        lines.append("")
        lines.append("| 实验 | 方案 | 类型 | 阶段 | 结论 | 主用例吞吐变化 | 说明 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for item in rnd.get("hypotheses", []):
            h = item.get("hypothesis", {})
            sp = item.get("speedup")
            sp_s = "-" if sp is None else f"{sp:+.2%}"
            lines.append(f"| {h.get('hid')} | {h.get('title')} | {h.get('kind')} | "
                         f"{item.get('stage')} | {item.get('decision')} | {sp_s} | "
                         f"{str(item.get('reason', ''))[:110]} |")
        lines.append("")

    lines += [
        "## 4. 结论",
        "",
        "接受标准：主用例 decode 吞吐提升 ≥ max(3%, 2×测量噪声)，"
        "bootstrap 95% 下界 > 0，成对 p25 ≥ 0，最差用例回退 ≤ 2%，"
        "显存不出现实质回退；搜索集通过后还必须在未参与筛选的留出负载上不退化。"
        "被接受的优化以配置/提交形式沉淀，"
        "逐条实验的补丁、构建日志、基准 JSON 与规划记录都在本 run 目录下，"
        "可用 `agent/configs/*.json` 复现。",
    ]
    text = "\n".join(lines)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    return text
