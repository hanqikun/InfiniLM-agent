"""实验记忆：记录每轮假设、补丁、指标与判定，供后续轮次与报告复用。

存储为 JSONL，一行一个实验，便于增量写入与人工复核。
"""

from __future__ import annotations

import json
import os
import time


class Memory:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.records: list[dict] = []
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            self.records.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass

    def add(self, record: dict) -> None:
        record.setdefault("ts", time.strftime("%Y-%m-%d %H:%M:%S"))
        self.records.append(record)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def summary(self, limit: int = 8) -> str:
        """给 LLM 的精简历史：已尝试方案、结果、失败原因。

        对齐 AccelOpt（Stanford PPL, MLSys 2026）的「slow-fast pair」思想：
        对已接受的实验，输出基线→优化的指标对，帮助下一轮复用成功经验。
        """
        lines = []
        for r in self.records[-limit:]:
            decision = r.get("decision", "?")
            speed = r.get("speedup")
            speed_s = f"{speed:+.1%}" if isinstance(speed, float) else "n/a"
            pair = ""
            if decision == "accept":
                before = r.get("best_decode_before")
                after = r.get("best_decode_after")
                if before and after:
                    pair = f" | slow→fast: {before:.0f}→{after:.0f} tok/s"
            mem = r.get("memory_delta_mb")
            mem_s = f" | memΔ={mem:+.0f}MB" if isinstance(mem, (int, float)) else ""
            lines.append(
                f"- [{decision}] {r.get('exp_id')}: {r.get('title', '')} -> "
                f"speedup={speed_s}{pair}{mem_s} | reason={r.get('reason', '')[:120]}"
            )
        return "\n".join(lines) if lines else "(无历史实验)"

    def failed_titles(self) -> list[str]:
        return [r.get("title", "") for r in self.records
                if r.get("decision") in ("reject", "error")]
