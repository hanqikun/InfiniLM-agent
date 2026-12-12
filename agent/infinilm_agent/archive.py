"""跨 run 的变体档案：保留成功与失败的谱系，供 Planner 采样参考。

与 Memory 的区别：Memory 记录"发生了什么"，Archive 记录"有哪些变体可复用"，
包括被拒方案的机制与原因，避免反复生成同类无效改动。
"""

from __future__ import annotations

import json
import os
import time


class Archive:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.records: list[dict] = []
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        self.records.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass

    def add(self, record: dict) -> None:
        record.setdefault("ts", time.strftime("%Y-%m-%d %H:%M:%S"))
        self.records.append(record)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def elites(self, limit: int = 4) -> list[dict]:
        accepted = [r for r in self.records if r.get("decision") == "accept"]
        accepted.sort(key=lambda r: r.get("speedup") or 0, reverse=True)
        return accepted[:limit]

    def failures(self, limit: int = 5) -> list[dict]:
        return [r for r in self.records if r.get("decision") != "accept"][-limit:]

    def summary(self, limit: int = 6) -> str:
        """给 Planner 的档案摘要：可复用的成功机制 + 不要再试的失败模式。"""
        lines = []
        for r in self.elites(2):
            lines.append(
                f"- [elite] {r.get('title', '')} | kind={r.get('kind')} "
                f"speedup={r.get('speedup')} payload={_brief(r.get('payload'))}")
        for r in self.failures(limit):
            lines.append(
                f"- [dead] {r.get('title', '')} | stage={r.get('stage')} "
                f"reason={str(r.get('reason', ''))[:140]}")
        return "\n".join(lines)


def _brief(payload) -> str:
    if not isinstance(payload, dict):
        return "{}"
    keep = {k: payload.get(k) for k in ("extra_args", "files", "rule", "name")
            if payload.get(k)}
    return json.dumps(keep, ensure_ascii=False)[:220]
