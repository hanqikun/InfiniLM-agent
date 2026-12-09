"""Agent 工具集：构建、基准测试、性能剖析、正确性验证。

所有工具都以「结构化结果」返回，便于写入实验记忆和喂给 LLM。
"""

from __future__ import annotations

import json
import os
import re
import statistics
import time

from .config import AgentConfig
from .env import LocalRunner


class ToolBox:
    def __init__(self, cfg: AgentConfig, run_dir: str):
        self.cfg = cfg
        self.run_dir = run_dir
        env = {
            "INFINI_ROOT": cfg.infini_root,
            "PATH": f"{cfg.cuda_path}:{os.environ.get('PATH', '')}",
            "LD_LIBRARY_PATH": f"{cfg.infini_root}/lib:" + os.environ.get("LD_LIBRARY_PATH", ""),
            "PIP_INDEX_URL": "https://mirrors.aliyun.com/pypi/simple/",
            "PYTHONUNBUFFERED": "1",
        }
        self.sh = LocalRunner(cfg.workdir, env=env)

    def logs(self, name: str) -> str:
        return os.path.join(self.run_dir, "logs", name)

    # ---------------- 构建 ----------------
    def build(self, timeout: int | None = None) -> dict:
        script = os.path.join(self.cfg.workdir, self.cfg.build.script)
        if not os.path.isfile(script):
            return {"ok": False, "error": f"构建脚本不存在: {self.cfg.build.script}"}
        r = self.sh.run(
            ["bash", script],
            timeout=timeout or self.cfg.build.timeout_s,
            log_path=self.logs("build.log"),
        )
        check = self.cfg.build.check_cmd.format(
            workdir=self.cfg.workdir, infini_root=self.cfg.infini_root)
        rc = self.sh.run(check, timeout=180)
        errors = _extract_errors(r.out + "\n" + r.err)
        return {
            "ok": r.ok and rc.ok,
            "rc": r.rc,
            "import_ok": rc.ok,
            "duration_s": round(r.duration_s, 1),
            "errors": errors,
            "tail": r.tail(20),
        }

    # ---------------- 基准 ----------------
    def bench(self, tag: str, case: dict, extra: list[str] | None = None) -> dict:
        out = os.path.join(self.run_dir, "bench", f"{tag}_{case['tag']}.json")
        args = [
            self.cfg.python, "bench/harness.py",
            "--model", self.cfg.bench.model,
            "--device", self.cfg.bench.device,
            "--dtype", self.cfg.bench.dtype,
            "--batch-size", str(case["batch_size"]),
            "--input-len", str(case["input_len"]),
            "--output-len", str(case["output_len"]),
            "--repeat", str(self.cfg.bench.repeat),
            "--warmup", str(self.cfg.bench.warmup),
            "--tag", tag,
            "--out", out,
            *(extra or []),
        ]
        r = self.sh.run(args, timeout=1800,
                        log_path=self.logs(f"bench_{tag}_{case['tag']}.log"))
        if not r.ok or not os.path.isfile(out):
            return {"tag": tag, "case": case, "ok": False,
                    "error": r.tail(20)}
        with open(out, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["ok"] = True
        return data

    def bench_all(self, tag: str, extra: list[str] | None = None) -> list[dict]:
        return [self.bench(tag, c, extra) for c in self.cfg.bench.cases]

    # ---------------- Profiling ----------------
    def profile(self, case: dict, seconds: int = 60) -> dict:
        """nsys 采集 kernel 级耗时；若不可用则退化为 step 时序统计。"""
        if self._has("nsys"):
            out_base = os.path.join(self.run_dir, "prof", f"nsys_{case['tag']}")
            os.makedirs(os.path.dirname(out_base), exist_ok=True)
            args = [
                "nsys", "profile", "-t", "cuda,nvtx", "-o", out_base, "--force-overwrite", "true",
                "--capture-range", "cudaProfilerApi",
                self.cfg.python, "bench/harness.py",
                "--model", self.cfg.bench.model,
                "--batch-size", str(case["batch_size"]),
                "--input-len", str(case["input_len"]),
                "--output-len", str(case["output_len"]),
                "--repeat", "1", "--warmup", "1",
                "--out", os.path.join(self.run_dir, "prof", f"{case['tag']}.json"),
            ]
            r = self.sh.run(args, timeout=1200,
                            log_path=self.logs(f"nsys_{case['tag']}.log"))
            stats = self._nsys_stats(out_base + ".nsys-rep")
            if stats:
                return {"ok": True, "source": "nsys", "kernels": stats}
        # 退化：用 step 时序
        data = self.bench(f"prof_{int(time.time())}", case)
        steps = [s for run in data.get("step_ms_all", []) for s in run]
        return {
            "ok": data.get("ok", False),
            "source": "step_timing",
            "step_ms_median": statistics.median(steps) if steps else None,
            "step_ms_p90": sorted(steps)[int(len(steps) * 0.9)] if steps else None,
        }

    def _nsys_stats(self, rep: str) -> list[dict]:
        r = self.sh.run(
            ["nsys", "stats", rep, "--report", "cuda_gpu_kern_sum",
             "--format", "csv", "--force-export", "true"],
            timeout=600, log_path=self.logs("nsys_stats.log"))
        if not r.ok:
            return []
        rows = []
        for line in r.out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3 or parts[0].startswith("Time"):
                continue
            m = re.match(r"([\d.]+)", parts[0])
            if not m:
                continue
            rows.append({"time_pct": float(m.group(1)),
                         "total_ms": _num(parts[1]),
                         "count": _num(parts[2]),
                         "name": parts[-1][:90]})
        return rows[:15]

    def _has(self, exe: str) -> bool:
        if not hasattr(self, "_cache"):
            self._cache = {}
        if exe not in self._cache:
            self._cache[exe] = self.sh.run(["which", exe], timeout=20).ok
        return self._cache[exe]

    # ---------------- 正确性 ----------------
    def correctness(self, tag: str) -> dict:
        """贪心解码固定输出，与基线做前缀一致性比对。"""
        out = os.path.join(self.run_dir, "correct", f"{tag}.json")
        r = self.sh.run(
            [self.cfg.python, "bench/correctness.py",
             "--model", self.cfg.bench.model,
             "--out", out],
            timeout=900, log_path=self.logs(f"correct_{tag}.log"))
        if not r.ok or not os.path.isfile(out):
            return {"ok": False, "error": r.tail(20)}
        with open(out, "r", encoding="utf-8") as f:
            return json.load(f)


def _num(s: str):
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


_ERR_PAT = re.compile(
    r"(error:|Error:|fatal error|undefined reference|Traceback|FAILED|No such file)",
    re.IGNORECASE)


def _extract_errors(text: str, limit: int = 12) -> list[str]:
    hits = []
    for line in text.splitlines():
        if _ERR_PAT.search(line):
            hits.append(line[:300])
            if len(hits) >= limit:
                break
    return hits
