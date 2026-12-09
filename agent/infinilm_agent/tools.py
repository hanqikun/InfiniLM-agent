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
        # import 校验的输出单独落盘（构建日志里没有它），便于排查构建成功但
        # 运行时 import 失败的情况（xmake install 产物位置 / 符号缺失等）。
        rc = self.sh.run(check, timeout=180, log_path=self.logs("build_check.log"))
        errors = _extract_errors(r.out + "\n" + r.err + "\n" + rc.out + "\n" + rc.err)
        return {
            "ok": r.ok and rc.ok,
            "rc": r.rc,
            "import_ok": rc.ok,
            "import_rc": rc.rc,
            "duration_s": round(r.duration_s, 1),
            "errors": errors,
            "tail": r.tail(20),
            "import_tail": rc.tail(25),
        }

    # ---------------- 基准 ----------------
    def bench(self, tag: str, case: dict, extra: list[str] | None = None) -> dict:
        full_tag = f"{tag}_{case['tag']}"
        out = os.path.join(self.run_dir, "bench", f"{full_tag}.json")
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
            "--tag", full_tag,
            "--out", out,
            *(extra or []),
        ]
        r = self.sh.run(args, timeout=1800,
                        log_path=self.logs(f"bench_{full_tag}.log"))
        if not r.ok or not os.path.isfile(out):
            return {"tag": full_tag, "case": case["tag"], "ok": False,
                    "error": r.tail(20)}
        with open(out, "r", encoding="utf-8") as f:
            data = json.load(f)
        # harness 的 tag 参数只写进 JSON，这里强制用「实验_用例」保证唯一
        data["tag"] = full_tag
        data["case"] = case["tag"]
        data["case_tag"] = case["tag"]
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
    def correctness(self, tag: str, reference: str | None = None) -> dict:
        """贪心解码固定提示词；给出 reference 时逐 token 与基线比对。

        判定口径：每条用例取公共前缀长度 / 较短输出长度，要求最差用例
        >= 0.5 且均值 >= 0.9（bf16 数值微扰可能改变个别 argmax，但不允许
        输出整体跑偏）。
        """
        out = os.path.join(self.run_dir, "correct", f"{tag}.json")
        r = self.sh.run(
            [self.cfg.python, "bench/correctness.py",
             "--model", self.cfg.bench.model,
             "--out", out],
            timeout=900, log_path=self.logs(f"correct_{tag}.log"))
        if not r.ok or not os.path.isfile(out):
            return {"ok": False, "error": r.tail(20)}
        with open(out, "r", encoding="utf-8") as f:
            data = json.load(f)
        if reference and os.path.isfile(reference):
            with open(reference, "r", encoding="utf-8") as f:
                ref = json.load(f)
            ratios = []
            for cur, base in zip(data.get("cases", []), ref.get("cases", [])):
                cur_ids, base_ids = cur.get("token_ids", []), base.get("token_ids", [])
                common = 0
                for a, b in zip(cur_ids, base_ids):
                    if a != b:
                        break
                    common += 1
                ratios.append(common / max(1, min(len(cur_ids), len(base_ids))))
            if ratios:
                data["reference_match"] = [round(x, 3) for x in ratios]
                data["ok"] = min(ratios) >= 0.5 and statistics.fmean(ratios) >= 0.9
            else:
                data["ok"] = False
                data["error"] = "正确性输出为空"
        else:
            data["ok"] = True
        return data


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
