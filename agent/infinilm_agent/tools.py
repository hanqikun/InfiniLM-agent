"""Agent 工具集：构建、基准测试、性能剖析、正确性验证。

所有工具都以「结构化结果」返回，便于写入实验记忆和喂给 LLM。
"""

from __future__ import annotations

import csv
import json
import os
import random
import re
import statistics
import time
import platform
import shutil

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
            "JOBS": str(cfg.build.jobs),
        }
        self.sh = LocalRunner(cfg.workdir, env=env)

    def logs(self, name: str) -> str:
        return os.path.join(self.run_dir, "logs", name)

    # ---------------- 硬件与工作负载环境 ----------------
    def hardware(self) -> dict:
        gpu = self.sh.run([
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits"], timeout=20)
        memory_mb = None
        if os.path.isfile("/proc/meminfo"):
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        memory_mb = int(line.split()[1]) // 1024
                        break
        disk = shutil.disk_usage(self.cfg.workdir)
        model_config = {}
        config_path = os.path.join(self.cfg.bench.model, "config.json")
        if os.path.isfile(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            for key in ("model_type", "num_hidden_layers", "hidden_size",
                        "num_attention_heads", "num_key_value_heads", "torch_dtype"):
                if key in raw:
                    model_config[key] = raw[key]
        return {
            "platform": platform.platform(), "cpu_count": os.cpu_count(),
            "memory_mb": memory_mb,
            "disk_free_gb": round(disk.free / 1e9, 2),
            "gpu_raw": gpu.out.strip(), "gpu_query_ok": gpu.ok,
            "target_model": self.cfg.bench.model, "target_model_config": model_config,
            "planner_model": self.cfg.llm.server_model or self.cfg.llm.model,
            "single_gpu_sequential_planner": self.cfg.llm.managed_server,
        }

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
    def bench(self, tag: str, case: dict, extra: list[str] | None = None,
              repeat: int | None = None) -> dict:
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
            "--repeat", str(self.cfg.bench.repeat if repeat is None else repeat),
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

    def bench_all(self, tag: str, extra: list[str] | None = None,
                  cases: list[dict] | None = None) -> list[dict]:
        return [self.bench(tag, c, extra) for c in (cases or self.cfg.bench.cases)]

    def paired_all(self, tag: str, extra: list[str] | None = None,
                   baseline: "ToolBox | None" = None,
                   baseline_extra: list[str] | None = None,
                   repeat: int | None = None,
                   cases: list[dict] | None = None) -> list[dict]:
        base = baseline or self
        return [self.paired(tag, case, extra, base, baseline_extra, repeat=repeat)
                for case in (cases or self.cfg.bench.cases)]

    def paired(self, tag: str, case: dict, extra: list[str] | None,
               baseline: "ToolBox", baseline_extra: list[str] | None,
               repeat: int | None = None) -> dict:
        """候选与当前最佳版本在独立进程中交错测量，交换先后顺序。"""
        base_samples, cand_samples, raw_tags = [], [], []
        for i in range(repeat or self.cfg.bench.ab_repeat):
            jobs = [("base", baseline, baseline_extra),
                    ("candidate", self, extra)]
            if i % 2:
                jobs.reverse()
            for role, tools, args in jobs:
                run_tag = f"{tag}_{case['tag']}_{role}{i}"
                result = tools.bench(run_tag, case, args, repeat=1)
                if not result.get("ok"):
                    return {"tag": f"{tag}_{case['tag']}", "case_tag": case["tag"],
                            "ok": False, "error": f"{role}: {result.get('error')}"}
                raw_tags.append(run_tag)
                (base_samples if role == "base" else cand_samples).append(result)
        candidate = _summarize_samples(cand_samples)
        base = _summarize_samples(base_samples)
        candidate.update({
            "tag": f"{tag}_{case['tag']}", "case": case["tag"],
            "case_tag": case["tag"], "ok": True,
            "ab": _compare_samples(base_samples, cand_samples, raw_tags),
            "ab_baseline": base,
        })
        return candidate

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
                "--repeat", "1", "--warmup", "1", "--profile-range",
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
        for parts in csv.reader(r.out.splitlines()):
            parts = [p.strip() for p in parts]
            if len(parts) < 3 or parts[0].startswith("Time"):
                continue
            m = re.match(r"([\d.]+)", parts[0])
            if not m:
                continue
            total_ns = _num(parts[1])
            rows.append({"time_pct": float(m.group(1)),
                         "total_ms": total_ns / 1e6 if total_ns is not None else None,
                         "count": _num(parts[2]),
                         "name": parts[-1][:160]})
        return rows[:15]

    def _has(self, exe: str) -> bool:
        if not hasattr(self, "_cache"):
            self._cache = {}
        if exe not in self._cache:
            self._cache[exe] = self.sh.run(["which", exe], timeout=20).ok
        return self._cache[exe]

    # ---------------- 正确性 ----------------
    def correctness(self, tag: str, reference: str | None = None,
                    extra: list[str] | None = None) -> dict:
        """贪心解码固定提示词；给出 reference 时逐 token 与基线比对。

        判定口径：每条用例必须与基线至少有 correctness_prefix 个逐 token
        一致的输出前缀；不能用平均相似度掩盖单个用例跑偏。
        """
        out = os.path.join(self.run_dir, "correct", f"{tag}.json")
        r = self.sh.run(
            [self.cfg.python, "bench/correctness.py",
             "--model", self.cfg.bench.model,
             "--device", self.cfg.bench.device, "--dtype", self.cfg.bench.dtype,
             "--out", out, *(extra or [])],
            timeout=900, log_path=self.logs(f"correct_{tag}.log"))
        if not r.ok or not os.path.isfile(out):
            return {"ok": False, "error": r.tail(20)}
        with open(out, "r", encoding="utf-8") as f:
            data = json.load(f)
        if reference and os.path.isfile(reference):
            with open(reference, "r", encoding="utf-8") as f:
                ref = json.load(f)
            ratios, prefixes = [], []
            for cur, base in zip(data.get("cases", []), ref.get("cases", [])):
                cur_ids, base_ids = cur.get("token_ids", []), base.get("token_ids", [])
                common = 0
                for a, b in zip(cur_ids, base_ids):
                    if a != b:
                        break
                    common += 1
                prefixes.append(common)
                ratios.append(common / max(1, min(len(cur_ids), len(base_ids))))
            if ratios:
                required = self.cfg.thresholds.correctness_prefix
                data["reference_match"] = [round(x, 3) for x in ratios]
                data["common_prefixes"] = prefixes
                data["required_prefix"] = required
                data["ok"] = all(x >= required for x in prefixes)
                if not data["ok"]:
                    data["error"] = f"逐 token 公共前缀 {prefixes}，要求每条 >= {required}"
            else:
                data["ok"] = False
                data["error"] = "正确性输出为空"
        else:
            data["ok"] = True
        return data


def _sample_value(result: dict, key: str) -> float | None:
    samples = result.get("run_samples") or []
    if samples:
        return samples[0].get(key)
    return result.get(key)


def _summarize_samples(results: list[dict]) -> dict:
    decode = [_sample_value(r, "decode_tok_s") for r in results]
    tpot = [_sample_value(r, "tpot_ms") for r in results]
    ttft = [_sample_value(r, "ttft_ms") for r in results]
    total = [_sample_value(r, "total_tok_s") for r in results]
    decode = [x for x in decode if x is not None]
    tpot = [x for x in tpot if x is not None]
    ttft = [x for x in ttft if x is not None]
    total = [x for x in total if x is not None]
    last = results[-1]
    return {
        "batch_size": last.get("batch_size"), "input_len": last.get("input_len"),
        "output_len": last.get("output_len"), "config": last.get("config"),
        "decode_tok_s": statistics.fmean(decode) if decode else None,
        "decode_tok_s_median": statistics.median(decode) if decode else None,
        "decode_tok_s_samples": decode,
        "tpot_ms_mean": statistics.fmean(tpot) if tpot else None,
        "tpot_ms_median": statistics.median(tpot) if tpot else None,
        "ttft_ms_mean": statistics.fmean(ttft) if ttft else None,
        "ttft_ms_median": statistics.median(ttft) if ttft else None,
        "total_tok_s": statistics.fmean(total) if total else None,
        "wall_s_mean": statistics.fmean(
            [_sample_value(r, "wall_s") for r in results]) if results else None,
        "gpu_peak_mb": max((r.get("gpu_peak_mb") or 0 for r in results), default=0),
        "gpu_util_mean": statistics.fmean(
            [r["gpu_util_mean"] for r in results if r.get("gpu_util_mean") is not None])
            if any(r.get("gpu_util_mean") is not None for r in results) else None,
        "correctness_probe": last.get("correctness_probe"),
    }


def _compare_samples(base_results: list[dict], cand_results: list[dict],
                     raw_tags: list[str]) -> dict:
    base = [_sample_value(r, "decode_tok_s") for r in base_results]
    cand = [_sample_value(r, "decode_tok_s") for r in cand_results]
    if not all(base) or not all(cand):
        return {"ok": False, "error": "A/B decode samples missing", "raw_tags": raw_tags}
    pairs = [c / b for b, c in zip(base, cand)]
    gains = [x - 1 for x in pairs]
    base_med, cand_med = statistics.median(base), statistics.median(cand)
    base_mad = statistics.median(abs(x - base_med) for x in base) / base_med
    cand_mad = statistics.median(abs(x - cand_med) for x in cand) / cand_med
    return {
        "ok": True, "raw_tags": raw_tags,
        "baseline_samples": base, "candidate_samples": cand,
        "paired_speedups": pairs,
        "median_speedup": cand_med / base_med,
        "p25_gain": _quantile(gains, 0.25), "p75_gain": _quantile(gains, 0.75),
        "ci95_gain": _bootstrap_ci(gains),
        "noise_floor": max(base_mad, cand_mad),
        "baseline_mad": base_mad, "candidate_mad": cand_mad,
        "order": "base-first on even pairs, candidate-first on odd pairs",
        "processes": "independent; one measured run per process",
    }


def _bootstrap_ci(values: list[float], iters: int = 2000,
                  alpha: float = 0.05) -> list[float]:
    """成对增益的 bootstrap 置信区间；固定种子保证可复现。"""
    if len(values) < 2:
        return [values[0], values[0]] if values else [0.0, 0.0]
    rng = random.Random(0)
    means = []
    for _ in range(iters):
        means.append(statistics.fmean(rng.choice(values) for _ in values))
    means.sort()
    return [_quantile(means, alpha / 2), _quantile(means, 1 - alpha / 2)]


def _quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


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
