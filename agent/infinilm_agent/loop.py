"""自主进化闭环主控：诊断 → 假设 → 实施 → 验证 → 反馈迭代。

每一轮做四件事：
  1. 用当前最佳版本跑基准，形成最新诊断（含 kernel 级热点）；
  2. 计划器给出候选假设（LLM 或规则知识库）；
  3. 逐条实施：配置注入或打补丁 → 构建 → 正确性 → 基准；
  4. 判定并沉淀：有效则合入工作分支并刷新基线，否则回滚并记录原因。
"""

from __future__ import annotations

import json
import os
import time
import traceback

from .analyze import diagnose, dump as dump_diag, to_markdown
from .config import AgentConfig
from .llm import LLMClient
from .memory import Memory
from .planner import Hypothesis, Planner
from .tools import ToolBox
from .workspace import Workspace

WORK_BRANCH = "agent/auto"


class EvolutionLoop:
    def __init__(self, cfg: AgentConfig, tag: str | None = None):
        self.cfg = cfg
        self.run_id = tag or time.strftime("run_%Y%m%d_%H%M%S")
        self.run_dir = os.path.join(cfg.workdir, cfg.runs_dir, self.run_id)
        os.makedirs(self.run_dir, exist_ok=True)

        self.ws = Workspace(cfg.workdir)
        self.tools = ToolBox(cfg, self.run_dir)
        self.memory = Memory(os.path.join(self.run_dir, "memory.jsonl"))
        self.llm = LLMClient(cfg.llm, trace_dir=os.path.join(self.run_dir, "llm"))
        self.planner = Planner(cfg, self.ws, self.llm, self.run_dir)

        self.baseline: dict[str, dict] = {}
        self.best: dict[str, dict] = {}
        self.best_commit: str | None = None
        self.correct_ref: str | None = None
        self.accepted_extra: list[str] = []
        self.tried: set[str] = set()
        self.rounds: list[dict] = []

    # ---------------- 入口 ----------------
    def run(self) -> dict:
        self._log(f"run_id={self.run_id} workdir={self.cfg.workdir}")
        self._prepare_branch()
        baseline = self._measure_baseline()
        diag = self._diagnose(baseline, profile=True)
        self._save("diagnosis_baseline.md", to_markdown(diag))

        t_start = time.time()
        for rnd in range(1, self.cfg.max_rounds + 1):
            if time.time() - t_start > self.cfg.time_budget_s:
                self._log("时间预算耗尽，结束迭代")
                break
            self._log(f"===== Round {rnd} =====")
            hyps = self.planner.propose(diag, self.memory.summary(), self.tried)
            if not hyps:
                self._log("无新假设，结束")
                break
            round_log = {"round": rnd, "hypotheses": []}
            for h in hyps:
                if time.time() - t_start > self.cfg.time_budget_s:
                    break
                try:
                    outcome = self._experiment(h)
                except Exception as e:  # 单条实验失败不影响整体闭环
                    outcome = {"decision": "error", "reason": repr(e),
                               "traceback": traceback.format_exc()[-1500:]}
                    self._safe_return()
                round_log["hypotheses"].append({"hypothesis": h.to_dict(), **outcome})
                self.tried.add(h.payload.get("rule") or h.payload.get("name") or h.hid)
                # 记录主用例基线→优化的 slow-fast 指标对（AccelOpt 思想）
                primary = self.cfg.bench.cases[0]["tag"]
                before = self.baseline.get(primary, {}).get("decode_tok_s")
                after = None
                for r in outcome.get("results", []):
                    if (r.get("case_tag") or r.get("tag")) == primary:
                        after = r.get("decode_tok_s")
                        break
                self.memory.add({
                    "exp_id": h.hid, "title": h.title, "kind": h.kind,
                    "decision": outcome.get("decision"),
                    "speedup": outcome.get("speedup"),
                    "speedups": outcome.get("speedups"),
                    "memory_delta_mb": outcome.get("memory_delta_mb"),
                    "best_decode_before": before,
                    "best_decode_after": after,
                    "reason": outcome.get("reason", "")[:400],
                })
                self._save(f"round{rnd}_{h.hid}.json",
                           json.dumps(outcome, ensure_ascii=False, indent=2))
            self.rounds.append(round_log)
            # 每轮结束重新诊断（使用新的最佳版本）
            diag = self._diagnose(self._as_results(), profile=(rnd == 1))
            self._save(f"diagnosis_round{rnd}.md", to_markdown(diag))

        report = {
            "run_id": self.run_id,
            "baseline": {k: _slim(v) for k, v in self.baseline.items()},
            "best": {k: _slim(v) for k, v in self.best.items()},
            "best_config": self.accepted_extra,
            "best_commit": self.best_commit,
            "rounds": self.rounds,
            "config": self.cfg.to_dict(),
        }
        self._save("summary.json", json.dumps(report, ensure_ascii=False, indent=2))
        self._save("best_config.json", json.dumps({
            "extra_args": self.accepted_extra,
            "commit": self.best_commit,
            "cases": {k: {"decode_tok_s": v.get("decode_tok_s"),
                          "gpu_peak_mb": v.get("gpu_peak_mb")}
                      for k, v in self.best.items()},
        }, ensure_ascii=False, indent=2))
        self._log("完成")
        return report

    # ---------------- 分支与基线 ----------------
    def _prepare_branch(self) -> None:
        if not self.ws.is_clean():
            raise RuntimeError("工作区不干净，请先提交或还原改动")
        self.base_branch = self.ws.current_branch()
        self.ws.git("checkout", "-B", WORK_BRANCH, self.base_branch)
        self.best_commit = self.ws.head()

    def _measure_baseline(self) -> list[dict]:
        self._log("测量基线…")
        results = self.tools.bench_all("baseline")
        for r in results:
            if r.get("ok"):
                key = r.get("case_tag") or r["tag"]
                self.baseline[key] = r
                self.best[key] = r
        self._save("bench_baseline.json",
                   json.dumps([_slim(r) for r in results], ensure_ascii=False, indent=2))
        # 正确性基线：后续每个补丁实验都与它逐 token 比对。
        self.correct_ref = os.path.join(self.run_dir, "correct", "baseline.json")
        base_correct = self.tools.correctness("baseline")
        if base_correct.get("ok"):
            self._log("正确性基线已记录")
        else:
            self._log(f"正确性基线记录失败: {base_correct.get('error')}")
            self.correct_ref = None
        return results

    def _measure(self, tag: str, extra: list[str] | None = None) -> list[dict]:
        return self.tools.bench_all(tag, self.accepted_extra + (extra or []))

    def _merge_extra(self, extra: list[str]) -> None:
        """把已接受的配置项累积下来，后续实验都基于当前最优配置。"""
        def pairs(items: list[str]) -> list[tuple[str, list[str]]]:
            out, i = [], 0
            while i < len(items):
                flag, vals, j = items[i], [], i + 1
                while j < len(items) and not items[j].startswith("--"):
                    vals.append(items[j])
                    j += 1
                out.append((flag, vals))
                i = j
            return out

        incoming = pairs(extra)
        flags = {f for f, _ in incoming}
        merged = [(f, v) for f, v in pairs(self.accepted_extra) if f not in flags]
        merged.extend(incoming)
        self.accepted_extra = [x for f, v in merged for x in [f, *v]]

    def _as_results(self) -> list[dict]:
        return list(self.best.values())

    def _diagnose(self, results: list[dict], profile: bool = False) -> dict:
        prof = None
        if profile:
            case = self.cfg.bench.cases[0]
            prof = self.tools.profile(case)
            self._save("profile_baseline.json",
                       json.dumps(prof, ensure_ascii=False, indent=2))
        diag = diagnose(results, prof, model_dir=self.cfg.bench.model)
        dump_diag(diag, os.path.join(self.run_dir, "diagnosis.json"))
        return diag

    # ---------------- 单条实验 ----------------
    def _experiment(self, h: Hypothesis) -> dict:
        self._log(f"[{h.hid}] {h.title} ({h.kind})")
        if h.kind == "config":
            return self._experiment_config(h)
        return self._experiment_patch(h)

    def _experiment_config(self, h: Hypothesis) -> dict:
        extra = h.payload.get("extra_args") or []
        results = self._measure(h.hid, extra)
        return self._judge(h, results, build=None)

    def _experiment_patch(self, h: Hypothesis) -> dict:
        diff = h.payload.get("diff")
        base = self.ws.head()
        if not diff and h.payload.get("patch"):
            path = os.path.join(self.cfg.workdir, "agent", "patches", h.payload["patch"])
            if not os.path.isfile(path):
                return {"decision": "error", "reason": f"补丁不存在: {path}"}
            with open(path, "r", encoding="utf-8") as f:
                diff = f.read()
        ok, msg = self.ws.apply_patch(diff)
        if not ok:
            return {"decision": "error", "reason": f"补丁应用失败: {msg}"}
        changed = self.ws.changed_files()
        self._save(f"{h.hid}.diff", self.ws.diff())

        build = self.tools.build()
        if not build["ok"]:
            self.ws.git("reset", "--hard", base)
            return {"decision": "reject", "reason": "构建失败",
                    "build": build, "files": changed}

        correct = self.tools.correctness(h.hid, reference=self.correct_ref)
        if not correct.get("ok", True):
            self.ws.git("reset", "--hard", base)
            return {"decision": "reject", "reason": f"正确性失败: {correct.get('error')}",
                    "build": build, "files": changed}

        results = self._measure(h.hid)
        outcome = self._judge(h, results, build=build, base_commit=base,
                              changed=changed, correct=correct)
        if outcome["decision"] != "accept":
            self.ws.git("reset", "--hard", base)
        return outcome

    # ---------------- 判定 ----------------
    def _judge(self, h: Hypothesis, results: list[dict], build=None,
               base_commit=None, changed=None, correct=None) -> dict:
        ok_results = [r for r in results if r.get("ok")]
        if not ok_results:
            return {"decision": "reject", "reason": "基准测试失败",
                    "results": [_slim(r) for r in results]}
        speedups = {}
        for r in ok_results:
            key = r.get("case_tag") or r["tag"]
            base = self.best.get(key)
            if not base or not base.get("decode_tok_s") or not r.get("decode_tok_s"):
                continue
            speedups[key] = r["decode_tok_s"] / base["decode_tok_s"]
        if not speedups:
            return {"decision": "reject", "reason": "指标缺失，无法比较",
                    "results": [_slim(r) for r in results]}
        primary = speedups.get(self.cfg.bench.cases[0]["tag"],
                               sum(speedups.values()) / len(speedups))
        worst = min(speedups.values())
        primary_gain = primary - 1.0
        worst_gain = worst - 1.0
        mem_regress = 0.0
        mem_delta_mb = 0.0
        for r in ok_results:
            base = self.best.get(r.get("case_tag") or r["tag"])
            if base and base.get("gpu_peak_mb") and r.get("gpu_peak_mb"):
                mem_regress = max(mem_regress,
                                  r["gpu_peak_mb"] / base["gpu_peak_mb"] - 1)
                mem_delta_mb = max(mem_delta_mb,
                                   r["gpu_peak_mb"] - base["gpu_peak_mb"])
        # 显存：比例回退超过阈值且绝对增量超过 512MB 才拒绝（CUDA Graph
        # 需要预留固定内存池，几十 MB 级增长不应否定吞吐收益）。
        mem_ok = (mem_regress <= self.cfg.thresholds.max_mem_regress
                  or mem_delta_mb <= 512)
        accept = (primary_gain >= self.cfg.thresholds.min_speedup
                  and worst_gain >= -0.02
                  and mem_ok)
        outcome = {
            "decision": "accept" if accept else "reject",
            "speedup": round(primary_gain, 4),
            "speedups": {k: round(v - 1, 4) for k, v in speedups.items()},
            "memory_regress": round(mem_regress, 4),
            "memory_delta_mb": round(mem_delta_mb, 1),
            "reason": (f"主用例吞吐 {primary_gain:+.2%}，最差用例 {worst_gain:+.2%}，"
                       f"显存回退 {mem_regress:+.2%}（{mem_delta_mb:+.0f}MB）"),
            "build": build,
            "correct": correct,
            "files": changed,
            "results": [_slim(r) for r in results],
        }
        if accept:
            if h.kind == "config":
                self._merge_extra(h.payload.get("extra_args") or [])
            if base_commit:
                msg = f"{h.title} ({h.hid})"
                self.best_commit = self.ws.commit_experiment(
                    h.hid, msg, allow_empty=False)
            for r in ok_results:
                self.best[r.get("case_tag") or r["tag"]] = r
            self._save(f"bench_{h.hid}.json",
                       json.dumps([_slim(r) for r in ok_results],
                                  ensure_ascii=False, indent=2))
        return outcome

    # ---------------- 工具 ----------------
    def _safe_return(self) -> None:
        try:
            self.ws.git("reset", "--hard", "HEAD")
        except Exception:
            pass

    def _save(self, name: str, content: str) -> None:
        path = os.path.join(self.run_dir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)

    def _log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(os.path.join(self.run_dir, "agent.log"), "a", encoding="utf-8") as f:
            f.write(line + "\n")


def _slim(r: dict) -> dict:
    keys = ("tag", "case_tag", "batch_size", "input_len", "output_len", "ttft_ms_mean",
            "tpot_ms_mean", "decode_tok_s", "total_tok_s", "wall_s_mean",
            "gpu_peak_mb", "gpu_util_mean", "correctness_probe", "config", "ok")
    return {k: r.get(k) for k in keys if k in r}
