"""自主进化闭环：环境/负载诊断 → Qwen 假设 → 安全实施 → A/B 判定 → 记忆。

真实 LLM 模式禁止规则回退。单 GPU 上 Qwen 服务只在规划/修复时驻留；
代码补丁不自动 commit，接受结果为基准 commit + best_working_tree.diff。
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import time
import traceback

from .analyze import diagnose, dump as dump_diag, to_markdown
from .archive import Archive
from .config import AgentConfig
from .llm import LLMClient, LLMError
from .memory import Memory
from .planner import Hypothesis, Planner, validate_config_args
from .server import ManagedLLMServer
from .tools import ToolBox
from .workspace import Workspace


class EvolutionLoop:
    def __init__(self, cfg: AgentConfig, tag: str | None = None):
        self.cfg = cfg
        self.run_id = tag or time.strftime("run_%Y%m%d_%H%M%S")
        self.run_dir = os.path.join(cfg.workdir, cfg.runs_dir, self.run_id)
        os.makedirs(self.run_dir, exist_ok=True)

        self.ws = Workspace(cfg.workdir)
        self.tools = ToolBox(cfg, self.run_dir)
        self.memory = Memory(os.path.join(cfg.workdir, cfg.runs_dir, cfg.memory_file))
        self.archive = Archive(os.path.join(cfg.workdir, cfg.runs_dir, cfg.archive_file))
        self.llm = LLMClient(cfg.llm, trace_dir=os.path.join(self.run_dir, "llm"))
        self.llm_server = ManagedLLMServer(cfg, self.run_dir)
        self.planner = Planner(cfg, self.ws, self.llm, self.run_dir)

        self.hardware = self.tools.hardware()
        self.baseline: dict[str, dict] = {}
        self.best: dict[str, dict] = {}
        self.best_commit: str | None = None
        self.correct_ref: str | None = None
        self.accepted_extra: list[str] = list(cfg.initial_extra_args)
        self.accepted_patch_count = 0
        self.tried: set[str] = set()
        self.rounds: list[dict] = []
        self._active_diff: str | None = None
        self._eval_hashes: dict[str, str] = {}

    # ---------------- 入口 ----------------
    def run(self) -> dict:
        self._log(f"run_id={self.run_id} workdir={self.cfg.workdir}")
        self._save("hardware.json", json.dumps(self.hardware, ensure_ascii=False, indent=2))
        try:
            self._prepare_workspace()
            baseline = self._measure_baseline()
            diag = self._diagnose(baseline, profile=True)
            self._save("diagnosis_baseline.md", to_markdown(diag))

            t_start = time.time()
            for rnd in range(1, self.cfg.max_rounds + 1):
                if time.time() - t_start > self.cfg.time_budget_s:
                    self._log("时间预算耗尽，结束迭代")
                    break
                self._log(f"===== Round {rnd} =====")
                with self.llm_server:
                    context = self.memory.summary() + "\n" + self.archive.summary()
                    hyps = self.planner.propose(diag, context, self.tried)
                # 离开上下文后 Qwen 进程已退出，目标引擎才能独占 GPU。
                if not hyps:
                    self._log("无新假设，结束")
                    break
                hyps = hyps[:self.cfg.candidates_per_round]
                round_log = {"round": rnd, "hypotheses": []}
                for h in hyps:
                    if time.time() - t_start > self.cfg.time_budget_s:
                        break
                    try:
                        outcome = self._experiment(h)
                    except Exception as exc:
                        outcome = {"decision": "error", "reason": repr(exc),
                                   "traceback": traceback.format_exc()[-2000:]}
                        self._safe_return()
                    self._active_diff = None
                    round_log["hypotheses"].append({"hypothesis": h.to_dict(), **outcome})
                    self.tried.add(h.payload.get("rule") or h.payload.get("name") or h.hid)
                    primary = self.cfg.bench.cases[0]["tag"]
                    before = self.best.get(primary, {}).get("decode_tok_s")
                    after = next((r.get("decode_tok_s") for r in outcome.get("results", [])
                                  if (r.get("case_tag") or r.get("tag")) == primary), None)
                    self.memory.add({
                        "exp_id": h.hid, "title": h.title, "kind": h.kind,
                        "origin": h.origin, "planner_model": self.cfg.llm.model,
                        "hardware": self.hardware.get("gpu_raw"),
                        "workload": self.cfg.bench.cases,
                        "decision": outcome.get("decision"),
                        "speedup": outcome.get("speedup"),
                        "speedups": outcome.get("speedups"),
                        "paired_p25": outcome.get("paired_p25"),
                        "ci95": outcome.get("ci95"),
                        "noise_floor": outcome.get("noise_floor"),
                        "holdout": outcome.get("holdout"),
                        "memory_delta_mb": outcome.get("memory_delta_mb"),
                        "best_decode_before": before, "best_decode_after": after,
                        "files": outcome.get("files"),
                        "repair_count": h.payload.get("repair_count", 0),
                        "reason": outcome.get("reason", "")[:600],
                    })
                    self.archive.add({
                        "run_id": self.run_id, "exp_id": h.hid, "title": h.title,
                        "kind": h.kind, "payload": h.payload,
                        "decision": outcome.get("decision"),
                        "stage": outcome.get("stage"),
                        "speedup": outcome.get("speedup"),
                        "speedups": outcome.get("speedups"),
                        "reason": outcome.get("reason", "")[:600],
                    })
                    self._save(f"round{rnd}_{h.hid}.json",
                               json.dumps(outcome, ensure_ascii=False, indent=2))
                    if outcome.get("decision") == "accept" and self.cfg.stop_after_accept:
                        self._log(f"[{h.hid}] 已接受，结束本轮剩余候选")
                        break
                self.rounds.append(round_log)
                diag = self._diagnose(self._as_results(), profile=False)
                self._save(f"diagnosis_round{rnd}.md", to_markdown(diag))

            report = self._report()
            self._save("summary.json", json.dumps(report, ensure_ascii=False, indent=2))
            self._save("best_config.json", json.dumps({
                "extra_args": self.accepted_extra, "commit": self.best_commit,
                "working_tree_diff": "best_working_tree.diff",
                "accepted_patch_count": self.accepted_patch_count,
                "cases": {k: {"decode_tok_s": v.get("decode_tok_s"),
                              "gpu_peak_mb": v.get("gpu_peak_mb")}
                          for k, v in self.best.items()},
            }, ensure_ascii=False, indent=2))
            self._log("完成")
            return report
        finally:
            self.llm_server.stop()
            self._save_best_diff()

    # ---------------- 工作区与基线 ----------------
    def _prepare_workspace(self) -> None:
        # 只禁止允许修改范围内的已有改动；无关的本地改动原样保留，不覆盖。
        roots = tuple(self.cfg.patch_allowed_roots)
        forbidden = [p for p in self.ws.changed_files() if p.startswith(roots)]
        if forbidden:
            raise RuntimeError(f"目标源码或构建配置已有改动，拒绝覆盖: {forbidden}")
        self._save("initial_working_tree.diff", self.ws.diff())
        self.base_branch = self.ws.current_branch()
        self.best_commit = self.ws.head()
        # 评测脚本必须全程只读；Agent 只能改 csrc / python/infinilm。
        self._eval_hashes = self._hash_eval()

    def _hash_eval(self) -> dict[str, str]:
        root = os.path.join(self.cfg.workdir, "bench")
        out = {}
        for base, _, files in os.walk(root):
            for name in sorted(files):
                if not name.endswith(".py"):
                    continue
                path = os.path.join(base, name)
                with open(path, "rb") as f:
                    out[os.path.relpath(path, self.cfg.workdir)] = \
                        hashlib.sha256(f.read()).hexdigest()
        return out

    def _check_eval_intact(self) -> None:
        if self._eval_hashes and self._hash_eval() != self._eval_hashes:
            raise RuntimeError("评测脚本在实验过程中被修改，拒绝计分")

    def _measure_baseline(self) -> list[dict]:
        # 续跑时基线必须是「当前已接受配置」，否则报告里的相对基线会错位。
        self._log(f"测量基线（已接受配置: {' '.join(self.accepted_extra) or '无'}）…")
        results = self.tools.bench_all("baseline", extra=self.accepted_extra or None)
        for r in results:
            if r.get("ok"):
                key = r.get("case_tag") or r["tag"]
                self.baseline[key] = r
                self.best[key] = r
        if len(self.baseline) != len(self.cfg.bench.cases):
            raise RuntimeError("基线用例未全部成功，禁止继续优化")
        self._save("bench_baseline.json",
                   json.dumps([_slim(r) for r in results], ensure_ascii=False, indent=2))
        self.correct_ref = os.path.join(self.run_dir, "correct", "baseline.json")
        base_correct = self.tools.correctness("baseline")
        if not base_correct.get("ok"):
            raise RuntimeError(f"正确性基线失败: {base_correct.get('error')}")
        return results

    def _measure(self, tag: str, extra: list[str] | None = None,
                 baseline_tools: ToolBox | None = None,
                 repeat: int | None = None,
                 cases: list[dict] | None = None) -> list[dict]:
        self._check_eval_intact()
        return self.tools.paired_all(
            tag, self.accepted_extra + (extra or []),
            baseline=baseline_tools or self.tools,
            baseline_extra=self.accepted_extra,
            repeat=repeat, cases=cases)

    def _screen_reject(self, results: list[dict]) -> str | None:
        """小样本粗筛：只淘汰明显退化的候选，避免把噪声当结论。"""
        gains = []
        for r in results:
            if not r.get("ok"):
                return "粗筛基准未全部成功"
            ab = r.get("ab") or {}
            if not ab.get("ok"):
                return "粗筛缺少有效 A/B 样本"
            gains.append(ab["median_speedup"] - 1)
        if not gains:
            return "粗筛无样本"
        # 只看主用例是否明显退化：长上下文用例方差大，用最差用例粗筛会误杀
        # （实测 flash-attn 在 2 对时最差 -6.12%，5 对时主用例 -0.61%、
        # 8K 用例 +2.37%）。粗筛只负责淘汰明确退化的候选。
        if gains[0] < -0.01:
            return (f"粗筛未通过：主用例 {gains[0]:+.2%}"
                    f"（{self.cfg.bench.ab_repeat_screen} 对）")
        return None

    def _holdout(self, extra: list[str] | None,
                 baseline_tools: ToolBox | None) -> dict:
        """在未参与筛选的负载上复核；只有搜索集门限通过后才调用。"""
        cases = self.cfg.bench.holdout_cases
        results = self._measure("holdout", extra, baseline_tools=baseline_tools,
                                repeat=self.cfg.bench.holdout_ab_repeat, cases=cases)
        gains = {}
        for r in results:
            key = r.get("case_tag") or r.get("tag")
            ab = r.get("ab") or {}
            if not r.get("ok") or not ab.get("ok"):
                return {"ok": False, "reason": f"{key} 留出测量失败", "results": [_slim(r) for r in results]}
            gains[key] = ab["median_speedup"] - 1
        ok = (min(gains.values()) >= self.cfg.thresholds.holdout_worst_gain
              and all(g >= self.cfg.thresholds.holdout_min_gain for g in gains.values()))
        return {"ok": ok, "gains": {k: round(v, 4) for k, v in gains.items()},
                "repeat": self.cfg.bench.holdout_ab_repeat,
                "summary": "，".join(f"{k} {v:+.2%}" for k, v in gains.items()),
                "reason": "" if ok else "留出负载退化超过门限",
                "results": [_slim(r) for r in results]}

    def _as_results(self) -> list[dict]:
        return list(self.best.values())

    def _diagnose(self, results: list[dict], profile: bool = False) -> dict:
        prof = self.tools.profile(self.cfg.bench.cases[0]) if profile else None
        if prof is not None:
            self._save("profile_baseline.json",
                       json.dumps(prof, ensure_ascii=False, indent=2))
        diag = diagnose(results, prof, model_dir=self.cfg.bench.model)
        diag["hardware"] = self.hardware
        diag["workload"] = self.cfg.bench.cases
        diag["evaluation_policy"] = {
            "ab_repeat": self.cfg.bench.ab_repeat,
            "min_speedup": self.cfg.thresholds.min_speedup,
            "primary_p25_gain_min": 0.0,
            "correctness": "greedy token prefix against untouched baseline",
        }
        dump_diag(diag, os.path.join(self.run_dir, "diagnosis.json"))
        return diag

    # ---------------- 单条实验与失败修复 ----------------
    def _experiment(self, h: Hypothesis) -> dict:
        self._log(f"[{h.hid}] {h.title} ({h.kind}, origin={h.origin})")
        return self._experiment_config(h) if h.kind == "config" else self._experiment_patch(h)

    def _experiment_config(self, h: Hypothesis) -> dict:
        if not (h.payload.get("extra_args") or []):
            return {"decision": "reject", "stage": "no_op",
                    "reason": "空参数假设，没有任何实际改动"}
        for attempt in range(self.cfg.max_patch_repairs + 1):
            try:
                extra = validate_config_args(h.payload.get("extra_args") or [])
            except (ValueError, TypeError) as exc:
                if not self._can_repair(h, attempt):
                    return {"decision": "reject", "stage": "validate_config",
                            "reason": str(exc)}
                try:
                    h = self._repair(h, "validate_config", str(exc))
                except LLMError as exc:
                    return {"decision": "reject", "stage": "validate_config",
                            "reason": f"修复失败: {exc}"}
                continue
            if set(extra).issubset(set(self.accepted_extra)):
                return {"decision": "reject", "stage": "no_op",
                        "reason": f"参数已在当前最佳配置中: {extra}"}
            correct = self.tools.correctness(
                f"{h.hid}_r{h.payload.get('repair_count', 0)}",
                reference=self.correct_ref, extra=self.accepted_extra + extra)
            if not correct.get("ok", False):
                return {"decision": "reject", "stage": "correctness",
                        "reason": f"正确性失败: {correct.get('error', correct.get('reference_match'))}",
                        "correct": correct}
            screen_n = self.cfg.bench.ab_repeat_screen
            if screen_n < self.cfg.bench.ab_repeat:
                screen = self._measure(
                    f"{h.hid}_r{h.payload.get('repair_count', 0)}_screen",
                    extra, repeat=screen_n)
                bad = self._screen_reject(screen)
                if bad:
                    return {"decision": "reject", "stage": "screen", "reason": bad,
                            "results": [_slim(r) for r in screen]}
            results = self._measure(f"{h.hid}_r{h.payload.get('repair_count', 0)}", extra)
            outcome = self._judge(h, results, correct=correct, extra=extra)
            outcome["hypothesis"] = h.to_dict()
            return outcome
        return {"decision": "error", "reason": "config repair 次数耗尽"}

    def _experiment_patch(self, h: Hypothesis) -> dict:
        for attempt in range(self.cfg.max_patch_repairs + 1):
            outcome = self._attempt_patch(h)
            retry = outcome.pop("needs_repair", False)
            if not retry or not self._can_repair(h, attempt):
                outcome["hypothesis"] = h.to_dict()
                return outcome
            stage = outcome.get("stage", "unknown")
            feedback = outcome.get("reason", "")
            self._log(f"[{h.hid}] {stage} 失败，请求 Qwen 修复: {feedback[:240]}")
            try:
                h = self._repair(h, stage, feedback)
            except (LLMError, ValueError) as exc:
                return {"decision": "reject", "stage": stage,
                        "reason": f"修复失败: {exc}"}
        return {"decision": "error", "reason": "patch repair 次数耗尽"}

    def _attempt_patch(self, h: Hypothesis) -> dict:
        repair_n = h.payload.get("repair_count", 0)
        attempt_tag = f"{h.hid}_r{repair_n}"
        diff = h.payload.get("diff") or ""
        self._save(f"{attempt_tag}.diff", diff)
        if h.payload.get("generation_error"):
            return {"decision": "reject", "stage": "generate", "needs_repair": True,
                    "reason": h.payload["generation_error"]}
        try:
            files = self.ws.validate_patch(
                diff, h.payload.get("files") or [],
                self.cfg.patch_allowed_roots, self.cfg.patch_max_files)
        except ValueError as exc:
            return {"decision": "reject", "stage": "validate_patch",
                    "needs_repair": True, "reason": str(exc)}
        ok, msg = self.ws.apply_patch(diff, check_only=True)
        if not ok:
            return {"decision": "reject", "stage": "apply_check",
                    "needs_repair": True, "reason": msg}
        base_diff = self.ws.diff()  # 已接受的早期补丁；候选尚未应用。
        ok, msg = self.ws.apply_patch(diff)
        if not ok:
            return {"decision": "reject", "stage": "apply",
                    "needs_repair": True, "reason": msg}
        self._active_diff = diff

        build = self.tools.build()
        if not build["ok"]:
            self._rollback_candidate(diff)
            return {"decision": "reject", "stage": "build", "needs_repair": True,
                    "reason": "构建失败: " + "\n".join(build.get("errors") or [build.get("tail", "")]),
                    "build": build, "files": files}
        correct = self.tools.correctness(
            attempt_tag, reference=self.correct_ref, extra=self.accepted_extra)
        if not correct.get("ok", False):
            self._rollback_candidate(diff)
            return {"decision": "reject", "stage": "correctness", "needs_repair": True,
                    "reason": f"正确性失败: {correct.get('error', correct.get('reference_match'))}",
                    "build": build, "correct": correct, "files": files}

        # 代码级 A/B 必须在两个隔离 worktree 中各构建一次，避免安装产物串用。
        base = self.cfg.worktree_root or os.path.join(
            os.path.dirname(os.path.abspath(self.cfg.workdir)), ".agent_worktrees")
        worktree = os.path.join(base, self.run_id, attempt_tag)
        os.makedirs(os.path.dirname(worktree), exist_ok=True)
        self.ws.git("worktree", "add", "--detach", worktree, self.ws.head())
        self._link_third_party(worktree)
        try:
            base_ws = Workspace(worktree)
            if base_diff:
                applied, apply_msg = base_ws.apply_patch(base_diff)
                if not applied:
                    raise RuntimeError(f"基线 worktree 恢复已接受 diff 失败: {apply_msg}")
            base_cfg = copy.deepcopy(self.cfg)
            base_cfg.workdir = worktree
            baseline_tools = ToolBox(
                base_cfg, os.path.join(self.run_dir, "ab_baseline", attempt_tag))
            baseline_build = baseline_tools.build()
            if not baseline_build.get("ok"):
                outcome = {"decision": "error", "stage": "baseline_build",
                           "reason": "隔离基线构建失败，候选不计分",
                           "baseline_build": baseline_build}
            else:
                results = self._measure(attempt_tag, baseline_tools=baseline_tools)
                outcome = self._judge(h, results, build=build, changed=files,
                                      correct=correct, baseline_build=baseline_build,
                                      baseline_tools=baseline_tools)
        finally:
            self.ws.git("worktree", "remove", "--force", worktree)
        if outcome.get("decision") != "accept":
            self._rollback_candidate(diff)
        else:
            self._active_diff = None
        return outcome

    def _link_third_party(self, worktree: str) -> None:
        """git worktree 不初始化 submodule；按缺失项链接主仓库依赖，避免空头文件目录。"""
        src = os.path.join(self.cfg.workdir, "third_party")
        dst = os.path.join(worktree, "third_party")
        if not os.path.isdir(src):
            return
        os.makedirs(dst, exist_ok=True)
        for name in os.listdir(src):
            source = os.path.join(src, name)
            target = os.path.join(dst, name)
            if os.path.lexists(target):
                if not os.path.isdir(target) or os.listdir(target):
                    continue
                if os.path.islink(target):
                    os.remove(target)
                else:
                    shutil.rmtree(target, ignore_errors=True)
            os.symlink(source, target)
            self._log(f"third_party/{name} 链接主仓库依赖")

    def _rollback_candidate(self, diff: str) -> None:
        ok, msg = self.ws.apply_patch(diff, reverse=True)
        self._active_diff = None
        if not ok:
            raise RuntimeError(f"候选补丁回滚失败，需人工检查: {msg}")

    def _repair(self, h: Hypothesis, stage: str, feedback: str) -> Hypothesis:
        with self.llm_server:
            return self.planner.repair(h, stage, feedback)

    def _can_repair(self, h: Hypothesis, attempt: int) -> bool:
        return (h.payload.get("llm_generated") and self.llm.enabled
                and attempt < self.cfg.max_patch_repairs)

    # ---------------- 判定 ----------------
    def _judge(self, h: Hypothesis, results: list[dict], build=None,
               changed=None, correct=None, baseline_build=None,
               extra: list[str] | None = None,
               baseline_tools: ToolBox | None = None) -> dict:
        ok_results = [r for r in results if r.get("ok")]
        if not ok_results or len(ok_results) != len(results):
            return {"decision": "reject", "stage": "benchmark", "reason": "基准测试未全部成功",
                    "results": [_slim(r) for r in results]}
        speedups, p25_gains, noise, ci_low, ci95 = {}, {}, {}, {}, {}
        for r in ok_results:
            key = r.get("case_tag") or r["tag"]
            ab = r.get("ab") or {}
            if ab.get("ok") and ab.get("median_speedup"):
                speedups[key] = ab["median_speedup"]
                p25_gains[key] = ab["p25_gain"]
                noise[key] = ab.get("noise_floor") or 0.0
                ci = ab.get("ci95_gain")
                if ci:
                    ci_low[key] = ci[0]
                    ci95[key] = [round(x, 4) for x in ci]
                else:
                    # 兼容旧格式样本：没有 CI 时不额外加门，只保留统计门。
                    ci_low[key] = 0.0
                    ci95[key] = []
            else:
                return {"decision": "reject", "stage": "benchmark",
                        "reason": f"{key} 缺少有效 A/B 样本", "results": [_slim(r) for r in results]}
        primary_tag = self.cfg.bench.cases[0]["tag"]
        primary = speedups[primary_tag]
        primary_gain = primary - 1.0
        worst_gain = min(speedups.values()) - 1.0
        mem_regress, mem_delta_mb = 0.0, 0.0
        for r in ok_results:
            base = r.get("ab_baseline") or {}
            if base.get("gpu_peak_mb") and r.get("gpu_peak_mb"):
                mem_regress = max(mem_regress, r["gpu_peak_mb"] / base["gpu_peak_mb"] - 1)
                mem_delta_mb = max(mem_delta_mb, r["gpu_peak_mb"] - base["gpu_peak_mb"])
        mem_ok = (mem_regress <= self.cfg.thresholds.max_mem_regress
                  or mem_delta_mb <= 512)
        # 噪声地板：增益必须超过 2×MAD（上限 5%），且 bootstrap 95% 下界为正。
        floor = min(self.cfg.thresholds.max_noise_floor,
                    max(self.cfg.thresholds.min_speedup,
                        self.cfg.thresholds.noise_z * noise[primary_tag]))
        ci_ok = (not ci95[primary_tag]) or ci_low[primary_tag] > 0
        accept = (primary_gain >= floor
                  and p25_gains[primary_tag] >= 0.0
                  and worst_gain >= -0.02 and mem_ok and ci_ok)
        holdout = None
        reason = (f"主用例 median 吞吐 {primary_gain:+.2%}（噪声地板 {floor:.2%}，"
                  f"CI95 下界 {ci_low[primary_tag]:+.2%}），成对 p25 "
                  f"{p25_gains[primary_tag]:+.2%}，最差用例 {worst_gain:+.2%}，"
                  f"显存回退 {mem_regress:+.2%}（{mem_delta_mb:+.0f}MB）")
        if accept and self.cfg.bench.holdout_cases:
            holdout = self._holdout(extra, baseline_tools)
            if not holdout.get("ok"):
                accept = False
                reason += f"；留出负载未通过: {holdout.get('reason')}"
            else:
                reason += f"；留出负载通过（{holdout.get('summary')}）"
        outcome = {
            "decision": "accept" if accept else "reject",
            "stage": "holdout" if (holdout is not None and not holdout.get("ok")) else "judge",
            "speedup": round(primary_gain, 4),
            "speedups": {k: round(v - 1, 4) for k, v in speedups.items()},
            "paired_p25": {k: round(v, 4) for k, v in p25_gains.items()},
            "ci95": ci95,
            "noise_floor": {k: round(v, 4) for k, v in noise.items()},
            "holdout": holdout,
            "memory_regress": round(mem_regress, 4),
            "memory_delta_mb": round(mem_delta_mb, 1),
            "reason": reason,
            "build": build, "baseline_build": baseline_build,
            "correct": correct, "files": changed,
            "results": [_slim(r) for r in ok_results],
        }
        if accept:
            if h.kind == "config":
                self._merge_extra(h.payload.get("extra_args") or [])
            else:
                self.accepted_patch_count += 1
                self._save_best_diff()
            for r in ok_results:
                self.best[r.get("case_tag") or r["tag"]] = r
            self._save(f"bench_{h.hid}.json",
                       json.dumps([_slim(r) for r in ok_results], ensure_ascii=False, indent=2))
        return outcome

    def _merge_extra(self, extra: list[str]) -> None:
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

    # ---------------- 工具 ----------------
    def _safe_return(self) -> None:
        if self._active_diff:
            try:
                self.ws.apply_patch(self._active_diff, reverse=True)
            except Exception:
                pass
            self._active_diff = None

    def _save_best_diff(self) -> None:
        try:
            self._save("best_working_tree.diff", self.ws.diff())
        except Exception:
            pass

    def _report(self) -> dict:
        return {
            "run_id": self.run_id,
            "baseline": {k: _slim(v) for k, v in self.baseline.items()},
            "best": {k: _slim(v) for k, v in self.best.items()},
            "best_config": self.accepted_extra, "best_commit": self.best_commit,
            "best_working_tree_diff": "best_working_tree.diff",
            "working_tree_dirty": not self.ws.is_clean(),
            "accepted_patch_count": self.accepted_patch_count,
            "planner_model": self.cfg.llm.model,
            "planner_trace_dir": "llm", "persistent_memory": self.memory.path,
            "rounds": self.rounds, "config": self.cfg.to_dict(),
        }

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
            "ttft_ms_median", "tpot_ms_mean", "tpot_ms_median", "decode_tok_s",
            "decode_tok_s_median", "decode_tok_s_samples", "total_tok_s", "wall_s_mean",
            "gpu_peak_mb", "gpu_util_mean", "correctness_probe", "config", "ok",
            "ab", "ab_baseline", "error")
    return {k: r.get(k) for k in keys if k in r}
