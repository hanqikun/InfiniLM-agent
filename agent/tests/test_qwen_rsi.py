import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from infinilm_agent.config import AgentConfig
from infinilm_agent.llm import LLMError
from infinilm_agent.loop import EvolutionLoop
from infinilm_agent.planner import Hypothesis, Planner, validate_config_args
from infinilm_agent.tools import _compare_samples, _summarize_samples
from infinilm_agent.workspace import Workspace, patch_files


DIFF = """diff --git a/csrc/a.cpp b/csrc/a.cpp
--- a/csrc/a.cpp
+++ b/csrc/a.cpp
@@ -1 +1 @@
-old
+new
"""


class PatchSafetyTest(unittest.TestCase):
    def test_allow_engine_source_and_reject_evaluation(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "csrc"))
            with open(os.path.join(root, "csrc", "a.cpp"), "w") as f:
                f.write("old\n")
            ws = Workspace(root)
            self.assertEqual(ws.validate_patch(DIFF, ["csrc/a.cpp"]), ["csrc/a.cpp"])
            with self.assertRaisesRegex(ValueError, "越权"):
                ws.validate_patch(DIFF.replace("csrc/a.cpp", "bench/harness.py"))
            with self.assertRaisesRegex(ValueError, "不一致"):
                ws.validate_patch(DIFF, ["csrc/other.cpp"])

    def test_apply_check_and_precise_reverse(self):
        with tempfile.TemporaryDirectory() as root:
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            os.makedirs(os.path.join(root, "csrc"))
            path = os.path.join(root, "csrc", "a.cpp")
            with open(path, "w") as f:
                f.write("old\n")
            ws = Workspace(root)
            self.assertTrue(ws.apply_patch(DIFF, check_only=True)[0])
            self.assertTrue(ws.apply_patch(DIFF)[0])
            with open(path) as f:
                self.assertEqual(f.read(), "new\n")
            self.assertTrue(ws.apply_patch(DIFF, reverse=True)[0])
            with open(path) as f:
                self.assertEqual(f.read(), "old\n")

    def test_parser_rejects_nonstandard_paths(self):
        with self.assertRaises(ValueError):
            patch_files("diff --git a/csrc/a.cpp b/csrc/b.cpp\n")
        with self.assertRaises(ValueError):
            patch_files('diff --git "a/csrc/a.cpp" "b/csrc/a.cpp"\n')


class ConfigSafetyTest(unittest.TestCase):
    def test_config_whitelist(self):
        self.assertEqual(validate_config_args(["--enable-graph", "--attn", "flash-attn"]),
                         ["--enable-graph", "--attn", "flash-attn"])
        for bad in (["--model", "/tmp/other"], ["--out", "x"], ["--attn", "bad"],
                    ["--max-batch-size", "10000"]):
            with self.assertRaises(ValueError):
                validate_config_args(bad)


class FailingLLM:
    enabled = True

    def chat(self, *args, **kwargs):
        raise LLMError("offline")


class PlannerProvenanceTest(unittest.TestCase):
    def test_real_llm_mode_never_falls_back_to_rules(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = AgentConfig(workdir=root)
            cfg.llm.provider = "openai"
            cfg.llm.base_url = "http://127.0.0.1:8000/v1"
            cfg.llm.require_success = True
            planner = Planner(cfg, Workspace(root), FailingLLM(), root)
            diag = {"bottlenecks": [{"id": "decode_overhead", "candidates": []}]}
            with self.assertRaises(LLMError):
                planner.propose(diag, "", set())

    def test_coder_receives_complete_file(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = AgentConfig(workdir=root)
            os.makedirs(os.path.join(root, "csrc"))
            source = "void f() { /* complete */ }\n"
            with open(os.path.join(root, "csrc", "a.cpp"), "w") as f:
                f.write(source)
            planner = Planner(cfg, Workspace(root), FailingLLM(), root)
            ctx = planner._full_code_context(["csrc/a.cpp"])
            self.assertIn(source, ctx)


class DiffNormalizationTest(unittest.TestCase):
    def test_adds_git_header_and_unescapes(self):
        from infinilm_agent.planner import _extract_raw_diff
        raw = ("--- a/csrc/a.cpp\n+++ b/csrc/a.cpp\n@@ -1 +1 @@\n-old\n+new\n")
        out = _extract_raw_diff(raw)
        self.assertTrue(out.startswith("diff --git a/csrc/a.cpp b/csrc/a.cpp\n"))
        once_line = ("diff --git a/csrc/a.cpp b/csrc/a.cpp\\n--- a/csrc/a.cpp\\n"
                     "+++ b/csrc/a.cpp\\n@@ -1 +1 @@\\n-old\\n+new")
        out2 = _extract_raw_diff(once_line)
        self.assertEqual(len(out2.splitlines()), 6)


class EditsToDiffTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        os.makedirs(os.path.join(self.root, "csrc"))
        with open(os.path.join(self.root, "csrc", "a.cpp"), "w") as f:
            f.write("int f() {\n    return 1;\n}\n")
        self.cfg = AgentConfig(workdir=self.root)
        self.planner = Planner(self.cfg, Workspace(self.root), FailingLLM(), self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_search_replace_becomes_valid_patch(self):
        diff = self.planner._diff_from_edits([
            {"file": "csrc/a.cpp", "search": "    return 1;", "replace": "    return 2;"}])
        self.assertIn("diff --git a/csrc/a.cpp b/csrc/a.cpp", diff)
        self.assertIn("@@ -1,3 +1,3 @@", diff)
        ok, msg = self.planner.ws.apply_patch(diff, check_only=True)
        self.assertTrue(ok, msg)

    def test_rejects_ambiguous_or_outside_path(self):
        with open(os.path.join(self.root, "csrc", "b.cpp"), "w") as f:
            f.write("int x = 1;\nint x = 1;\n")
        with self.assertRaisesRegex(ValueError, "恰好 1 次"):
            self.planner._diff_from_edits([
                {"file": "csrc/b.cpp", "search": "int x = 1;", "replace": "int x = 2;"}])
        with self.assertRaisesRegex(ValueError, "allowlist"):
            self.planner._diff_from_edits([
                {"file": "bench/harness.py", "search": "x", "replace": "y"}])

    def test_rejects_noop(self):
        with self.assertRaisesRegex(ValueError, "没有实际改动"):
            self.planner._diff_from_edits([
                {"file": "csrc/a.cpp", "search": "    return 1;", "replace": "    return 1;"}])


class ABStatisticsTest(unittest.TestCase):
    def test_paired_samples_and_median(self):
        base = [{"run_samples": [{"decode_tok_s": x, "tpot_ms": 1, "ttft_ms": 2,
                                  "total_tok_s": 3, "wall_s": 4}]}
                for x in (100, 102, 98, 101, 99)]
        cand = [{"run_samples": [{"decode_tok_s": x, "tpot_ms": 1, "ttft_ms": 2,
                                  "total_tok_s": 3, "wall_s": 4}]}
                for x in (110, 112, 108, 111, 109)]
        for rows in (base, cand):
            for row in rows:
                row.update({"gpu_peak_mb": 100, "gpu_util_mean": 50})
        summary = _summarize_samples(cand)
        self.assertEqual(summary["decode_tok_s_median"], 110)
        ab = _compare_samples(base, cand, [])
        self.assertAlmostEqual(ab["median_speedup"], 1.1)
        self.assertGreater(ab["p25_gain"], 0)
        self.assertEqual(len(ab["paired_speedups"]), 5)


class FakeToolBox:
    def __init__(self, *args, **kwargs):
        pass

    def build(self):
        return {"ok": True}

    def correctness(self, *args, **kwargs):
        return {"ok": True}


class PatchLoopStateTest(unittest.TestCase):
    def _run_attempt(self, speedup, p25):
        with tempfile.TemporaryDirectory() as root:
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            os.makedirs(os.path.join(root, "csrc"))
            path = os.path.join(root, "csrc", "a.cpp")
            with open(path, "w") as f:
                f.write("old\n")
            subprocess.run(["git", "add", "csrc/a.cpp"], cwd=root, check=True)
            subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@local",
                            "commit", "-q", "-m", "init"], cwd=root, check=True)
            cfg = AgentConfig(workdir=root, max_patch_repairs=0)
            cfg.bench.cases = [{"tag": "bs1"}]
            cfg.worktree_root = os.path.join(root, "..", os.path.basename(root) + "_wt")
            loop = EvolutionLoop.__new__(EvolutionLoop)
            loop.cfg = cfg
            loop.run_id = "test"
            loop.ws = Workspace(root)
            loop.run_dir = os.path.join(root, "runs", "test")
            os.makedirs(loop.run_dir, exist_ok=True)
            loop.tools = FakeToolBox()
            loop.accepted_extra = []
            loop.accepted_patch_count = 0
            loop.best = {}
            loop.correct_ref = "unused"
            loop._active_diff = None
            result = {"ok": True, "tag": "candidate", "case_tag": "bs1",
                      "decode_tok_s": 100 * speedup, "gpu_peak_mb": 1000,
                      "ab": {"ok": True, "median_speedup": speedup, "p25_gain": p25},
                      "ab_baseline": {"gpu_peak_mb": 1000}}
            loop._measure = lambda *args, **kwargs: [result]
            h = Hypothesis(hid="L1_test", title="test", kind="patch", rationale="test",
                           payload={"files": ["csrc/a.cpp"], "diff": DIFF,
                                    "llm_generated": True}, origin="Qwen3-8B")
            head = loop.ws.head()
            with patch("infinilm_agent.loop.ToolBox", FakeToolBox):
                outcome = loop._attempt_patch(h)
            with open(path) as f:
                content = f.read()
            self.assertEqual(loop.ws.head(), head)  # 接受也不能自动 commit
            return outcome, content, loop.accepted_patch_count

    def test_accept_keeps_dirty_diff_without_commit(self):
        outcome, content, count = self._run_attempt(1.10, 0.05)
        self.assertEqual(outcome["decision"], "accept")
        self.assertEqual(content, "new\n")
        self.assertEqual(count, 1)

    def test_reject_restores_previous_source(self):
        outcome, content, count = self._run_attempt(1.0, -0.01)
        self.assertEqual(outcome["decision"], "reject")
        self.assertEqual(content, "old\n")
        self.assertEqual(count, 0)


class ArchiveAndRobustnessTest(unittest.TestCase):
    def test_bootstrap_ci_and_noise_floor(self):
        base = [{"run_samples": [{"decode_tok_s": x, "tpot_ms": 1, "ttft_ms": 2,
                                  "total_tok_s": 3, "wall_s": 4}]}
                for x in (100, 102, 98, 101, 103)]
        cand = [{"run_samples": [{"decode_tok_s": x, "tpot_ms": 1, "ttft_ms": 2,
                                  "total_tok_s": 3, "wall_s": 4}]}
                for x in (110, 112, 108, 111, 113)]
        for rows in (base, cand):
            for row in rows:
                row.update({"gpu_peak_mb": 100, "gpu_util_mean": 50})
        ab = _compare_samples(base, cand, [])
        self.assertGreater(ab["ci95_gain"][0], 0)
        self.assertGreater(ab["noise_floor"], 0)

    def test_noise_floor_blocks_marginal_gain(self):
        cfg = AgentConfig(workdir=tempfile.gettempdir())
        cfg.bench.cases = [{"tag": "bs1"}]
        loop = EvolutionLoop.__new__(EvolutionLoop)
        loop.cfg = cfg
        loop._eval_hashes = {}
        result = {"ok": True, "tag": "c", "case_tag": "bs1",
                  "gpu_peak_mb": 1000, "ab_baseline": {"gpu_peak_mb": 1000},
                  "ab": {"ok": True, "median_speedup": 1.02, "p25_gain": 0.01,
                         "noise_floor": 0.03, "ci95_gain": [0.005, 0.03]}}
        outcome = loop._judge(
            Hypothesis(hid="h", title="t", kind="config", rationale="r",
                       payload={"extra_args": ["--enable-graph"]}, origin="Qwen3-8B"),
            [result])
        self.assertEqual(outcome["decision"], "reject")
        self.assertIn("噪声地板", outcome["reason"])

    def test_holdout_and_screen_gate(self):
        cfg = AgentConfig(workdir=tempfile.gettempdir())
        cfg.bench.cases = [{"tag": "bs1"}]
        cfg.bench.holdout_cases = [{"tag": "h1"}]
        loop = EvolutionLoop.__new__(EvolutionLoop)
        loop.cfg = cfg
        loop._eval_hashes = {}
        loop._measure = lambda *a, **k: [
            {"ok": True, "case_tag": "h1", "gpu_peak_mb": 1,
             "ab": {"ok": True, "median_speedup": 1.01}}]
        self.assertTrue(loop._holdout([], None)["ok"])
        loop._measure = lambda *a, **k: [
            {"ok": True, "case_tag": "h1", "gpu_peak_mb": 1,
             "ab": {"ok": True, "median_speedup": 0.98}}]
        self.assertFalse(loop._holdout([], None)["ok"])
        self.assertIsNotNone(loop._screen_reject([
            {"ok": True, "ab": {"ok": True, "median_speedup": 0.99}}]))
        self.assertIsNone(loop._screen_reject([
            {"ok": True, "ab": {"ok": True, "median_speedup": 1.05}}]))

    def test_archive_keeps_elites_and_failures(self):
        from infinilm_agent.archive import Archive
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "archive.jsonl")
            archive = Archive(path)
            archive.add({"title": "good", "kind": "config", "decision": "accept",
                         "speedup": 0.2, "payload": {"extra_args": ["--enable-graph"]}})
            archive.add({"title": "bad", "kind": "patch", "decision": "reject",
                         "stage": "judge", "reason": "无收益"})
            summary = archive.summary()
            self.assertIn("[elite] good", summary)
            self.assertIn("[dead] bad", summary)
            self.assertEqual(len(Archive(path).records), 2)


if __name__ == "__main__":
    unittest.main()
