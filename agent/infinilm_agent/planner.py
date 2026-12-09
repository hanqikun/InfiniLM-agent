"""优化假设计划器：把「诊断 + 代码 + 历史」转成可执行的实验假设。

两条路径：
  * rule  —— 内置优化知识库，按诊断信号排序，保证无外部 LLM 也能闭环；
  * openai —— LLM 阅读代码摘要与诊断后产出补丁，能力更强，失败自动退回 rule。
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, asdict

from .config import AgentConfig
from .llm import LLMClient, LLMError, parse_json_block
from .workspace import Workspace


@dataclass
class Hypothesis:
    hid: str
    title: str
    kind: str                      # config | patch
    rationale: str
    payload: dict = field(default_factory=dict)
    expected: str = ""
    risk: str = "low"

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------- 知识库 ----------------
# 每条规则：诊断信号 -> 一个可验证的假设
CONFIG_RULES = [
    {
        "id": "cuda_graph",
        "when": {"bottleneck": "decode_overhead"},
        "extra": ["--enable-graph"],
        "title": "decode 阶段启用 CUDA Graph 消除 kernel launch 开销",
        "expected": "TPOT 明显下降（launch-bound 场景常见 20%~40%）",
        "risk": "low",
    },
    {
        "id": "flash_attn",
        "when": {"bottleneck": "prefill_slow"},
        "extra": ["--attn", "flash-attn"],
        "title": "prefill 切换到 flash-attn 后端",
        "expected": "长输入 TTFT 下降",
        "risk": "low",
    },
    {
        "id": "cuda_graph_util",
        "when": {"bottleneck": "low_gpu_util"},
        "extra": ["--enable-graph"],
        "title": "低利用率场景启用 CUDA Graph 降低逐 step 调度开销",
        "expected": "TPOT 下降、GPU 利用率上升",
        "risk": "low",
    },
    {
        "id": "max_batch_up",
        "when": {"bottleneck": "low_gpu_util"},
        "extra": ["--max-batch-size", "16"],
        "title": "提高 max_batch_size 让调度器可聚合更多 decode 请求",
        "expected": "高并发 decode 吞吐提升",
        "risk": "low",
    },
]

CODE_RULES = [
    {
        "id": "graph_decode",
        "when": {"bottleneck": "decode_overhead"},
        "title": "为纯 decode 路径实现可复用 CUDA Graph 捕获",
        "files": ["csrc/engine/infer_engine.cpp", "csrc/execution/graph/graph.cc"],
        "expected": "launch 次数与 Python/C++ 调度开销下降",
        "risk": "medium",
    },
    {
        "id": "fused_qkv",
        "when": {"bottleneck": "kernel_hotspot"},
        "title": "注意力 Q/K/V 投影融合为单次 GEMM",
        "files": ["csrc/models/qwen2/qwen2_for_causal_lm.cpp",
                  "csrc/layers/linear/fused_linear.cpp"],
        "expected": "减少 GEMM 次数与中间张量读写",
        "risk": "medium",
    },
    {
        "id": "rope_fuse",
        "when": {"bottleneck": "decode_overhead"},
        "title": "RoPE 与 KV cache 写入融合，减少小 kernel 数量",
        "files": ["csrc/layers/rotary_embedding/rope.cpp",
                  "csrc/layers/attention/backends/paged_attn.cpp"],
        "expected": "每 step kernel 数减少",
        "risk": "medium",
    },
]


class Planner:
    def __init__(self, cfg: AgentConfig, ws: Workspace, llm: LLMClient,
                 run_dir: str):
        self.cfg = cfg
        self.ws = ws
        self.llm = llm
        self.run_dir = run_dir
        self.patch_dir = os.path.join(cfg.workdir, "agent", "patches")

    # ---------- 对外 ----------
    def propose(self, diag: dict, memory_summary: str,
                tried: set[str]) -> list[Hypothesis]:
        hyps: list[Hypothesis] = []
        if self.llm.enabled:
            try:
                hyps = self._propose_llm(diag, memory_summary, tried)
            except (LLMError, ValueError, KeyError) as e:
                self._log(f"LLM 规划失败，回退规则策略: {e}")
        if not hyps:
            hyps = self._propose_rules(diag, tried)
        return hyps

    # ---------- 规则策略 ----------
    def _propose_rules(self, diag: dict, tried: set[str]) -> list[Hypothesis]:
        bn = {b["id"] for b in diag.get("bottlenecks", [])}
        out: list[Hypothesis] = []
        idx = 0
        for rule in CONFIG_RULES:
            if rule["when"]["bottleneck"] in bn and rule["id"] not in tried:
                idx += 1
                out.append(Hypothesis(
                    hid=f"R{idx}_{rule['id']}", title=rule["title"], kind="config",
                    rationale=f"诊断命中 {rule['when']['bottleneck']}；"
                              f"通过参数注入验证假设",
                    payload={"extra_args": rule["extra"], "rule": rule["id"]},
                    expected=rule["expected"], risk=rule["risk"]))
        # 补丁库中已人工验证过的代码级方案
        for name, meta in self._patch_library().items():
            if name in tried:
                continue
            out.append(Hypothesis(
                hid=f"P{len(out)+1}_{name}", title=meta["title"], kind="patch",
                rationale=meta.get("rationale", "知识库补丁"),
                payload={"patch": meta["file"], "name": name},
                expected=meta.get("expected", ""), risk=meta.get("risk", "medium")))
        return out

    def _patch_library(self) -> dict:
        index = os.path.join(self.patch_dir, "index.json")
        if not os.path.isfile(index):
            return {}
        with open(index, "r", encoding="utf-8") as f:
            return json.load(f)

    # ---------- LLM 策略 ----------
    def _propose_llm(self, diag: dict, memory_summary: str,
                     tried: set[str]) -> list[Hypothesis]:
        ctx = self._code_context(diag)
        prompt = _PLAN_PROMPT.format(
            diagnosis=json.dumps(diag, ensure_ascii=False, indent=2)[:6000],
            code=ctx[:12000],
            memory=memory_summary,
            tried=", ".join(sorted(tried)) or "(无)",
        )
        text = self.llm.chat(_PLAN_SYSTEM, prompt)
        data = parse_json_block(text)
        out = []
        for i, item in enumerate(data.get("hypotheses", [])[:4]):
            kind = item.get("kind", "config")
            if item.get("id") in tried:
                continue
            h = Hypothesis(
                hid=f"L{i+1}_{item.get('id', 'hyp')}",
                title=item.get("title", ""),
                kind=kind,
                rationale=item.get("rationale", ""),
                payload=({"extra_args": item.get("extra_args", [])} if kind == "config"
                         else {"diff": item.get("diff", ""),
                               "files": item.get("files", [])}),
                expected=item.get("expected", ""),
                risk=item.get("risk", "medium"),
            )
            if kind == "patch" and not h.payload.get("diff"):
                continue
            out.append(h)
        return out

    def _code_context(self, diag: dict) -> str:
        """按瓶颈挑相关文件，抽结构轮廓 + 关键片段，控制 token 体积。"""
        wanted: list[str] = []
        for b in diag.get("bottlenecks", []):
            for rid in b.get("candidates", []):
                for r in CODE_RULES:
                    if r["id"] == rid:
                        wanted.extend(r["files"])
        files = list(dict.fromkeys(wanted))[:4]
        chunks = []
        for rel in files:
            if not self.ws.exists(rel):
                continue
            outline = self.ws.file_outline(rel)
            chunks.append(f"### {rel}\n{outline}")
        return "\n\n".join(chunks)

    def _log(self, msg: str) -> None:
        os.makedirs(self.run_dir, exist_ok=True)
        with open(os.path.join(self.run_dir, "planner.log"), "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


_PLAN_SYSTEM = """你是 InfiniLM 推理引擎的性能优化专家。你在一个自主进化 Agent 中负责提出优化假设。
要求：
1. 只提出能被基准测试客观验证的改动；
2. 优先低风险、收益明确的方案；
3. 若给出代码补丁，必须是可被 `git apply` 应用的 unified diff，且只改动给定文件；
4. 严格输出 JSON。"""

_PLAN_PROMPT = """## 当前性能诊断
{diagnosis}

## 相关代码结构（函数/类签名）
{code}

## 已尝试过的实验
{tried}

## 历史实验结果
{memory}

请给出 1-3 个新的优化假设，严格输出：
{{
  "hypotheses": [
    {{
      "id": "短横线标识",
      "title": "一句话标题",
      "kind": "config|patch",
      "rationale": "为什么这个改动能解决诊断中的瓶颈",
      "extra_args": ["--enable-graph"],      // kind=config 时给 harness 参数
      "files": ["csrc/..."],                  // kind=patch 时给改动文件
      "diff": "diff --git ...",               // kind=patch 时给 unified diff
      "expected": "预期指标变化",
      "risk": "low|medium|high"
    }}
  ]
}}"""
