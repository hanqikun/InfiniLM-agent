"""优化假设计划器：把「诊断 + 代码 + 历史」转成可执行的实验假设。

两条路径：
  * rule  —— 内置优化知识库，按诊断信号排序，保证无外部 LLM 也能闭环；
  * openai —— LLM 阅读代码摘要与诊断后产出补丁，能力更强，失败自动退回 rule。
"""

from __future__ import annotations

import difflib
import json
import os
import re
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
    origin: str = "rule"

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------- 知识库 ----------------
# 每条规则：诊断信号 -> 一个可验证的假设。rationale 引用相关顶会/系统工作，
# 让 Agent 的每次决策都有据可查（对齐「研究驱动的自主优化」定位）。
CONFIG_RULES = [
    {
        "id": "cuda_graph",
        "when": {"bottleneck": "decode_overhead"},
        "extra": ["--enable-graph"],
        "title": "decode 阶段启用 CUDA Graph 消除 kernel launch 开销",
        "expected": "TPOT 明显下降（launch-bound 场景常见 20%~40%）",
        "risk": "low",
        "rationale": "CUDA Graph 把重复的 decode kernel 序列捕获为可重放图，消除 host 端 "
                     "launch/调度固定开销；小 batch latency-bound 场景收益最大。",
    },
    {
        "id": "flash_attn",
        "when": {"bottleneck": "prefill_slow"},
        "extra": ["--attn", "flash-attn"],
        "title": "prefill 切换到 flash-attn 后端",
        "expected": "长输入 TTFT 下降",
        "risk": "low",
        "rationale": "FlashAttention（Dao et al., NeurIPS 2022）通过分块与 O(N) 显存降低 "
                     "prefill 注意力的 HBM 读写量。",
    },
    {
        "id": "cuda_graph_util",
        "when": {"bottleneck": "low_gpu_util"},
        "extra": ["--enable-graph"],
        "title": "低利用率场景启用 CUDA Graph 降低逐 step 调度开销",
        "expected": "TPOT 下降、GPU 利用率上升",
        "risk": "low",
        "rationale": "低 GPU 利用率常源于每 step 固定开销占比过高，CUDA Graph 缩短单 step "
                     "墙钟从而提升 SM 占用。",
    },
    {
        "id": "max_batch_up",
        "when": {"bottleneck": "low_gpu_util"},
        "extra": ["--max-batch-size", "16"],
        "title": "提高 max_batch_size 让调度器可聚合更多 decode 请求",
        "expected": "高并发 decode 吞吐提升",
        "risk": "low",
        "rationale": "连续批处理（continuous batching, vLLM, OSDI 2024）聚合更多请求以摊薄 "
                     "固定开销；低并发单请求下收益有限。",
    },
    # ---- 「冲顶尖」新增：暴露引擎已内置但未被利用的能力 ----
    {
        "id": "w4_gptq",
        "when": {"bottleneck": "quant_opportunity"},
        "extra": [],
        "inject_model": "quant_model",   # 把 --model 指向 cfg.bench.quant_model
        "title": "加载 W4 GPTQ 量化权重（Marlin kernel）降低权重读取带宽",
        "expected": "长上下文/带宽受限时 decode 吞吐提升、显存下降；小 batch 小模型可能负收益（需实测）",
        "risk": "medium",
        "rationale": "AWQ（MLSys 2024 Best Paper）+ Marlin（Frantar & Alistarh, 2024）W4A16："
                     "权重体积降至约 1/4，decode 阶段权重读取量同比下降；InfiniLM 已内置 "
                     "W4MarlinGemm 算子。对 0.5B/4090 小 batch 可能因 kernel 固定开销占比上升而变慢，"
                     "由实测判定——这正是 Agent 自主验证的价值。",
    },
    {
        "id": "pre_transpose",
        "when": {"bottleneck": "kernel_hotspot"},
        "extra": ["--pre-transpose"],
        "title": "packed GEMM 权重预转置（pre_transpose）",
        "expected": "GEMM 密集时吞吐提升；小模型可能因额外显存与转置开销负收益",
        "risk": "medium",
        "rationale": "权重预转置匹配 packed GEMM 的内存访问模式，减少运行时转置；仅当 GEMM 是热点时有益。",
    },
    {
        "id": "chunked_prefill",
        "when": {"bottleneck": "prefill_slow"},
        "extra": ["--chunked-prefill-size", "256"],
        "title": "启用 chunked prefill（块大小 256 = block_size）",
        "expected": "长 prompt 下 TTFT 下降、prefill/decode 调度更平滑",
        "risk": "low",
        "rationale": "Chunked Prefill（vLLM）把长 prefill 切成块与 decode 交替调度，降低长请求的 "
                     "首 token 延迟与调度抖动。块大小须 ≥ block_size（这里取 256）。",
    },
    {
        "id": "mixed_batching",
        "when": {"bottleneck": "low_gpu_util"},
        "extra": ["--enable-mixed-batching"],
        "title": "启用 prefill/decode 混合调度（mixed batching）",
        "expected": "高并发下 GPU 利用率与吞吐提升；低并发近似中性",
        "risk": "low",
        "rationale": "混合调度让 prefill 与 decode 共享同一 batch 填满 GPU（需 paged attention 支持）；"
                     "低并发单请求下收益不明显。",
    },
    {
        "id": "prefix_cache_off",
        "when": {"bottleneck": "decode_overhead"},
        "extra": ["--disable-prefix-caching"],
        "title": "关闭 prefix caching 以排除其对短请求的开销",
        "expected": "短请求、无共享前缀时 TPOT 可能略降；长请求/共享前缀则会变慢",
        "risk": "low",
        "rationale": "Prefix Caching / RadixAttention（SGLang 系列）复用 KV 前缀；当请求间无共享前缀时，"
                     "缓存维护本身是开销，关闭可观察净收益。",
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
        if self.llm.enabled:
            try:
                hyps = self._propose_llm(diag, memory_summary, tried)
                if hyps:
                    return hyps
                raise LLMError("LLM 未返回可执行假设")
            except (LLMError, ValueError, KeyError) as e:
                self._log(f"LLM 规划失败: {e}")
                if self.cfg.llm.require_success:
                    raise
        elif self.cfg.llm.require_success:
            raise LLMError("require_success=true，但 LLM 未启用")
        if self.cfg.llm.require_success:
            raise LLMError("真实 LLM 模式禁止规则回退")
        return self._propose_rules(diag, tried)

    # ---------- 规则策略 ----------
    def _propose_rules(self, diag: dict, tried: set[str]) -> list[Hypothesis]:
        bn = {b["id"] for b in diag.get("bottlenecks", [])}
        out: list[Hypothesis] = []
        idx = 0
        for rule in CONFIG_RULES:
            if rule["when"]["bottleneck"] not in bn or rule["id"] in tried:
                continue
            extra = list(rule.get("extra", []))
            # 量化类规则把 --model 指向独立的量化权重目录
            inject = rule.get("inject_model")
            if inject:
                path = getattr(self.cfg.bench, inject, "")
                if not path:
                    self._log(f"规则 {rule['id']} 跳过：未配置 {inject}")
                    continue
                extra = ["--model", path] + extra
            idx += 1
            out.append(Hypothesis(
                hid=f"R{idx}_{rule['id']}", title=rule["title"], kind="config",
                rationale=rule.get("rationale") or (
                    f"诊断命中 {rule['when']['bottleneck']}；通过参数注入验证假设"),
                payload={"extra_args": extra, "rule": rule["id"]},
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

    # ---------- LLM 策略：Planner 选题，Coder 看完整源码后生成补丁 ----------
    def _propose_llm(self, diag: dict, memory_summary: str,
                     tried: set[str]) -> list[Hypothesis]:
        prompt = _PLAN_PROMPT.format(
            diagnosis=json.dumps(diag, ensure_ascii=False, indent=2)[:14000],
            code=self._source_catalog()[:16000],
            memory=memory_summary[:6000],
            tried=", ".join(sorted(tried)) or "(无)",
            max_files=self.cfg.patch_max_files,
            max_hyps=self.cfg.candidates_per_round,
        )
        data = parse_json_block(self.llm.chat(_PLAN_SYSTEM, prompt))
        out = []
        for i, item in enumerate(data.get("hypotheses", [])[:self.cfg.candidates_per_round]):
            kind = item.get("kind", "config")
            raw_id = str(item.get("id") or f"hyp{i+1}")
            if raw_id in tried or kind not in ("config", "patch"):
                continue
            args = item.get("extra_args") or []
            if kind == "config" and (not args or not all(isinstance(a, str) for a in args)):
                # 空参数假设等于什么都没改，跑一轮只会把噪声当结论。
                self._log(f"丢弃空参数假设 {raw_id}")
                continue
            hid = f"L{i+1}_{re.sub(r'[^A-Za-z0-9_.-]', '-', raw_id)[:60]}"
            files = item.get("files") or []
            if not isinstance(files, list):
                raise ValueError("hypothesis.files 必须是数组")
            h = Hypothesis(
                hid=hid, title=str(item.get("title") or raw_id), kind=kind,
                rationale=str(item.get("rationale") or ""),
                payload=({"extra_args": args,
                          "llm_generated": True} if kind == "config" else {
                              "files": [str(x) for x in files], "diff": "",
                              "llm_generated": True}),
                expected=str(item.get("expected") or ""),
                risk=str(item.get("risk") or "medium"),
                origin=self.cfg.llm.model or "openai")
            if kind == "patch":
                try:
                    h.payload["diff"] = self._generate_patch(h, diag)
                except (LLMError, ValueError, KeyError) as exc:
                    # 保留失败假设，让闭环在显式 repair 阶段反馈真实错误。
                    h.payload["generation_error"] = str(exc)
                    self._log(f"{hid} 初次 Coder 生成失败: {exc}")
            out.append(h)
        return out

    def _generate_patch(self, h: Hypothesis, diag: dict) -> str:
        files = h.payload.get("files") or []
        if not files:
            raise ValueError("patch 假设没有声明源码文件")
        code = self._full_code_context(files)
        prompt = _CODE_PROMPT.format(
            plan=json.dumps({k: v for k, v in h.to_dict().items() if k != "payload"},
                            ensure_ascii=False, indent=2),
            diagnosis=json.dumps(diag, ensure_ascii=False, indent=2)[:10000],
            code=code,
        )
        text = self.llm.chat(_CODE_SYSTEM, prompt, temperature=0.1)
        return self._diff_from_response(text)

    def _diff_from_response(self, text: str) -> str:
        """优先用模型给的 search/replace 片段确定性生成 diff；再退回原始 diff。"""
        try:
            data = parse_json_block(text)
        except (LLMError, ValueError, KeyError):
            data = {}
        if isinstance(data.get("edits"), list) and data["edits"]:
            return self._diff_from_edits(data["edits"])
        diff = data.get("diff") or ""
        if not diff.strip():
            diff = _extract_raw_diff(text)
        if not diff.strip():
            raise ValueError("Coder 输出中没有 edits 或 unified diff")
        return _normalize_diff(diff) + "\n"

    def _diff_from_edits(self, edits: list[dict]) -> str:
        """把精确片段替换变成合法 unified diff，避免 8B 模型手写 hunk 头出错。"""
        by_file: dict[str, list[tuple[str, str]]] = {}
        for item in edits:
            if not isinstance(item, dict):
                raise ValueError("edit 必须是对象")
            rel = str(item.get("file") or "").strip()
            search = item.get("search")
            replace = item.get("replace")
            if not rel or not isinstance(search, str) or not isinstance(replace, str):
                raise ValueError("edit 需要 file/search/replace 三个字段")
            if not search:
                raise ValueError("edit.search 不能为空")
            by_file.setdefault(rel, []).append((search, replace))
        if len(by_file) > self.cfg.patch_max_files:
            raise ValueError(f"改动文件数超过 {self.cfg.patch_max_files}")
        chunks = []
        for rel, pairs in by_file.items():
            if not rel.startswith(tuple(self.cfg.patch_allowed_roots)):
                raise ValueError(f"源码路径不在 allowlist: {rel}")
            if not os.path.isfile(os.path.join(self.ws.root, rel)):
                raise ValueError(f"源码不存在: {rel}")
            orig = self.ws.read(rel, max_bytes=200000)
            new = orig
            for search, replace in pairs:
                count = new.count(search)
                if count != 1:
                    raise ValueError(f"search 片段在 {rel} 中出现 {count} 次，必须恰好 1 次")
                new = new.replace(search, replace, 1)
            if new == orig:
                raise ValueError(f"{rel} 没有实际改动")
            body = "".join(difflib.unified_diff(
                orig.splitlines(True), new.splitlines(True),
                fromfile=f"a/{rel}", tofile=f"b/{rel}", n=3))
            if not body.strip():
                raise ValueError(f"{rel} 生成 diff 为空")
            chunks.append(f"diff --git a/{rel} b/{rel}\n{body}")
        return "\n".join(chunks)

    def repair(self, h: Hypothesis, stage: str, feedback: str) -> Hypothesis:
        """Coder/Judge 反馈环：把 apply/build/correctness 的真实错误交回模型。"""
        if not h.payload.get("llm_generated"):
            raise LLMError("只有真实 LLM 假设可以进入 repair")
        code = (self._full_code_context(h.payload.get("files") or [])
                if h.kind == "patch" and h.payload.get("files") else self._source_catalog())
        prompt = _REPAIR_PROMPT.format(
            stage=stage, feedback=feedback[:10000],
            hypothesis=json.dumps(h.to_dict(), ensure_ascii=False, indent=2)[:24000],
            code=code[:50000], max_files=self.cfg.patch_max_files,
        )
        text = self.llm.chat(_CODE_SYSTEM, prompt, temperature=0.1)
        data = {}
        try:
            data = parse_json_block(text)
        except (LLMError, ValueError, KeyError):
            data = {}
        if h.kind == "patch":
            h.payload.pop("generation_error", None)
            try:
                h.payload["diff"] = self._diff_from_response(text)
            except (LLMError, ValueError) as exc:
                # 与初次生成一致：保留失败结果，交给闭环下一轮 repair 处理。
                h.payload["generation_error"] = str(exc)
            if data.get("files"):
                h.payload["files"] = [str(x) for x in data["files"]]
        else:
            # 模型有时直接给裸 JSON 数组 ["--attn", "paged-attn"]，也接受。
            extra = data.get("extra_args") if isinstance(data, dict) else None
            if extra is None:
                start, end = text.find("["), text.rfind("]")
                if start >= 0 and end > start:
                    try:
                        candidate = json.loads(text[start:end + 1])
                    except ValueError:
                        candidate = None
                    if isinstance(candidate, list):
                        extra = candidate
            if not isinstance(extra, list):
                raise LLMError("repair 未返回合法 extra_args")
            h.payload["extra_args"] = [str(x) for x in extra]
        h.payload["repair_count"] = h.payload.get("repair_count", 0) + 1
        if h.kind != "patch":
            h.payload.pop("generation_error", None)
        return h

    def _source_catalog(self) -> str:
        wanted = [rel for rule in CODE_RULES for rel in rule["files"]]
        model_file = ("csrc/models/qwen3/qwen3_for_causal_lm.cpp"
                      if "qwen3" in self.cfg.bench.model.lower() else
                      "csrc/models/qwen2/qwen2_for_causal_lm.cpp")
        wanted.append(model_file)
        chunks = []
        for rel in dict.fromkeys(wanted):
            path = os.path.join(self.ws.root, rel)
            if not os.path.isfile(path):
                continue
            size = os.path.getsize(path)
            allowed = rel.startswith(tuple(self.cfg.patch_allowed_roots))
            patchable = allowed and size <= 50000
            chunks.append(
                f"### {rel}\nbytes={size} patchable={str(patchable).lower()}\n"
                f"{self.ws.file_outline(rel)}")
        return "\n\n".join(chunks)

    def _full_code_context(self, files: list[str]) -> str:
        if len(files) > self.cfg.patch_max_files:
            raise ValueError(f"声明文件数超过 {self.cfg.patch_max_files}")
        chunks = []
        for rel in files:
            if not rel.startswith(tuple(self.cfg.patch_allowed_roots)):
                raise ValueError(f"源码路径不在 allowlist: {rel}")
            path = os.path.join(self.ws.root, rel)
            if not os.path.isfile(path):
                raise ValueError(f"源码不存在: {rel}")
            if os.path.getsize(path) > 50000:
                raise ValueError(f"源码超过 50000 bytes，请改选更聚焦的小文件: {rel}")
            # 只有未截断的完整文件才交给 Coder，避免凭函数轮廓猜行号。
            chunks.append(f"### FILE: {rel}\n{self.ws.read(rel, max_bytes=50001)}")
        return "\n\n".join(chunks)

    def _log(self, msg: str) -> None:
        os.makedirs(self.run_dir, exist_ok=True)
        with open(os.path.join(self.run_dir, "planner.log"), "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


_PLAN_SYSTEM = """你是 InfiniLM 推理引擎 RSI Agent 的 Planner。必须根据硬件、负载、实测诊断和历史记忆选题。
优先小、可逆、能客观验证的优化；没有证据时不要声称有收益。严格输出合法 JSON，不输出 Markdown 或注释。"""

_PLAN_PROMPT = """## 硬件、负载与性能诊断
{diagnosis}

## 可检索源码目录
patchable=true 表示下一步可以读取完整文件并修改；patch 只能选这些文件，最多 {max_files} 个。
{code}

## 已尝试实验
{tried}

## 变体档案（成功的机制可复用；dead 的不要再提）
{memory}

## 可选动作表（config 只能从这里取值，且 extra_args 不能为空）
- decode_overhead / low_gpu_util 明显 → ["--enable-graph"]
- prefill 慢（长输入 TTFT 高） → ["--chunked-prefill-size", "256"] 或 ["--attn", "flash-attn"]
- 高并发 bs8 吞吐低、利用率低 → ["--enable-mixed-batching"] 或 ["--max-batch-size", "16"]
- 短请求无共享前缀、缓存维护是开销 → ["--disable-prefix-caching"]
- GEMM 权重访存模式不匹配 → ["--pre-transpose"]

规则：
1. 已在上表之外、或历史记忆中被拒绝的做法不要重复提出；
2. 若上表动作都已在历史中被拒绝，且存在 patchable=true 的源码文件，请提出 kind=patch 并给出具体 files（只选 1 个文件）；
3. config 的 extra_args 必须非空；空参数会被直接丢弃。

请给出最多 {max_hyps} 个互相独立、证据充分的新假设（按优先级排序）；harness 会依次做小样本粗筛。
若只有一个高置信假设，给 1 个即可。patch 此处只选题，不要生成 diff。
输出格式：
{{
  "hypotheses": [{{
    "id": "短横线标识", "title": "一句话标题", "kind": "config|patch",
    "rationale": "证据与预期机制", "extra_args": [],
    "files": ["patchable=true 的现有源码文件"],
    "expected": "预期指标变化", "risk": "low|medium|high"
  }}]
}}"""

_CODE_SYSTEM = """你是 InfiniLM RSI Agent 的 Coder。你根据给定完整源码和真实反馈给出精确的代码替换片段。
只输出合法 JSON。不得修改评测、Agent、脚本或新增/删除文件。"""

_CODE_PROMPT = """## 已选定假设
{plan}

## 实测诊断
{diagnosis}

## 完整源码（未截断，可直接复制片段）
{code}

不要手写 hunk 行号。改为给出精确的替换片段，由工具生成补丁。严格输出 JSON：
{{"edits": [{{"file": "csrc/...", "search": "从源码逐字符复制的原片段", "replace": "替换后的片段"}}]}}
要求：
- 只改 1 个文件，改动尽量小；
- search 必须与源码完全一致（含缩进与换行），且在文件中只出现一次；
- 禁止只改注释、日志文案或空白，必须有可观测的运行时行为变化。"""

_REPAIR_PROMPT = """## Judge 失败阶段
{stage}

## 真实工具反馈
{feedback}

## 上一版假设/补丁
{hypothesis}

## 完整源码或可选源码目录
{code}

修复失败，而不是解释失败。patch 仍只能改原计划文件且最多 {max_files} 个。
- patch：输出 JSON {{"edits": [{{"file": "原计划文件", "search": "逐字符复制的原片段", "replace": "新片段"}}]}}，search 必须在文件中唯一；
- config：只输出 JSON {{"extra_args": ["合法 harness 参数"]}}。
不要输出 Markdown，不要改 benchmark、Agent 或构建脚本。"""


def _extract_raw_diff(text: str) -> str:
    start = text.find("diff --git ")
    if start < 0:
        start = text.find("--- a/")
    if start < 0:
        return ""
    diff = text[start:].strip()
    if diff.endswith("```"):
        diff = diff[:-3].rstrip()
    return _normalize_diff(diff) + "\n"


def _normalize_diff(diff: str) -> str:
    """兼容模型只给 ---/+++ 头、或把换行写成字面 \\n 的两种常见偏差。"""
    if diff.count("\n") <= 1 and "\\n" in diff:
        diff = diff.replace("\\n", "\n")
    if "diff --git " not in diff and "--- a/" in diff:
        lines = diff.splitlines()
        out, i = [], 0
        while i < len(lines):
            line = lines[i]
            if line.startswith("--- a/") and i + 1 < len(lines) and lines[i + 1].startswith("+++ b/"):
                path = line[6:].strip()
                out.append(f"diff --git a/{path} b/{path}")
            out.append(line)
            i += 1
        diff = "\n".join(out)
    return diff.rstrip()


def validate_config_args(args: list[str]) -> list[str]:
    """限制 LLM 只能调公开性能参数，不能替换模型或篡改评估输出。"""
    if not isinstance(args, list) or not all(isinstance(x, str) for x in args):
        raise ValueError("extra_args 必须是字符串数组")
    flags = {"--enable-graph", "--pre-transpose", "--disable-prefix-caching",
             "--enable-mixed-batching"}
    valued = {"--attn", "--chunked-prefill-size", "--max-batch-size",
              "--num-blocks", "--block-size"}
    out, i = [], 0
    while i < len(args):
        flag = args[i]
        if flag in flags:
            out.append(flag)
            i += 1
            continue
        if flag not in valued or i + 1 >= len(args):
            raise ValueError(f"禁止或不完整的 harness 参数: {flag}")
        value = args[i + 1]
        if value.startswith("--"):
            raise ValueError(f"参数缺值: {flag}")
        if flag == "--attn":
            if value not in ("paged-attn", "flash-attn"):
                raise ValueError(f"非法 attention 后端: {value}")
        else:
            number = int(value)
            limits = {"--chunked-prefill-size": (0, 8192),
                      "--max-batch-size": (1, 64),
                      "--num-blocks": (1, 4096),
                      "--block-size": (16, 1024)}
            lo, hi = limits[flag]
            if not lo <= number <= hi:
                raise ValueError(f"{flag} 超出安全范围: {number}")
        out.extend([flag, value])
        i += 2
    return out
