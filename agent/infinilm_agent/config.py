"""Agent 全局配置：环境、构建、基准、LLM、判定门限。

配置来源优先级：默认值 < JSON 配置文件 < 环境变量。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class LLMConfig:
    # provider: "openai" 走任意 OpenAI 兼容接口；"rule" 用内置规则策略；"mock" 仅测试
    provider: str = "rule"
    base_url: str = ""
    api_key_env: str = "AGENT_LLM_API_KEY"
    model: str = ""
    temperature: float = 0.2
    max_tokens: int = 4096
    timeout_s: int = 120
    # 真实 LLM 实验必须显式成功，禁止静默用规则结果冒充模型成果。
    require_success: bool = False
    disable_thinking: bool = False
    # 单卡模式：由 Agent 启动原始 InfiniLM OpenAI 服务，规划结束立即关闭。
    managed_server: bool = False
    server_model: str = ""
    server_host: str = "127.0.0.1"
    server_port: int = 8000
    server_startup_timeout_s: int = 900
    server_num_blocks: int = 64
    server_max_cache_len: int = 32768
    server_extra_args: list[str] = field(default_factory=list)

    def api_key(self) -> str:
        return os.environ.get(self.api_key_env, "")


@dataclass
class BuildConfig:
    # 仓库内构建脚本（由 agent 维护，保证可复现）
    script: str = "scripts/agent_build.sh"
    timeout_s: int = 3600
    # 宿主机内存有限（20GB 容器），并发过高会被 OOM Killer 杀掉 cc1plus。
    jobs: int = 8
    # 构建产物校验：python -c "import infinilm"
    # infinilm 不是 pip 安装的（包在 <workdir>/python 下），bench/correctness
    # 靠 sys.path.insert("../python") 找到它；这里必须显式把 <workdir>/python
    # 放进 PYTHONPATH，否则 import 校验必报 ModuleNotFoundError（P7 曾踩坑）。
    check_cmd: str = (
        'cd {workdir} && INFINI_ROOT={infini_root} '
        'LD_LIBRARY_PATH={infini_root}/lib:$LD_LIBRARY_PATH '
        'PYTHONPATH={workdir}/python:$PYTHONPATH '
        'python -c "import infinilm; print(\'import-ok\')"'
    )


@dataclass
class BenchConfig:
    model: str = "/data/models/Qwen2.5-0.5B-Instruct"
    device: str = "cuda"
    dtype: str = "bfloat16"
    # 评测矩阵：decode 主导 + prefill 主导各一组
    cases: list[dict[str, Any]] = field(
        default_factory=lambda: [
            {"batch_size": 1, "input_len": 128, "output_len": 128, "tag": "bs1"},
            {"batch_size": 8, "input_len": 128, "output_len": 128, "tag": "bs8"},
            {"batch_size": 1, "input_len": 1024, "output_len": 64, "tag": "prefill"},
        ]
    )
    # 未参与假设筛选的留出负载：只有搜索集全部门限通过后才测量，
    # 用于抑制「越跑越熟悉测试集」的选择偏差（见 arXiv 2610.09239）。
    holdout_cases: list[dict[str, Any]] = field(default_factory=list)
    holdout_ab_repeat: int = 3
    repeat: int = 3
    warmup: int = 1
    # 每个候选都用独立进程与新鲜基线交错测量，避免只信单次均值。
    ab_repeat: int = 5
    # 代码补丁先做小样本粗筛，通过后再全量 A/B，节省昂贵构建后的测量预算。
    ab_repeat_screen: int = 2
    # W4 量化模型路径：w4_gptq 规则会把 --model 指向它；为空则跳过量化实验
    quant_model: str = "/data/models/Qwen2.5-0.5B-Instruct-GPTQ-Int4"


@dataclass
class Thresholds:
    # 主指标：decode 吞吐提升比例
    min_speedup: float = 0.03
    # 正确性：贪心解码输出需与基线逐 token 一致（前缀长度）
    correctness_prefix: int = 16
    # 允许的显存回退比例
    max_mem_regress: float = 0.05
    # 噪声地板：要求增益至少高于 2×MAD，且上限 5%，避免把抖动当收益。
    noise_z: float = 2.0
    max_noise_floor: float = 0.05
    # 留出负载门限：中位不退化、最差用例不低于 -2%。
    holdout_min_gain: float = 0.0
    holdout_worst_gain: float = -0.02


@dataclass
class AgentConfig:
    workdir: str = "/data/work/InfiniLM-agent"
    infini_root: str = "/data/infini"
    python: str = "python3"
    cuda_path: str = "/usr/local/cuda/bin"
    build: BuildConfig = field(default_factory=BuildConfig)
    bench: BenchConfig = field(default_factory=BenchConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    thresholds: Thresholds = field(default_factory=Thresholds)
    max_rounds: int = 4
    time_budget_s: int = 7200
    runs_dir: str = "runs"
    memory_file: str = "memory.jsonl"
    # 跨 run 的变体档案：保留成功与失败谱系，供 Planner 采样参考。
    archive_file: str = "archive.jsonl"
    # 每轮最多评估几个候选；接受一个后提前结束本轮（贪心锦标赛）。
    candidates_per_round: int = 3
    stop_after_accept: bool = True
    # 从持久记忆恢复的已知最优配置，用于「在已有收益上继续优化」。
    initial_extra_args: list[str] = field(default_factory=list)
    # 隔离 A/B 的 worktree 必须放在仓库外，否则 xmake 会把主仓库当成工程根。
    worktree_root: str = ""
    max_patch_repairs: int = 2
    patch_allowed_roots: list[str] = field(
        default_factory=lambda: ["csrc/", "python/infinilm/"])
    patch_max_files: int = 1

    @classmethod
    def load(cls, path: str | None = None) -> "AgentConfig":
        cfg = cls()
        if path and os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            cfg = _merge(cfg, data)
        # 环境变量覆盖（便于 CI/评测机注入）
        env_map = {
            "AGENT_MODEL": ("bench", "model"),
            "AGENT_WORKDIR": (None, "workdir"),
            "AGENT_INFINI_ROOT": (None, "infini_root"),
            "AGENT_LLM_PROVIDER": ("llm", "provider"),
            "AGENT_LLM_BASE_URL": ("llm", "base_url"),
            "AGENT_LLM_MODEL": ("llm", "model"),
            "AGENT_QUANT_MODEL": ("bench", "quant_model"),
            "AGENT_MAX_ROUNDS": (None, "max_rounds"),
        }
        for env, (sec, key) in env_map.items():
            val = os.environ.get(env)
            if val is None:
                continue
            obj = cfg if sec is None else getattr(cfg, sec)
            cur = getattr(obj, key)
            setattr(obj, key, type(cur)(val) if not isinstance(cur, str) else val)
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)


def _merge(obj, data):
    for k, v in data.items():
        if not hasattr(obj, k):
            continue
        cur = getattr(obj, k)
        if isinstance(v, dict) and not isinstance(cur, dict):
            _merge(cur, v)
        else:
            setattr(obj, k, v)
    return obj
