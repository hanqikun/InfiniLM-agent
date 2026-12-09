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

    def api_key(self) -> str:
        return os.environ.get(self.api_key_env, "")


@dataclass
class BuildConfig:
    # 仓库内构建脚本（由 agent 维护，保证可复现）
    script: str = "scripts/agent_build.sh"
    timeout_s: int = 3600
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
    repeat: int = 3
    warmup: int = 1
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
