# InfiniLM 自主进化 Agent（赛题二）

一个面向 InfiniLM 推理引擎的自主优化 Agent：它会自己测基线、看 profile、提出优化假设、
改代码、编译、验证正确性、回测性能，并根据结果决定保留或回滚，形成闭环。

## 目录

```
agent/
  infinilm_agent/
    config.py      # 配置（环境 / 评测矩阵 / LLM / 判定门限）
    env.py         # 命令执行
    workspace.py   # git 快照、补丁应用与回滚
    llm.py         # OpenAI 兼容接口（可选）
    tools.py       # 构建 / 基准 / nsys 剖析 / 正确性
    analyze.py     # 性能诊断 -> 瓶颈清单
    planner.py     # 假设生成（规则知识库 + LLM）
    memory.py      # 实验记忆（jsonl）
    loop.py        # 闭环主控
    report.py      # 实验报告
    cli.py         # 命令行
  configs/default.json
  patches/index.json
bench/
  harness.py       # 统一性能基准（TTFT/TPOT/吞吐/显存/正确性探针）
  correctness.py   # 贪心解码正确性探针
scripts/
  agent_build.sh   # InfiniLM 增量构建
```

## 运行

```bash
# 0) 环境变量
export INFINI_ROOT=/data/infini
export PATH=/usr/local/cuda/bin:$PATH

# 1) 只测基线
python -m infinilm_agent.cli baseline --config agent/configs/default.json

# 2) 诊断（基线 + nsys kernel 热点）
python -m infinilm_agent.cli diagnose --config agent/configs/default.json

# 3) 自主优化闭环
python -m infinilm_agent.cli run --config agent/configs/default.json --rounds 3
```

## LLM 后端

默认 `provider=rule`：内置优化知识库按诊断信号排序，保证无外部模型也能完整闭环。
接入更强模型时配置：

```json
"llm": {"provider": "openai", "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat", "api_key_env": "AGENT_LLM_API_KEY"}
```

LLM 的每次交互都会落盘到 `runs/<run_id>/llm/`，用于复核「优化由 Agent 自主产生」。

## 判定规则

- 正确性：贪心解码逐 token 与基线一致；
- 性能：主用例 decode 吞吐提升 ≥ 3%，且没有用例回退 > 2%；
- 资源：显存回退不超过 5%。

满足条件的改动会以独立提交固定在 `agent/auto` 分支，其余自动 `git reset --hard` 回滚。
