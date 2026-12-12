# 边端推理引擎自进化（RSI）Agent：设计、实现与结果报告

> 目标：在真实硬件上，让 LLM（Qwen3-8B）自主识别引擎运行时的硬件与负载瓶颈，
> 自己提出假设、修改配置或代码、构建、验证正确性、做 A/B 性能判定，
> 接受则沉淀为新基线，拒绝则精确回滚，并把经验写入跨轮记忆。
>
> 约束：**不允许用规则或人工补丁冒充模型成果**；只有真实测量结果才算数；
> 优化不自动 commit/push，接受结果以「基线 commit + best_working_tree.diff」形式保留。

---

## 1. 结论先行

- 闭环已在真实服务器（RTX 4090 24GB）上用 **真实 Qwen3-8B + 原始 InfiniLM 引擎** 完整跑通，
  从硬件审计 → 诊断 → 模型提出假设 → 改码 → 构建 → 正确性 → 隔离 A/B → 接受/回滚 → 记忆，全链路可追溯。
- **唯一被统计门接受的进化**：run1 中 Qwen3-8B 依据实测诊断（`decode_overhead 66.8%`）
  自主提出 `--enable-graph`，5 对交错 A/B：bs1 **+32.9%**、bs8 **+40.0%**、prefill **+34.1%**，
  成对 p25 全为正，正确性 32/32 前缀一致 → 接受并成为后续所有 run 的基线。
- run9–run14 的代码补丁与配置假设全部被如实拒绝（含模型臆造参数、错误路径、收益低于噪声地板等），
  无人工干预通过。
- 离线微基准与长上下文实验表明：在当前目标（Qwen2.5-0.5B + 4090）上，decode 权重带宽已达
  78%–100% 峰值，剩余单点优化普遍 <3%，低于测量分辨率，因此 8B 难以再产出统计显著的改进。
  这不是闭环失效，而是目标已接近硬件上限。

证据目录：`runs/qwen3_rsi_run1` … `runs/qwen3_rsi_run14`，每个 run 含
`summary.json`、`report.md`、`round*.json`、`llm/`（模型原始请求/响应）、
`logs/`、`*.diff`、`archive.jsonl`、`memory.jsonl`。

---

## 2. 总体架构

```
agent/infinilm_agent/cli.py run --config <config>
└─ EvolutionLoop.run
   1. tools.hardware()                    → hardware.json
   2. bench_all(baseline=已接受配置)       → bench_baseline.json + 正确性参考(baseline.json)
   3. diagnose(results, nsys profile)     → diagnosis_baseline.md（瓶颈 + kernel 占比）
   4. 每轮：
        [Qwen3-8B 驻留] ManagedLLMServer → OpenAI /v1/chat/completions
              Planner/Coder：诊断 + 记忆 + 源码 → 假设（config 或 patch）
        [Qwen 进程组退出，显存归还目标引擎]
        config 假设：参数白名单 → 2 对粗筛 → 正确性 → 5 对 A/B → CI/噪声判定 → 留出复测 → 接受/拒绝
        patch  假设：edits→diff → 越权/可应用检查 → 构建 → 正确性
                     → 仓库外 worktree 构建未改动基线 → 5 对 A/B → 判定 → 接受(保留 diff) / 拒绝(git reverse)
        写入 archive.jsonl + memory.jsonl + roundN_*.json + 新一轮诊断
   5. summary.json / report.md / best_config.json / best_working_tree.diff
```

### 模块职责

| 模块 | 文件 | 职责 |
|---|---|---|
| 编排 | `agent/infinilm_agent/loop.py` | 实验流程、repair、A/B 判分、接受/回滚、留出门 |
| 假设生成 | `agent/infinilm_agent/planner.py` | Planner/Coder 分离，edits→diff，参数白名单，完整源码上下文 |
| 工具 | `agent/infinilm_agent/tools.py` | 构建、bench、成对统计、正确性、nsys profile、硬件审计 |
| 模型服务 | `agent/infinilm_agent/server.py` | Qwen3-8B 生命周期（规划时驻留，结束立即释放显存） |
| LLM 客户端 | `agent/infinilm_agent/llm.py` | OpenAI 兼容客户端，每轮请求/响应落 trace |
| 补丁安全 | `agent/infinilm_agent/workspace.py` | allowlist、`git apply --check`、精确 reverse |
| 档案 | `agent/infinilm_agent/archive.py` | elite/dead 变体档案，摘要进入下轮 Planner 上下文 |
| 诊断/报告 | `agent/infinilm_agent/analyze.py`、`report.py` | 瓶颈诊断、Markdown 报告 |
| 基准 | `bench/harness.py`、`bench/correctness.py` | 性能采样、逐 token 前缀正确性 |

---

## 3. 关键设计决策与理由

### 3.1 单卡两阶段分时（核心）
24GB 单卡要同时容纳 Qwen3-8B（约 17GB）和目标引擎。设计：
- 只在「规划 / 修复」阶段启动 Qwen3-8B 服务（`server.py`），规划结束立即按进程组
  SIGTERM → 45s 后 SIGKILL，确保目标引擎独占 GPU 做基准测试。
- 代价是每轮多一次模型加载（~2–3 分钟），换来干净的 A/B 显存环境。
- 理由：如果模型常驻，目标引擎的吞吐/显存测量会被污染，A/B 失真。

### 3.2 Planner / Coder / Judge 分离，禁止规则冒充
- Planner 只输出「改 config 还是改代码 + 理由」；Coder 只输出
  `{"edits":[{"file","search","replace"}]}`，由 harness 用 `difflib` 生成标准 diff
  （避免模型自己写 diff 时 hunk 头错位、字面 `\n` 等格式问题）。
- **Judge 是确定性统计门，不是 LLM 主观判断**。
- `llm.require_success=true` 时模型失败直接抛错，**禁止静默回退成规则**。
  `agent/tests/test_qwen_rsi.py` 有专门用例 `test_real_llm_mode_never_falls_back_to_rules`
  锁定这一点。
- 理由：自进化的「智能」必须来自模型，规则只能做安全护栏，不能产生优化建议。

### 3.3 补丁安全边界
- 只允许修改 `csrc/`、`python/infinilm/` 下**已存在**的源文件
  （.c/.cc/.cpp/.cu/.cuh/.h/.hpp/.py）。
- `patch_max_files=1`，禁止新增/删除/重命名/二进制/mode/submodule 变更。
- 模型给出 `search` 必须在目标文件中**恰好出现 1 次**，否则拒绝（防歧义替换）。
- `git apply --check` 通过才应用；拒绝时 `git apply --reverse` 精确回滚。
- 理由：单卡环境下一次构建 3–4 分钟，不能让模型随意删文件或越权改评测脚本。

### 3.4 统计判定（抗噪声、抗过拟合）
- base/candidate 各自独立进程、**交错 5 对**（偶数 base 先行、奇数 candidate 先行），
  消除启动顺序和时间漂移偏差。
- 比较 median 与成对 p25 gain；门槛：主用例 ≥3%、成对 p25 >0、最差用例 ≥-2%、
  显存回退 ≤5% 或 ≤512MB。
- 额外计算 **bootstrap 95% CI 与 MAD 噪声地板**：增益必须超过
  `max(3%, 2×MAD)` 且 CI 下界 >0 才接受（防止把噪声当成果，参考 Winner's Curse 论文）。
- config 候选先做 2 对粗筛，主用例 <-1% 直接淘汰，节省全量 A/B 时间。
- 通过搜索集后，必须在**未参与筛选的留出负载**（`holdout_cases`）上复测，
  中位不退化、最差 ≥-2% 才正式接受（防搜索集过拟合，参考 Harness-Delta Attribution）。
- 评测脚本只读：运行时对 `bench/*.py` 做 SHA-256，实验中被改动则拒绝计分
  （参考 Trusting Trust Revisited）。

### 3.5 接受但不 commit，拒绝精确回滚
- 接受时保留 `best_working_tree.diff`，更新 `accepted_extra` 与 `best`，
  **不自动 commit/push**（按用户约束）。
- 拒绝时精确 reverse，`git status -- csrc python/infinilm` 必须为空。
- `accepted_extra` 与 `best_config.json` 跨 run 通过 `initial_extra_args` 继承，
  实现「遗传」。

### 3.6 隔离基线 worktree
代码级 A/B 不能让基线用到候选的二进制：
- 候选在主仓库构建；基线在仓库外 `/data/work/.agent_worktrees/<run>/<attempt>` 的
  git worktree 构建。
- worktree 不自动初始化 submodule，由 `_link_third_party` 把 `third_party/` 缺失项
  符号链接到主仓库（实测解决 spdlog/json 头缺失）。
- xmake 会把「worktree 在仓库内」误判为工程根，因此 worktree 必须落在仓库外。

### 3.7 可追溯证据
每次 LLM 请求/响应、server 起停、构建日志、bench 原始样本、diff、决策理由全部落盘；
记忆写 `runs/memory.jsonl`，下轮 Planner 直接读。`origin` 字段标记每条假设来源
（`Qwen3-8B`），保证收益可追溯到模型决策。

---

## 4. 端到端运行流程

1. **环境审计**：`tools.hardware()` 采集 GPU、内存、磁盘、模型结构（`config.json`）。
2. **基线测量**：`bench_all` 跑全部用例，`correctness` 生成 greedy 参考输出。
3. **诊断**：`analyze.diagnose` + 可选 `nsys` profile（`torch.cuda.profiler.start/stop`
   配合 `--profile-range`），产出瓶颈、候选方向、kernel 占比。
4. **规划**：启动 Qwen3-8B → Planner 读诊断 + 档案摘要 + 已尝试集合 → 输出 ≤3 个假设。
5. **释放模型**：Qwen 退出。
6. **实验**（见 3.x）：config 或 patch 走完整门控；失败逐级 repair（最多 2 次）。
7. **记忆与下一轮**：写入 archive/memory，重新诊断（基线随接受结果更新）。
8. **收尾**：`summary.json`、`report.md`、`best_config.json`、`best_working_tree.diff`。

---

## 5. 硬件与环境

| 项 | 值 |
|---|---|
| GPU | NVIDIA RTX 4090 24GB（单卡） |
| 内存 | 20GB（`cc1plus` 在 `JOBS=64` 时会被 OOM，故 `build.jobs=8`） |
| CUDA / torch | CUDA 12.8 / torch 2.6 |
| 目标模型 | `/data/models/Qwen2.5-0.5B-Instruct`（bf16，0.5B） |
| Planner | `/data/models/Qwen3-8B`，经原始 InfiniLM `python/infinilm/server/inference_server.py` 暴露 OpenAI 接口 |
| 引擎前缀 | `/data/infini`（InfiniRT/InfiniOps） |
| 工作目录 | `/data/work/InfiniLM-agent` |

运行命令（远端）：
```bash
TAG=qwen3_rsi_run14 CONFIG=agent/configs/qwen3_rsi_longctx.json \
  bash scripts/run_agent.sh --rounds 3
```

注意：服务器的 `libtorch` 依赖 `/opt/hpcx/{ucx,ucc}/lib`，执行 Python 前必须
`LD_LIBRARY_PATH=/opt/hpcx/ucx/lib:/opt/hpcx/ucc/lib:/data/infini/lib`，
否则 `import torch` 报 `undefined symbol: ucs_config_doc_nop`。`scripts/run_agent.sh`
已在 `ToolBox` 环境变量中处理。

---

## 6. 实验结果

### 6.1 真实基线（`--enable-graph`，run1 接受后）
短上下文用例：bs1 463 tok/s、bs8 3035 tok/s、prefill 469 tok/s。
长上下文用例：4K decode 358 tok/s（TPOT 2.79ms，显存 3528MB）、8K prefill 355 tok/s。

### 6.2 各 run 结果

| run | 假设数 | 结果 | 说明 |
|---|---|---|---|
| run1 | 1 | **接受** | `--enable-graph`，+32.9%/+40.0%/+34.1% |
| run2–7 | — | 拒绝 | 空参数、mixed batching -7.3%、无收益；run6 基线构建失败（worktree 路径问题，已修） |
| run9 | 代码补丁 | 拒绝 | fused_linear 重复插入注册块，bs1 -0.68% |
| run10/11 | 3/轮 | 拒绝 | 模型臆造 `--enable-kernel-fusion` 等参数，mixed batching p25<0 |
| run13 | 9 | 拒绝 | KV-Cache INT8 +0.65%、RoPE +1.21% 均低于 3% 噪声门；W4 量化路径越权被拦 |
| run14（长上下文） | 9 | 拒绝 | flash-attn 仅 8K +2.37%、主用例 -0.61%；其余无收益或被护栏拦截 |

所有代码补丁均已精确回滚，`csrc/`、`python/infinilm/` 无残留改动。

### 6.3 离线微基准（判断优化空间）

**GEMV 带宽利用率**（RTX 4090，理论 1008 GB/s）：

| 矩阵 | 形状 | 当前 bf16 | 占峰值 |
|---|---|---|---|
| lm_head | 151936×896 | 271µs / 1004 GB/s | 99.7% |
| gate/up | 9728×896 | ~22µs | ~87% |
| QKV | 1152×896 | ~3.9µs | ~59% |

- Triton 重写 GEMV：lm_head 慢 10%、mlp_down 慢 72%，无空间。
- 引擎已用 `QKVParallelLinear` / `GateUpParallelLinear`，qkv 与 gate/up 本来就融合。
- **QKV+RoPE Triton 融合**：6.10µs vs 分离 4.18µs，手写 GEMM 输给 CUTLASS，不划算。
- **W4 GPTQ**：bs1 444 vs 463（-4.2%）、bs8 2677 vs 3035（-11.8%），当前引擎路径更慢。

结论：decode 每 token 权重 ~988MB，GEMV 占 75%，已达 78%–100% 峰值；
剩余单点优化普遍 <3%。

---

## 7. 为什么后续效果弱（根因分析）

按贡献度排序：

1. **目标接近硬件上限（主因）**：0.5B 在 4090 上 decode 带宽饱和，剩余空间 ~5% 且被切成十几个 1–2% 的小块；已接受的 +33–40% 来自 `--enable-graph` 消掉 22% 的 kernel 间隙，是结构性大洞，已被填掉。
2. **效应量低于测量分辨率**：噪声地板 1–3% MAD，5 对 CI 宽度 ±2–3%；1–2% 的真实改进不可分辨。我们选择不接受它们（避免过拟合），表现为「弱」。
3. **动作空间与优化形态不匹配**：剩下的工作是多算子融合（需 2–3 文件），但 `patch_max_files=1`；且缺仓库地图、缺 kernel→文件映射、缺编译前语法检查，模型常写错路径（run14 三次写成 `/data/models/.../csrc/...`）。
4. **`disable_thinking=true`**：为省时间关掉了 Qwen3 的推理链，补丁形态显示「没想清楚就写」（重复插入、非性能改动、路径张冠李戴）。
5. **搜索预算小**：3 轮 × ≤3 候选，单补丁从生成到判分约 8 分钟，8B 无法在一个 run 内学习。
6. **主用例锁死**：只看第一个用例，flash-attn 在 8K 的 +2.37%（CI 2.02–2.96）因主用例 -0.61% 被拒。

---

## 8. 如何复现

```bash
# 1. 准备：模型与引擎前缀（见第 5 节），安装依赖
pip install --break-system-packages -U fastapi uvicorn "jinja2<3.1.5"

# 2. 跑单元测试（17 项）
python -m unittest discover -s agent/tests

# 3. 启动真实闭环
TAG=qwen3_rsi_demo CONFIG=agent/configs/qwen3_rsi_resume.json \
  bash scripts/run_agent.sh --rounds 3
```

配置文件：
- `agent/configs/qwen3_rsi.json`：从零实验（`max_rounds=1`）。
- `agent/configs/qwen3_rsi_resume.json`：继承 `--enable-graph`，短上下文 3 用例。
- `agent/configs/qwen3_rsi_longctx.json`：4K/8K 长上下文 3 用例 + 2 留出用例。

---

## 9. 测试覆盖

`agent/tests/test_qwen_rsi.py`（17 项）覆盖：
补丁越权拦截、`git apply` check 与精确 reverse、非标准路径解析、参数白名单、
真实 LLM 模式禁规则回退、Coder 完整源码上下文、diff 归一化（补 `diff --git` 头、
还原字面 `\n`）、edits→diff 唯一性与 no-op 拒绝、成对 A/B 统计与 median、
接受不自动 commit、拒绝恢复、worktree 状态。

---

## 10. 局限与后续方向

- **当前已达**：参数级 + 局部代码级表型进化，带真实选择、遗传与记忆。
- **未达**：架构级变异（多文件协同、调度/内存布局重构）、记忆压缩与反思、跨任务迁移。
- 建议下一步（任选）：
  1. 开启 Qwen3 thinking，改善补丁质量（成本最低）。
  2. 用 nsys per-kernel device time 做候选筛选（方差比端到端小一个量级），端到端只做最终确认。
  3. 放开 2–3 文件补丁 + 仓库地图 + 编译前 `g++ -fsyntax-only` 检查，让融合类改动成为可能。
  4. 允许从 near-miss（+0.65%、+1.21%）继续组合/放大，而非每轮从零假设。
  5. 换目标模型或负载（7B / 更长上下文 / 投机解码 draft 模型），把进化压力放到有空间的地方。

---

## 11. 相关研究依据（设计借鉴）

- **The Winner's Curse in LLM Self-Improvement Loops**（arXiv 2610.09239）：小样本选择会高估收益，留出负载消除偏差 → 对应留出门。
- **Harness-Delta Attribution**（arXiv 2610.22466）：搜索集过拟合与额外推理算力是虚假收益主因 → 对应 holdout 与 CI 门。
- **Astra**（arXiv 2509.07506）：多智能体 + profiler 反馈优化 GPU kernel → 对应 Profiler 角色方向。
- **GPU Kernel Scientist**（ICML 2025 ES-FoMo，arXiv 2506.20807）：假设→实现→测量→反思循环。
- **AlphaEvolve / Darwin Gödel Machine**：进化档案 + 自然选择 + 自我修改 → 对应 `archive.py`。
- **Reflections on Trusting Trust, Revisited**（arXiv 2609.17817）：评测污染会遗传 → 对应 bench 只读校验。
