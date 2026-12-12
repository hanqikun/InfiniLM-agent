# InfiniLM 自主优化实验报告（qwen3_rsi_run14）

- 工作分支: `agent/auto`，最佳提交: `4c762dccbb3f8da097a838b32ad0480eab3c95c8`
- 已接受配置: `--enable-graph`
- 迭代轮数: 3

## 1. 基线性能（当前已接受配置）

基线命令参数: `--enable-graph`

| 用例 | TTFT(ms) | TPOT(ms) | decode tok/s | 总吞吐 tok/s | 显存(MB) |
| --- | --- | --- | --- | --- | --- |
| long_decode_4k | 8.98 | 2.78 | 360.22 | 344.02 | 3528.00 |
| long_prefill_8k | 10.87 | 2.84 | 352.24 | 302.56 | 3784.00 |
| long_bs4_2k | 11.83 | 3.25 | 1229.91 | 1120.88 | 3892.00 |

## 2. 最佳配置性能

| 用例 | decode tok/s | 相对基线 | 显存(MB) | 相对基线 |
| --- | --- | --- | --- | --- |
| long_decode_4k | 360.2 | +0.00% | 3528 | +0.00% |
| long_prefill_8k | 352.2 | +0.00% | 3784 | +0.00% |
| long_bs4_2k | 1229.9 | +0.00% | 3892 | +0.00% |

## 3. 迭代过程

### Round 1

| 实验 | 方案 | 类型 | 阶段 | 结论 | 主用例吞吐变化 | 说明 |
| --- | --- | --- | --- | --- | --- | --- |
| L1_L1_L1_L1_decode_overhead-001 | 启用 CUDA 图以减少 decode 固定开销 | config | no_op | reject | - | 参数已在当前最佳配置中: ['--enable-graph'] |
| L2_L3_L3_quant_opportunity-001 | 启用 W4 权重量化以减少权重带宽压力 | patch | generate | reject | - | 修复失败: 源码路径不在 allowlist: /data/models/Qwen2.5-0.5B-Instruct/csrc/models/qwen2/qwen2_for_causal_lm.cpp |
| L3_L1_L4_L4_L4_patch-001 | 优化 Rotary Embedding 的内存带宽效率 | patch | generate | reject | - | 修复失败: 源码路径不在 allowlist: /data/models/Qwen2.5-0.5B-Instruct/csrc/layers/rotary_embedding/rope.cpp |

### Round 2

| 实验 | 方案 | 类型 | 阶段 | 结论 | 主用例吞吐变化 | 说明 |
| --- | --- | --- | --- | --- | --- | --- |
| L1_L1_L2_L3_decode_overhead-002 | 启用 launch_amp 以减少 decode 固定开销 | config | validate_config | reject | - | 禁止或不完整的 harness 参数: --enable-launch-amp |
| L2_L4_L5_L6_quant_opportunity-002 | 启用 kv_cache_int8 以减少内存带宽压力 | config | validate_config | reject | - | 禁止或不完整的 harness 参数: --kv-cache-int8 |
| L3_L7_L8_L9_patch-002 | 优化 fused_linear 的 rank 验证逻辑 | patch | judge | reject | -0.96% | 主用例 median 吞吐 -0.96%（噪声地板 3.00%，CI95 下界 -3.17%），成对 p25 -1.73%，最差用例 -1.04%，显存回退 +0.00%（+0MB） |

### Round 3

| 实验 | 方案 | 类型 | 阶段 | 结论 | 主用例吞吐变化 | 说明 |
| --- | --- | --- | --- | --- | --- | --- |
| L1_L4_L5_L6_L7_patch-001 | 优化 fused_linear 的 rank 验证逻辑 | patch | generate | reject | - | 修复失败: 源码路径不在 allowlist: /data/models/Qwen2.5-0.5B-Instruct/csrc/layers/linear/fused_linear.cpp |
| L2_L5_L6_L7_L8_config-001 | 启用 Flash Attention 以优化注意力计算 | config | screen | reject | - | 粗筛未通过：主用例 +4.65%，最差 -6.12%（2 对） |
| L3_L6_L7_L8_L9_config-001 | 启用 chunked prefill 以优化长输入处理 | config | judge | reject | -0.34% | 主用例 median 吞吐 -0.34%（噪声地板 3.00%，CI95 下界 -1.77%），成对 p25 -1.34%，最差用例 -0.34%，显存回退 +0.00%（+0MB） |

## 4. 结论

接受标准：主用例 decode 吞吐提升 ≥ max(3%, 2×测量噪声)，bootstrap 95% 下界 > 0，成对 p25 ≥ 0，最差用例回退 ≤ 2%，显存不出现实质回退；搜索集通过后还必须在未参与筛选的留出负载上不退化。被接受的优化以配置/提交形式沉淀，逐条实验的补丁、构建日志、基准 JSON 与规划记录都在本 run 目录下，可用 `agent/configs/*.json` 复现。