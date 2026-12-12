# InfiniLM 自主优化实验报告（qwen3_rsi_run13）

- 工作分支: `agent/auto`，最佳提交: `4c762dccbb3f8da097a838b32ad0480eab3c95c8`
- 已接受配置: `--enable-graph`
- 迭代轮数: 3

## 1. 基线性能（当前已接受配置）

基线命令参数: `--enable-graph`

| 用例 | TTFT(ms) | TPOT(ms) | decode tok/s | 总吞吐 tok/s | 显存(MB) |
| --- | --- | --- | --- | --- | --- |
| bs1 | 4.08 | 2.16 | 463.36 | 453.02 | 3304.00 |
| bs8 | 9.61 | 2.64 | 3035.23 | 2870.46 | 3590.00 |
| prefill | 8.03 | 2.15 | 465.67 | 433.77 | 3368.00 |

## 2. 最佳配置性能

| 用例 | decode tok/s | 相对基线 | 显存(MB) | 相对基线 |
| --- | --- | --- | --- | --- |
| bs1 | 463.4 | +0.00% | 3304 | +0.00% |
| bs8 | 3035.2 | +0.00% | 3590 | +0.00% |
| prefill | 465.7 | +0.00% | 3368 | +0.00% |

## 3. 迭代过程

### Round 1

| 实验 | 方案 | 类型 | 结论 | 主用例吞吐变化 | 说明 |
| --- | --- | --- | --- | --- | --- |
| L1_L1_decode_overhead-003 | 启用 CUDA 图以减少 decode 固定开销 | config | reject | - | 参数已在当前最佳配置中: ['--enable-graph'] |
| L2_L2_low_gpu_util-002 | 启用混合批处理以提升 GPU 利用率 | config | reject | -0.40% | 主用例 median 吞吐 -0.40%（噪声地板 3.00%，CI95 下界 -5.97%），成对 p25 -1.55%，最差用例 -1.11%，显存回退 + |
| L3_L3_quant_opportunity-001 | 启用 W4 权重量化以减少权重带宽压力 | patch | reject | - | 修复失败: 源码路径不在 allowlist: /data/models/Qwen2.5-0.5B-Instruct/csrc/models/qwen2/qwe |

### Round 2

| 实验 | 方案 | 类型 | 结论 | 主用例吞吐变化 | 说明 |
| --- | --- | --- | --- | --- | --- |
| L1_L1_L1_decode_overhead-004 | 启用 kernel_fusion 以减少 decode 固定开销 | config | reject | - | 禁止或不完整的 harness 参数: --enable-kernel-fusion |
| L2_L2_L2_low_gpu_util-003 | 启用 batch_scheduling 以提升 GPU 利用率 | config | reject | - | 禁止或不完整的 harness 参数: --enable-batch-scheduling |
| L3_L3_L3_quant_opportunity-002 | 启用 kv_cache_int8 以减少内存带宽压力 | patch | reject | +0.65% | 主用例 median 吞吐 +0.65%（噪声地板 3.00%，CI95 下界 +0.31%），成对 p25 +0.30%，最差用例 -0.34%，显存回退 + |

### Round 3

| 实验 | 方案 | 类型 | 结论 | 主用例吞吐变化 | 说明 |
| --- | --- | --- | --- | --- | --- |
| L1_L4_L4_L4_patch-001 | 优化 Rotary Embedding 的内存带宽效率 | patch | reject | +1.21% | 主用例 median 吞吐 +1.21%（噪声地板 3.00%，CI95 下界 -0.15%），成对 p25 +0.10%，最差用例 -1.20%，显存回退 + |
| L2_L4_L4_L4_config-002 | 启用 chunked prefill 以优化长输入处理 | config | reject | -0.22% | 主用例 median 吞吐 -0.22%（噪声地板 3.00%，CI95 下界 -0.37%），成对 p25 -0.26%，最差用例 -0.22%，显存回退 + |
| L3_L4_L4_L4_config-003 | 启用 Flash Attention 以优化注意力计算 | config | reject | +0.10% | 主用例 median 吞吐 +0.10%（噪声地板 3.00%，CI95 下界 -0.71%），成对 p25 -0.03%，最差用例 -0.09%，显存回退 + |

## 4. 结论

接受标准：主用例 decode 吞吐提升 ≥3%、任一用例回退不超 2%、显存不出现实质回退。被接受的优化以配置/提交形式沉淀，逐条实验的补丁、构建日志、基准 JSON 与规划记录都在本 run 目录下，可用 `agent/configs/*.json` 复现。