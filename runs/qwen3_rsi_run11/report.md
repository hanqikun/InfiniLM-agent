# InfiniLM 自主优化实验报告（qwen3_rsi_run11）

- 工作分支: `agent/auto`，最佳提交: `4c762dccbb3f8da097a838b32ad0480eab3c95c8`
- 已接受配置: `--enable-graph`
- 迭代轮数: 3

## 1. 基线性能（当前已接受配置）

基线命令参数: `--enable-graph`

| 用例 | TTFT(ms) | TPOT(ms) | decode tok/s | 总吞吐 tok/s | 显存(MB) |
| --- | --- | --- | --- | --- | --- |
| bs1 | 3.10 | 1.95 | 512.09 | 503.67 | 3304.00 |
| bs8 | 9.59 | 2.66 | 3008.13 | 2844.76 | 3590.00 |
| prefill | 7.26 | 2.14 | 467.81 | 438.21 | 3368.00 |

## 2. 最佳配置性能

| 用例 | decode tok/s | 相对基线 | 显存(MB) | 相对基线 |
| --- | --- | --- | --- | --- |
| bs1 | 512.1 | +0.00% | 3304 | +0.00% |
| bs8 | 3008.1 | +0.00% | 3590 | +0.00% |
| prefill | 467.8 | +0.00% | 3368 | +0.00% |

## 3. 迭代过程

### Round 1

| 实验 | 方案 | 类型 | 结论 | 主用例吞吐变化 | 说明 |
| --- | --- | --- | --- | --- | --- |
| L1_L1_kernel_fusion-010 | 通过 kernel_fusion 优化 kernel_hotspot 瓶颈 | config | reject | - | 禁止或不完整的 harness 参数: --enable-kernel-fusion |

### Round 2

| 实验 | 方案 | 类型 | 结论 | 主用例吞吐变化 | 说明 |
| --- | --- | --- | --- | --- | --- |
| L1_L1_L1_L1_kernel_fusion-011 | 通过 kernel_fusion 优化 kernel_hotspot 瓶颈 | config | reject | - | 禁止或不完整的 harness 参数: --enable-kernel-fusion |

### Round 3

| 实验 | 方案 | 类型 | 结论 | 主用例吞吐变化 | 说明 |
| --- | --- | --- | --- | --- | --- |
| L1_low_gpu_util-004 | 启用混合批处理以提升 GPU 利用率 | config | reject | +1.02% | 主用例 median 吞吐 +1.02%，成对 p25 -0.69%，最差用例 -1.32%，显存回退 +0.00%（+0MB） |

## 4. 结论

接受标准：主用例 decode 吞吐提升 ≥3%、任一用例回退不超 2%、显存不出现实质回退。被接受的优化以配置/提交形式沉淀，逐条实验的补丁、构建日志、基准 JSON 与规划记录都在本 run 目录下，可用 `agent/configs/*.json` 复现。