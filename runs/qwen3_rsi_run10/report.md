# InfiniLM 自主优化实验报告（qwen3_rsi_run10）

- 工作分支: `agent/auto`，最佳提交: `4c762dccbb3f8da097a838b32ad0480eab3c95c8`
- 已接受配置: `--enable-graph`
- 迭代轮数: 2

## 1. 基线性能（当前已接受配置）

基线命令参数: `--enable-graph`

| 用例 | TTFT(ms) | TPOT(ms) | decode tok/s | 总吞吐 tok/s | 显存(MB) |
| --- | --- | --- | --- | --- | --- |
| bs1 | 4.01 | 2.15 | 465.98 | 455.77 | 3304.00 |
| bs8 | 9.12 | 2.55 | 3133.09 | 2984.33 | 3590.00 |
| prefill | 7.40 | 2.13 | 469.35 | 438.97 | 3368.00 |

## 2. 最佳配置性能

| 用例 | decode tok/s | 相对基线 | 显存(MB) | 相对基线 |
| --- | --- | --- | --- | --- |
| bs1 | 466.0 | +0.00% | 3304 | +0.00% |
| bs8 | 3133.1 | +0.00% | 3590 | +0.00% |
| prefill | 469.3 | +0.00% | 3368 | +0.00% |

## 3. 迭代过程

### Round 1

| 实验 | 方案 | 类型 | 结论 | 主用例吞吐变化 | 说明 |
| --- | --- | --- | --- | --- | --- |
| L1_L1_kernel_fusion-008 | 通过 kernel_fusion 优化 kernel_hotspot 瓶颈 | config | reject | - | 禁止或不完整的 harness 参数: --enable-kernel-fusion |

### Round 2

| 实验 | 方案 | 类型 | 结论 | 主用例吞吐变化 | 说明 |
| --- | --- | --- | --- | --- | --- |
| L1_L1_L1_kernel_fusion-009 | 通过 kernel_fusion 优化 kernel_hotspot 瓶颈 | config | reject | - | 禁止或不完整的 harness 参数: --enable-kernel-fusion |

## 4. 结论

接受标准：主用例 decode 吞吐提升 ≥3%、任一用例回退不超 2%、显存不出现实质回退。被接受的优化以配置/提交形式沉淀，逐条实验的补丁、构建日志、基准 JSON 与规划记录都在本 run 目录下，可用 `agent/configs/*.json` 复现。