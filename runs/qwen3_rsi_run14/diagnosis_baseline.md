## 性能诊断

| 用例 | TTFT(ms) | TPOT(ms) | decode tok/s | 总吞吐 tok/s | GPU 利用率 | 显存(MB) |
| --- | --- | --- | --- | --- | --- | --- |
| long_decode_4k | 9.0 | 2.8 | 360.2 | 344.0 | 16.4 | 3528 |
| long_prefill_8k | 10.9 | 2.8 | 352.2 | 302.6 | 33.5 | 3784 |
| long_bs4_2k | 11.8 | 3.3 | 1229.9 | 1120.9 | 0.0 | 3892 |

### 瓶颈假设

- **decode_overhead**（权重 0.65）：long_decode_4k: TPOT=2.78ms vs 权重带宽下限≈0.98ms (2.8x)，说明每 step 固定开销（kernel launch / Python 调度 / 小 kernel 低效）占主导
  - 候选方案: cuda_graph, kernel_fusion, launch_amp
- **low_gpu_util**（权重 0.20）：平均 GPU 利用率 16.6%，SM 存在空闲，属于 latency-bound
  - 候选方案: cuda_graph, batch_scheduling, attention_backend
- **quant_opportunity**（权重 0.15）：decode 仍受权重读取影响（long_decode_4k: TPOT=2.78ms / 权重带宽下限≈0.98ms (2.8x); long_prefill_8k: TPOT=2.84ms / 权重带宽下限≈0.98ms (2.9x); long_bs4_2k: TPOT=3.25ms / 权重带宽下限≈0.98ms (3.3x)）；W4 权重量化（Marlin kernel）把权重读取量降至约 1/4，对长上下文/带宽受限场景收益明显，小 batch 小模型需实测验证
  - 候选方案: w4_gptq, kv_cache_int8

模型权重 0.988 GB。