## 性能诊断

| 用例 | TTFT(ms) | TPOT(ms) | decode tok/s | 总吞吐 tok/s | GPU 利用率 | 显存(MB) |
| --- | --- | --- | --- | --- | --- | --- |
| bs1 | 3.0 | 2.5 | 395.8 | 391.0 | 58.4 | 3268 |
| bs8 | 11.1 | 3.8 | 2131.7 | 2043.6 | 43.7 | 3332 |
| prefill | 7.0 | 3.0 | 330.9 | 315.8 | 23.7 | 3332 |

### 瓶颈假设

- **kernel_hotspot**（权重 0.77）：kernel 时间占比: other=77.3%, gemm=9.5%, norm=6.0%, elementwise=2.7%, attention=2.1%, rope=2.1%
  - 候选方案: kernel_fusion
- **decode_overhead**（权重 0.61）：bs1: TPOT=2.53ms vs 权重带宽下限≈0.98ms (2.6x)，说明每 step 固定开销（kernel launch / Python 调度 / 小 kernel 低效）占主导
  - 候选方案: cuda_graph, kernel_fusion, launch_amp
- **low_gpu_util**（权重 0.20）：平均 GPU 利用率 41.9%，SM 存在空闲，属于 latency-bound
  - 候选方案: cuda_graph, batch_scheduling, attention_backend
- **quant_opportunity**（权重 0.15）：decode 仍受权重读取影响（bs1: TPOT=2.53ms / 权重带宽下限≈0.98ms (2.6x); bs8: TPOT=3.75ms / 权重带宽下限≈0.98ms (3.8x); prefill: TPOT=3.02ms / 权重带宽下限≈0.98ms (3.1x)）；W4 权重量化（Marlin kernel）把权重读取量降至约 1/4，对长上下文/带宽受限场景收益明显，小 batch 小模型需实测验证
  - 候选方案: w4_gptq, kv_cache_int8

模型权重 0.988 GB。