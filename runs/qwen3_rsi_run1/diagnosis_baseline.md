## 性能诊断

| 用例 | TTFT(ms) | TPOT(ms) | decode tok/s | 总吞吐 tok/s | GPU 利用率 | 显存(MB) |
| --- | --- | --- | --- | --- | --- | --- |
| bs1 | 3.7 | 2.9 | 339.0 | 333.7 | 31.0 | 3268 |
| bs8 | 9.7 | 3.9 | 2037.5 | 1961.7 | 46.3 | 3332 |
| prefill | 7.0 | 2.6 | 386.4 | 368.6 | 0.0 | 3332 |

### 瓶颈假设

- **kernel_hotspot**（权重 0.77）：kernel 时间占比: other=77.4%, gemm=9.4%, norm=5.9%, elementwise=2.7%, attention=2.1%, rope=2.0%
  - 候选方案: kernel_fusion
- **decode_overhead**（权重 0.67）：bs1: TPOT=2.95ms vs 权重带宽下限≈0.98ms (3.0x)，说明每 step 固定开销（kernel launch / Python 调度 / 小 kernel 低效）占主导
  - 候选方案: cuda_graph, kernel_fusion, launch_amp
- **low_gpu_util**（权重 0.20）：平均 GPU 利用率 25.8%，SM 存在空闲，属于 latency-bound
  - 候选方案: cuda_graph, batch_scheduling, attention_backend
- **quant_opportunity**（权重 0.15）：decode 仍受权重读取影响（bs1: TPOT=2.95ms / 权重带宽下限≈0.98ms (3.0x); bs8: TPOT=3.93ms / 权重带宽下限≈0.98ms (4.0x); prefill: TPOT=2.59ms / 权重带宽下限≈0.98ms (2.6x)）；W4 权重量化（Marlin kernel）把权重读取量降至约 1/4，对长上下文/带宽受限场景收益明显，小 batch 小模型需实测验证
  - 候选方案: w4_gptq, kv_cache_int8

模型权重 0.988 GB。