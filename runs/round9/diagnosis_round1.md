## 性能诊断

| 用例 | TTFT(ms) | TPOT(ms) | decode tok/s | 总吞吐 tok/s | GPU 利用率 | 显存(MB) |
| --- | --- | --- | --- | --- | --- | --- |
| bs1 | 3.5 | 2.1 | 478.4 | 469.1 | 45.0 | 3304 |
| bs8 | 9.5 | 2.7 | 3000.8 | 2847.7 | 28.8 | 3590 |
| prefill | 6.6 | 1.9 | 524.2 | 493.9 | 0.0 | 3368 |

### 瓶颈假设

- **low_gpu_util**（权重 0.20）：平均 GPU 利用率 24.6%，SM 存在空闲，属于 latency-bound
  - 候选方案: cuda_graph, batch_scheduling, attention_backend

模型权重 0.988 GB。