## 性能诊断

| 用例 | TTFT(ms) | TPOT(ms) | decode tok/s | 总吞吐 tok/s | GPU 利用率 | 显存(MB) |
| --- | --- | --- | --- | --- | --- | --- |
| bs1 | 3.6 | 2.9 | 343.9 | 338.9 | 23.2 | 3268 |
| bs8 | 9.7 | 3.7 | 2153.4 | 2070.0 | 23.1 | 3332 |
| prefill | 7.0 | 3.0 | 331.9 | 317.0 | 29.0 | 3332 |

### 瓶颈假设

- **low_gpu_util**（权重 0.20）：平均 GPU 利用率 25.1%，SM 存在空闲，属于 latency-bound
  - 候选方案: cuda_graph, batch_scheduling, attention_backend

模型权重 0.988 GB。