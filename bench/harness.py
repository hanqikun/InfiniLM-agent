"""统一推理性能基准：TTFT / TPOT / 吞吐 / 显存峰值 / 正确性摘要。

用法:
    python bench/harness.py --model /data/models/TinyLlama-1.1B-Chat-v1.0 \
        --batch-size 8 --input-len 512 --output-len 128 --repeat 3 \
        --out runs/bench_baseline.json

设计原则:
  1. 只依赖 InfiniLM 公开的 LLM 接口，不侵入引擎内部；
  2. 指标口径固定，便于 baseline 与优化后 A/B 对比；
  3. 输出 JSON，供 agent 的 reward 函数和报告直接消费。
"""

import argparse
import json
import os
import statistics
import subprocess
import threading
import time

sys_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python")
import sys

sys.path.insert(0, sys_path)

from infinilm.llm.llm import LLM  # noqa: E402
from infinilm.llm.request import InferenceRequest  # noqa: E402
from infinilm.llm.sampling_params import SamplingParams  # noqa: E402
from infinilm.processors import AutoInfinilmProcessor  # noqa: E402


class GpuSampler(threading.Thread):
    """后台采样 nvidia-smi，得到显存峰值与 GPU 利用率均值。"""

    def __init__(self, interval=0.2):
        super().__init__(daemon=True)
        self.interval = interval
        self.peak_mb = 0
        self.util = []
        self._stop_evt = threading.Event()

    def run(self):
        while not self._stop_evt.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    timeout=5,
                ).decode()
                used, util = [int(x) for x in out.strip().split(",")]
                self.peak_mb = max(self.peak_mb, used)
                self.util.append(util)
            except Exception:
                pass
            self._stop_evt.wait(self.interval)

    def stop(self):
        self._stop_evt.set()
        self.join(timeout=3)


def build_prompt_ids(tokenizer, processor, input_len):
    """构造指定长度的提示词 token 序列（不依赖具体模型词表内容）。"""
    seed = (
        "You are a helpful assistant. Please explain the difference between "
        "latency and throughput in large language model inference, and give "
        "practical suggestions to improve both. "
    )
    ids = tokenizer.encode(seed, add_special_tokens=True)
    if not ids:
        raise RuntimeError("tokenizer returned empty ids")
    reps = (input_len + len(ids) - 1) // len(ids)
    return (ids * reps)[:input_len]


def run_once(llm, prompt_ids, batch_size, output_len, temperature, top_k, top_p):
    """提交 batch_size 个请求并驱动引擎，返回逐步耗时与输出 token。"""
    engine = llm.engine
    sampling = SamplingParams(
        max_tokens=output_len,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        ignore_eos=True,
    )
    requests = [
        InferenceRequest(
            request_id=f"bench-{int(time.time()*1000)}-{i}",
            prompt_token_ids=list(prompt_ids),
            sampling_params=sampling,
            eos_token_ids=engine.eos_token_ids,
        )
        for i in range(batch_size)
    ]

    t0 = time.perf_counter()
    for req in requests:
        engine.add_request(req)

    step_times = []
    first_token_time = None
    tokens_at_check = []

    while True:
        finished = sum(1 for r in requests if r.is_finished())
        if finished >= len(requests):
            break
        s = time.perf_counter()
        engine.step()
        step_times.append(time.perf_counter() - s)
        if first_token_time is None:
            n_out = sum(len(r.to_request_output().outputs[0].token_ids) for r in requests)
            if n_out > 0:
                first_token_time = time.perf_counter() - t0
        tokens_at_check.append(
            sum(len(r.to_request_output().outputs[0].token_ids) for r in requests)
        )

    total = time.perf_counter() - t0
    outputs = [r.to_request_output().outputs[0].token_ids for r in requests]
    n_tokens = sum(len(o) for o in outputs)
    # decode 阶段：去掉 prefill 那一步之后的步耗时
    decode_steps = step_times[1:] if len(step_times) > 1 else step_times
    return {
        "total_s": total,
        "ttft_ms": (first_token_time or total) * 1000,
        "step_ms": step_times,
        "decode_step_ms_mean": statistics.fmean(decode_steps) * 1000 if decode_steps else None,
        "decode_tokens": n_tokens - batch_size,
        "output_ids_head": outputs[0][:16],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--input-len", type=int, default=512)
    ap.add_argument("--output-len", type=int, default=128)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=1)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--num-blocks", type=int, default=512)
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--max-batch-size", type=int, default=0)
    ap.add_argument("--enable-graph", action="store_true")
    ap.add_argument("--attn", default="paged-attn")
    ap.add_argument("--pre-transpose", action="store_true",
                    help="packed GEMM 权重预转置")
    ap.add_argument("--disable-prefix-caching", action="store_true",
                    help="关闭 prefix caching（默认开启）")
    ap.add_argument("--chunked-prefill-size", type=int, default=0,
                    help=">0 时启用 chunked prefill，单块 token 数")
    ap.add_argument("--enable-mixed-batching", action="store_true",
                    help="prefill/decode 混合调度（需 paged）")
    ap.add_argument("--draft-model-path", default=None,
                    help="Eagle draft 模型路径，启用投机解码")
    ap.add_argument("--num-draft-tokens", type=int, default=4)
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--profile-range", action="store_true",
                    help="用 cudaProfilerApi 限定 nsys 只采集测量区间")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    processor = AutoInfinilmProcessor.from_pretrained(args.model)
    tokenizer = processor.get_tokenizer()
    prompt_ids = build_prompt_ids(tokenizer, processor, args.input_len)

    max_batch = args.max_batch_size or args.batch_size
    llm = LLM(
        model_path=args.model,
        device=args.device,
        dtype=args.dtype,
        tensor_parallel_size=1,
        cache_type="paged",
        max_batch_size=max_batch,
        max_tokens=max(args.output_len, 8),
        num_blocks=args.num_blocks,
        block_size=args.block_size,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        enable_graph=args.enable_graph,
        attn_backend=args.attn,
        pre_transpose=args.pre_transpose,
        enable_prefix_caching=not args.disable_prefix_caching,
        chunked_prefill_size=args.chunked_prefill_size,
        enable_mixed_batching=args.enable_mixed_batching,
        draft_model_path=args.draft_model_path,
        num_draft_tokens=args.num_draft_tokens,
    )

    for _ in range(args.warmup):
        run_once(llm, prompt_ids, args.batch_size, min(args.output_len, 16),
                 args.temperature, args.top_k, args.top_p)

    if args.profile_range:
        import torch
        torch.cuda.profiler.start()
    sampler = GpuSampler()
    sampler.start()
    try:
        runs = [
            run_once(llm, prompt_ids, args.batch_size, args.output_len,
                     args.temperature, args.top_k, args.top_p)
            for _ in range(args.repeat)
        ]
    finally:
        sampler.stop()
        if args.profile_range:
            torch.cuda.profiler.stop()
    llm.close()

    ttfts = [r["ttft_ms"] for r in runs]
    totals = [r["total_s"] for r in runs]
    dec = [r["decode_step_ms_mean"] for r in runs if r["decode_step_ms_mean"]]
    tokens = [r["decode_tokens"] for r in runs]
    total_tokens = sum(tokens)
    total_time = sum(totals)

    run_samples = []
    for i, r in enumerate(runs):
        tpot = r["decode_step_ms_mean"]
        run_samples.append({
            "index": i,
            "ttft_ms": r["ttft_ms"],
            "tpot_ms": tpot,
            "decode_tok_s": (1000.0 / tpot * args.batch_size) if tpot else None,
            "total_tok_s": r["decode_tokens"] / r["total_s"],
            "wall_s": r["total_s"],
        })
    decode_samples = [r["decode_tok_s"] for r in run_samples if r["decode_tok_s"]]
    tpot_samples = [r["tpot_ms"] for r in run_samples if r["tpot_ms"]]
    dec_median = statistics.median(dec) if dec else None
    dec_mad = (statistics.median([abs(x - dec_median) for x in dec])
               if dec else None)

    result = {
        "tag": args.tag,
        "model": os.path.basename(args.model.rstrip("/")),
        "batch_size": args.batch_size,
        "input_len": args.input_len,
        "output_len": args.output_len,
        "repeat": args.repeat,
        "config": {
            "enable_graph": args.enable_graph,
            "attn": args.attn,
            "num_blocks": args.num_blocks,
            "block_size": args.block_size,
            "dtype": args.dtype,
            "pre_transpose": args.pre_transpose,
            "prefix_caching": not args.disable_prefix_caching,
            "chunked_prefill_size": args.chunked_prefill_size,
            "mixed_batching": args.enable_mixed_batching,
            "draft_model": bool(args.draft_model_path),
            "num_draft_tokens": args.num_draft_tokens,
        },
        "ttft_ms_mean": statistics.fmean(ttfts),
        "tpot_ms_mean": statistics.fmean(dec) if dec else None,
        "decode_tok_s": 1000.0 / statistics.fmean(dec) * args.batch_size if dec else None,
        "decode_tok_s_median": statistics.median(decode_samples) if decode_samples else None,
        "decode_tok_s_samples": decode_samples,
        "decode_tok_s_mad": (statistics.median(
            [abs(x - statistics.median(decode_samples)) for x in decode_samples])
            if decode_samples else None),
        "ttft_ms_median": statistics.median(ttfts),
        "tpot_ms_median": statistics.median(tpot_samples) if tpot_samples else None,
        "tpot_ms_mad": dec_mad,
        "run_samples": run_samples,
        "total_tok_s": total_tokens / total_time,
        "wall_s_mean": statistics.fmean(totals),
        "gpu_peak_mb": sampler.peak_mb,
        "gpu_util_mean": statistics.fmean(sampler.util) if sampler.util else None,
        "correctness_probe": runs[0]["output_ids_head"],
        "step_ms_all": [r["step_ms"] for r in runs],
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    print(json.dumps({k: v for k, v in result.items() if k != "step_ms_all"},
                     ensure_ascii=False, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"[harness] saved -> {args.out}")


if __name__ == "__main__":
    main()
