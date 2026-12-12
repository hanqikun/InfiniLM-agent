"""推理正确性探针：固定提示词 + 贪心解码，输出逐 token 结果。

用途：
  1. 优化前后对比：贪心解码应当逐 token 一致（数值误差不应改变 argmax）；
  2. 记录到实验档案，作为「正确性验证」证据。

用法:
    python bench/correctness.py --model /data/models/Qwen2.5-0.5B-Instruct \
        --out runs/correct/baseline.json
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

from infinilm.llm.llm import LLM  # noqa: E402
from infinilm.llm.request import InferenceRequest  # noqa: E402
from infinilm.llm.sampling_params import SamplingParams  # noqa: E402
from infinilm.processors import AutoInfinilmProcessor  # noqa: E402


PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Q: What is 17 * 23?\nA:",
    "请用一句话解释什么是混合专家模型（MoE）。",
]


def greedy(llm, tokenizer, prompt, max_tokens=32):
    ids = tokenizer.encode(prompt, add_special_tokens=True)
    sp = SamplingParams(max_tokens=max_tokens, temperature=0.0, top_k=1,
                        top_p=1.0, ignore_eos=True)
    req = InferenceRequest(
        request_id=f"correct-{int(time.time()*1000)}",
        prompt_token_ids=ids,
        sampling_params=sp,
        eos_token_ids=llm.engine.eos_token_ids,
    )
    llm.engine.add_request(req)
    while not req.is_finished():
        llm.engine.step()
    toks = req.to_request_output().outputs[0].token_ids
    return toks, tokenizer.decode(toks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--num-blocks", type=int, default=512)
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--max-batch-size", type=int, default=4)
    ap.add_argument("--enable-graph", action="store_true")
    ap.add_argument("--attn", default="paged-attn")
    ap.add_argument("--pre-transpose", action="store_true")
    ap.add_argument("--disable-prefix-caching", action="store_true")
    ap.add_argument("--chunked-prefill-size", type=int, default=0)
    ap.add_argument("--enable-mixed-batching", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    processor = AutoInfinilmProcessor.from_pretrained(args.model)
    tokenizer = processor.get_tokenizer()
    llm = LLM(
        model_path=args.model, device=args.device, dtype=args.dtype,
        tensor_parallel_size=1, cache_type="paged", max_batch_size=args.max_batch_size,
        max_tokens=args.max_tokens, num_blocks=args.num_blocks, block_size=args.block_size,
        temperature=0.0, top_p=1.0, top_k=1, attn_backend=args.attn,
        enable_graph=args.enable_graph, pre_transpose=args.pre_transpose,
        enable_prefix_caching=not args.disable_prefix_caching,
        chunked_prefill_size=args.chunked_prefill_size,
        enable_mixed_batching=args.enable_mixed_batching,
    )
    cases = []
    for p in PROMPTS:
        toks, text = greedy(llm, tokenizer, p, args.max_tokens)
        cases.append({"prompt": p, "token_ids": toks, "text": text})
    llm.close()

    result = {"model": os.path.basename(args.model.rstrip("/")),
              "max_tokens": args.max_tokens, "cases": cases,
              "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"[correctness] saved -> {args.out}")


if __name__ == "__main__":
    main()
