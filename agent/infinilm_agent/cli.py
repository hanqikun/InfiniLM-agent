"""命令行入口：

    python -m infinilm_agent.cli run      --config agent/configs/default.json
    python -m infinilm_agent.cli baseline --config ...
    python -m infinilm_agent.cli diagnose --config ...
    python -m infinilm_agent.cli report   --run runs/<id>
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from .analyze import diagnose, dump as dump_diag, to_markdown
from .config import AgentConfig
from .loop import EvolutionLoop
from .llm import LLMClient
from .report import render
from .server import ManagedLLMServer
from .tools import ToolBox


def _load(args) -> AgentConfig:
    return AgentConfig.load(args.config)


def cmd_run(args) -> int:
    cfg = _load(args)
    if args.rounds:
        cfg.max_rounds = args.rounds
    loop = EvolutionLoop(cfg, tag=args.tag)
    loop.run()
    render(os.path.join(loop.run_dir, "summary.json"),
           os.path.join(loop.run_dir, "report.md"))
    print(f"\n[done] 产物目录: {loop.run_dir}")
    return 0


def cmd_baseline(args) -> int:
    cfg = _load(args)
    run_dir = os.path.join(cfg.workdir, cfg.runs_dir, args.tag or "baseline")
    tools = ToolBox(cfg, run_dir)
    results = tools.bench_all(args.tag or "baseline")
    path = os.path.join(run_dir, "bench_baseline.json")
    os.makedirs(run_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    for r in results:
        if r.get("ok"):
            print(f"{r['tag']}: TPOT={r.get('tpot_ms_mean'):.2f}ms "
                  f"decode={r.get('decode_tok_s'):.1f} tok/s")
        else:
            print(f"{r['tag']}: FAILED {r.get('error')}")
    print(f"[baseline] saved -> {path}")
    return 0 if all(r.get("ok") for r in results) else 1


def cmd_diagnose(args) -> int:
    cfg = _load(args)
    run_dir = os.path.join(cfg.workdir, cfg.runs_dir, args.tag or "baseline")
    tools = ToolBox(cfg, run_dir)
    results = tools.bench_all("diagnose")
    prof = None if args.no_profile else tools.profile(cfg.bench.cases[0])
    diag = diagnose(results, prof, model_dir=cfg.bench.model)
    dump_diag(diag, os.path.join(run_dir, "diagnosis.json"))
    md = to_markdown(diag)
    with open(os.path.join(run_dir, "diagnosis.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    return 0


def cmd_smoke(args) -> int:
    """启动原始 InfiniLM + Qwen，验证真实 OpenAI 推理并保存 trace。"""
    cfg = _load(args)
    run_dir = os.path.join(cfg.workdir, cfg.runs_dir, args.tag or "qwen_smoke")
    os.makedirs(run_dir, exist_ok=True)
    server = ManagedLLMServer(cfg, run_dir)
    llm = LLMClient(cfg.llm, trace_dir=os.path.join(run_dir, "llm"))
    with server:
        text = llm.chat(
            "你是部署检查探针，只输出合法 JSON。",
            '输出 {"ok": true, "engine": "InfiniLM", "task": "qwen-smoke"}，不要添加其他文字。')
        model_info = server.model_info
    result = {"ok": True, "response": text, "model_info": model_info,
              "planner_model": cfg.llm.model, "managed_server": cfg.llm.managed_server}
    with open(os.path.join(run_dir, "smoke.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def cmd_report(args) -> int:
    summary = os.path.join(args.run, "summary.json")
    if not os.path.isfile(summary):
        print(f"summary.json 不存在: {summary}", file=sys.stderr)
        return 1
    text = render(summary, os.path.join(args.run, "report.md"))
    print(text)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("infinilm_agent")
    ap.add_argument("--config", default="agent/configs/default.json")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="执行自主优化闭环")
    p.add_argument("--rounds", type=int, default=0)
    p.add_argument("--tag", default=None)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("baseline", help="只测基线")
    p.add_argument("--tag", default=None)
    p.set_defaults(func=cmd_baseline)

    p = sub.add_parser("diagnose", help="测基线并输出诊断")
    p.add_argument("--tag", default=None)
    p.add_argument("--no-profile", action="store_true")
    p.set_defaults(func=cmd_diagnose)

    p = sub.add_parser("smoke", help="真实启动 Qwen + InfiniLM 并验证 OpenAI 推理")
    p.add_argument("--tag", default=None)
    p.set_defaults(func=cmd_smoke)

    p = sub.add_parser("report", help="由 summary.json 生成报告")
    p.add_argument("--run", required=True)
    p.set_defaults(func=cmd_report)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
