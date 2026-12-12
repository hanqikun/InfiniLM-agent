"""由原始 InfiniLM 托管的本地 Qwen OpenAI 服务生命周期。

单 GPU 上 Planner 与目标引擎不能同时驻留：本类只在规划/修复期间启动服务，
退出上下文时终止整个进程组并等待退出，然后才允许构建和基准测试。
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from .config import AgentConfig


class ManagedLLMServer:
    def __init__(self, cfg: AgentConfig, run_dir: str):
        self.cfg = cfg
        self.run_dir = run_dir
        self.proc: subprocess.Popen | None = None
        self.log_path = os.path.join(run_dir, "logs", "qwen_server.log")
        self.events_path = os.path.join(run_dir, "server_events.jsonl")
        self.model_info: dict = {}

    @property
    def managed(self) -> bool:
        return self.cfg.llm.managed_server

    def __enter__(self) -> "ManagedLLMServer":
        if self.managed:
            self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def start(self) -> None:
        if not self.managed or (self.proc and self.proc.poll() is None):
            return
        llm = self.cfg.llm
        model = llm.server_model or llm.model
        if not model:
            raise RuntimeError("managed_server=true 时必须配置 llm.server_model")
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        env = dict(os.environ)
        env.update({
            "INFINI_ROOT": self.cfg.infini_root,
            "PATH": f"{self.cfg.cuda_path}:{env.get('PATH', '')}",
            "LD_LIBRARY_PATH": f"{self.cfg.infini_root}/lib:{env.get('LD_LIBRARY_PATH', '')}",
            "PYTHONPATH": f"{self.cfg.workdir}/python:{env.get('PYTHONPATH', '')}",
            "PYTHONUNBUFFERED": "1",
        })
        cmd = [
            self.cfg.python, "-m", "infinilm.server.inference_server",
            "--model", model, "--device", self.cfg.bench.device,
            "--dtype", self.cfg.bench.dtype,
            "--host", llm.server_host, "--port", str(llm.server_port),
            "--enable-paged-attn", "--attn", "paged-attn", "--max-batch-size", "1",
            "--num-blocks", str(llm.server_num_blocks),
            "--max-cache-len", str(llm.server_max_cache_len),
            "--max-new-tokens", str(llm.max_tokens),
            "--log-level", "INFO", *llm.server_extra_args,
        ]
        self._event("starting", command=cmd, model=model)
        log = open(self.log_path, "a", encoding="utf-8")
        try:
            self.proc = subprocess.Popen(
                cmd, cwd=self.cfg.workdir, env=env, stdout=log,
                stderr=subprocess.STDOUT, text=True,
                start_new_session=(os.name == "posix"),
            )
        finally:
            log.close()
        self._wait_ready()

    def _wait_ready(self) -> None:
        deadline = time.time() + self.cfg.llm.server_startup_timeout_s
        health = self._root_url() + "/health"
        last_error = ""
        while time.time() < deadline:
            if self.proc and self.proc.poll() is not None:
                tail = self._log_tail()
                self._event("start_failed", returncode=self.proc.returncode, log_tail=tail)
                raise RuntimeError(f"Qwen 服务退出 rc={self.proc.returncode}: {tail}")
            try:
                with urllib.request.urlopen(health, timeout=5) as resp:
                    healthy = resp.status == 200
                if healthy:
                    with urllib.request.urlopen(self._root_url() + "/v1/models", timeout=10) as resp:
                        self.model_info = json.loads(resp.read().decode())
                    self._event("ready", pid=self.proc.pid if self.proc else None,
                                model_info=self.model_info)
                    return
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_error = str(exc)
            time.sleep(2)
        self.stop()
        raise RuntimeError(f"Qwen 服务启动超时: {last_error}; {self._log_tail()}")

    def stop(self) -> None:
        proc, self.proc = self.proc, None
        if not proc or proc.poll() is not None:
            return
        self._event("stopping", pid=proc.pid)
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGTERM)
            else:
                proc.terminate()
            proc.wait(timeout=45)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
            proc.wait(timeout=15)
        self._event("stopped", pid=proc.pid, returncode=proc.returncode)

    def _root_url(self) -> str:
        parts = urlsplit(self.cfg.llm.base_url)
        if not parts.scheme or not parts.netloc:
            raise RuntimeError("managed_server 需要完整的 llm.base_url，例如 http://127.0.0.1:8000/v1")
        return f"{parts.scheme}://{parts.netloc}"

    def _event(self, event: str, **data) -> None:
        os.makedirs(self.run_dir, exist_ok=True)
        with open(self.events_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"event": event, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                                **data}, ensure_ascii=False) + "\n")

    def _log_tail(self, lines: int = 30) -> str:
        if not os.path.isfile(self.log_path):
            return ""
        with open(self.log_path, "r", encoding="utf-8", errors="replace") as f:
            return "\n".join(f.readlines()[-lines:])
