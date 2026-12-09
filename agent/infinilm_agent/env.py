"""命令执行层：统一封装构建、基准、profiling 等外部进程调用。

设计：Agent 在目标机器（GPU 服务器）上本地运行，因此默认 LocalRunner；
如需从开发机远程驱动，替换为 SSHRunner 即可，接口一致。
"""

from __future__ import annotations

import os
import shlex
import subprocess
import time
from dataclasses import dataclass


@dataclass
class Result:
    cmd: str
    rc: int
    out: str
    err: str
    duration_s: float

    @property
    def ok(self) -> bool:
        return self.rc == 0

    def tail(self, n: int = 25) -> str:
        lines = (self.out + "\n" + self.err).strip().splitlines()
        return "\n".join(lines[-n:])


class LocalRunner:
    def __init__(self, cwd: str, env: dict[str, str] | None = None):
        self.cwd = cwd
        self.env = dict(os.environ)
        if env:
            self.env.update(env)

    def run(self, cmd: str | list[str], timeout: int = 600,
            log_path: str | None = None, cwd: str | None = None) -> Result:
        shell = isinstance(cmd, str)
        display = cmd if shell else " ".join(shlex.quote(c) for c in cmd)
        t0 = time.time()
        try:
            proc = subprocess.run(
                cmd, shell=shell, cwd=cwd or self.cwd, env=self.env,
                capture_output=True, text=True, timeout=timeout,
            )
            rc, out, err = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as e:
            rc = 124
            out = (e.stdout or "") if isinstance(e.stdout, str) else ""
            err = f"timeout after {timeout}s"
        dt = time.time() - t0
        if log_path:
            os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
            with open(log_path, "w", encoding="utf-8") as f:
                f.write(f"$ {display}\n# cwd={cwd or self.cwd} rc={rc} {dt:.1f}s\n")
                f.write(out)
                if err:
                    f.write("\n--- stderr ---\n" + err)
        return Result(display, rc, out, err, dt)
