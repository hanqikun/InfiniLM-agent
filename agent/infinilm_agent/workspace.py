"""仓库工作区：git 快照、补丁应用/回滚、变更追踪。

Agent 的所有代码修改都通过这里落地，保证：
  1. 每轮实验都有独立分支/提交，可复现；
  2. 失败实验可精确回滚；
  3. 最终产物（diff）可直接提交到仓库。
"""

from __future__ import annotations

import os
import re

from .env import LocalRunner


class Workspace:
    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        self.sh = LocalRunner(self.root)

    # ---------- 基础 ----------
    def git(self, *args: str, timeout: int = 120):
        r = self.sh.run(["git", *args], timeout=timeout)
        if not r.ok:
            raise RuntimeError(f"git {' '.join(args)} failed: {r.tail()}")
        return r.out.strip()

    def is_clean(self) -> bool:
        return self.git("status", "--porcelain") == ""

    def current_branch(self) -> str:
        return self.git("rev-parse", "--abbrev-ref", "HEAD")

    def head(self) -> str:
        return self.git("rev-parse", "HEAD")

    def status(self) -> str:
        return self.git("status", "--porcelain")

    # ---------- 文件 ----------
    def read(self, rel: str, max_bytes: int = 200_000) -> str:
        with open(os.path.join(self.root, rel), "r", encoding="utf-8",
                  errors="replace") as f:
            return f.read(max_bytes)

    def write(self, rel: str, content: str) -> None:
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)

    def exists(self, rel: str) -> bool:
        return os.path.exists(os.path.join(self.root, rel))

    # ---------- 补丁 ----------
    def validate_patch(self, diff: str, expected_files: list[str] | None = None,
                       allowed_roots: list[str] | None = None,
                       max_files: int = 1) -> list[str]:
        """在写工作区前校验 LLM diff 的路径、文件类型和声明范围。"""
        files = patch_files(diff)
        if not files:
            raise ValueError("补丁为空或不是标准 diff --git unified diff")
        if len(files) > max_files:
            raise ValueError(f"补丁改动 {len(files)} 个文件，超过上限 {max_files}")
        roots = tuple(allowed_roots or ["csrc/", "python/infinilm/"])
        for rel in files:
            if (rel.startswith(("/", "../")) or "/../" in rel
                    or not rel.startswith(roots)):
                raise ValueError(f"补丁路径越权: {rel}")
            if not rel.endswith((".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".py")):
                raise ValueError(f"不允许修改的文件类型: {rel}")
            if not os.path.isfile(os.path.join(self.root, rel)):
                raise ValueError(f"只允许修改现有文件: {rel}")
        if expected_files is not None and set(files) != set(expected_files):
            raise ValueError(f"补丁文件 {files} 与计划声明 {expected_files} 不一致")
        for forbidden in ("GIT binary patch", "Binary files ", "new file mode",
                          "deleted file mode", "old mode", "new mode",
                          "Submodule ", "rename from ", "rename to "):
            if forbidden in diff:
                raise ValueError(f"补丁含禁止操作: {forbidden.strip()}")
        return files

    def apply_patch(self, diff: str, check_only: bool = False,
                    reverse: bool = False) -> tuple[bool, str]:
        """应用 unified diff；不做 3-way 猜测，失败信息交给 Coder 修复。"""
        if not diff.strip():
            return False, "empty patch"
        tmp = os.path.join(self.root, ".agent_patch.diff")
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(diff if diff.endswith("\n") else diff + "\n")
        try:
            args = ["git", "apply", "--whitespace=nowarn"]
            if check_only:
                args.append("--check")
            if reverse:
                args.append("--reverse")
            r = self.sh.run([*args, tmp])
            return (True, "checked" if check_only else "applied") if r.ok else (False, r.tail(40))
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    def diff(self) -> str:
        return self.git("diff", "--", ".")

    def changed_files(self) -> list[str]:
        out = self.git("status", "--porcelain")
        files = []
        for line in out.splitlines():
            path = line[3:].strip()
            if " -> " in path:
                path = path.split(" -> ")[-1]
            files.append(path)
        return files

    # ---------- 实验分支 ----------
    def start_experiment(self, exp_id: str, base: str | None = None) -> str:
        """从当前 HEAD（或指定 base）拉出实验分支并切换。"""
        if not self.is_clean():
            raise RuntimeError("工作区不干净，拒绝新建实验分支")
        branch = f"exp/{exp_id}"
        base = base or self.current_branch()
        self.git("checkout", "-B", branch, base)
        return branch

    def commit_experiment(self, exp_id: str, message: str,
                          allow_empty: bool = False) -> str:
        self.git("add", "-A")
        args = ["-c", "user.name=InfiniLM-Agent",
                "-c", "user.email=agent@local",
                "commit", "-m", f"[{exp_id}] {message}", "--no-verify"]
        if allow_empty:
            args.insert(-2, "--allow-empty")
        self.git(*args)
        return self.head()

    def abort_experiment(self, base_branch: str) -> None:
        """丢弃当前实验分支的全部改动，回到基线分支。"""
        self.git("reset", "--hard", "HEAD")
        self.git("clean", "-fdx", "--", "agent", "bench")
        self.git("checkout", base_branch)

    def revert_files(self, files: list[str]) -> None:
        if files:
            self.git("checkout", "--", *files)

    # ---------- 检索 ----------
    def grep(self, pattern: str, glob: str | None = None, limit: int = 60) -> str:
        args = ["grep", "-n", "-I", "-m", "3", "--", pattern]
        if glob:
            args = ["grep", "-n", "-I", "-m", "3", "--glob", glob, "--", pattern]
        r = self.sh.run(["rg" if self._has_rg() else "grep", *args[1:]], timeout=60)
        lines = r.out.splitlines()[:limit]
        return "\n".join(lines)

    def _has_rg(self) -> bool:
        if not hasattr(self, "_rg"):
            self._rg = self.sh.run(["which", "rg"], timeout=10).ok
        return self._rg

    def file_outline(self, rel: str) -> str:
        """抽取 C++/Python 文件的结构轮廓（类/函数签名），用于给 LLM 精简上下文。"""
        try:
            text = self.read(rel)
        except OSError:
            return ""
        if rel.endswith((".cc", ".cpp", ".h", ".hpp", ".cu")):
            pat = re.compile(r"^(?:[A-Za-z_][\w:<>,*&\s]*\s+)?[A-Za-z_]\w*\([^;]*\)\s*(?:const)?\s*\{?\s*$")
        else:
            pat = re.compile(r"^\s*(?:class|def)\s+\w+|^\s{0,4}def\s+\w+")
        out = [f"{i+1}: {ln.rstrip()}" for i, ln in enumerate(text.splitlines())
               if pat.match(ln)]
        return "\n".join(out[:120])


def patch_files(diff: str) -> list[str]:
    """提取标准 git diff 的修改路径；拒绝引用、重命名和特殊路径。"""
    files: list[str] = []
    for line in diff.splitlines():
        if not line.startswith("diff --git "):
            continue
        m = re.fullmatch(r"diff --git a/(\S+) b/(\S+)", line.strip())
        if not m or m.group(1) != m.group(2):
            raise ValueError(f"无法安全解析 diff 行: {line[:160]}")
        rel = m.group(1)
        if rel == "/dev/null" or "\\" in rel or "\x00" in rel:
            raise ValueError(f"非法补丁路径: {rel}")
        files.append(rel)
    return list(dict.fromkeys(files))
