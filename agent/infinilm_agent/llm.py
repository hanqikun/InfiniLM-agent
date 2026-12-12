"""LLM 接入层：任意 OpenAI 兼容接口（DeepSeek / Qwen / vLLM / 官方评测网关）。

无外部依赖（urllib），失败自动重试，并把每次交互落盘以便复核 Agent 自主性。
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

from .config import LLMConfig


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, cfg: LLMConfig, trace_dir: str | None = None):
        self.cfg = cfg
        self.trace_dir = trace_dir
        self._n = 0

    @property
    def enabled(self) -> bool:
        return self.cfg.provider == "openai" and bool(self.cfg.base_url)

    def chat(self, system: str, user: str, temperature: float | None = None) -> str:
        if not self.enabled:
            raise LLMError("LLM 未启用（provider!=openai 或缺少 base_url）")
        payload = {
            "model": self.cfg.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "max_tokens": self.cfg.max_tokens,
        }
        if self.cfg.disable_thinking:
            # Qwen3 的结构化补丁生成走非思考模式，保留完整预算给 JSON/diff。
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        data = json.dumps(payload).encode()
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.cfg.api_key()}",
        }
        last_err = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, data=data, headers=headers)
                with urllib.request.urlopen(req, timeout=self.cfg.timeout_s) as resp:
                    body = json.loads(resp.read().decode())
                text = body["choices"][0]["message"]["content"]
                self._trace(payload, text)
                return text
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        self._trace(payload, "", error=str(last_err))
        raise LLMError(f"LLM 调用失败: {last_err}")

    def _trace(self, payload: dict, response: str, error: str | None = None) -> None:
        if not self.trace_dir:
            return
        self._n += 1
        os.makedirs(self.trace_dir, exist_ok=True)
        path = os.path.join(self.trace_dir, f"llm_{self._n:03d}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"request": payload, "response": response, "error": error,
                       "model": self.cfg.model,
                       "ts": time.strftime("%Y-%m-%d %H:%M:%S")},
                      f, ensure_ascii=False, indent=2)


def parse_json_block(text: str) -> dict:
    """从 LLM 输出中提取 JSON（兼容 ```json 代码块与前后解释文字）。"""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        text = text.rsplit("```", 1)[0]
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < 0:
        raise LLMError("LLM 输出中没有 JSON 对象")
    return json.loads(text[start:end + 1])
