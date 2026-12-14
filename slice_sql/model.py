"""Client for Ollama and OpenAI-compatible servers (including llama.cpp/vLLM)."""

import re
import time
from dataclasses import dataclass, field
from statistics import mean

import httpx


@dataclass(frozen=True)
class Reply:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    logprob: float | None = None
    seconds: float = 0


def extract_sql(text: str) -> str:
    block = re.search(r"```(?:sqlite|sql)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    return (block.group(1) if block else text).strip()


@dataclass
class Model:
    http: httpx.Client
    backend: str
    endpoint: str
    name: str
    key: str = field(default="", repr=False)
    logprobs: bool = False

    def ask(self, prompt: str, temperature: float = 0, seed: int = 0) -> Reply:
        start = time.perf_counter()
        options = {"temperature": temperature, "top_p": 0.95 if temperature else 1, "seed": seed}
        payload = {
            "model": self.name,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }
        if self.backend == "ollama":
            url = self.endpoint.rstrip("/") + "/api/chat"
            payload["options"] = dict(**options, num_predict=512)
        elif self.backend == "openai":
            base = self.endpoint.rstrip("/")
            url = base + ("/chat/completions" if base.endswith("/v1") else "/v1/chat/completions")
            payload.update(options, max_tokens=512)
            if self.logprobs:
                payload["logprobs"] = True
        else:
            raise ValueError("Unknown model backend")
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        for attempt in range(3):
            try:
                response = self.http.post(url, json=payload, headers=headers)
                response.raise_for_status()
                break
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                if attempt == 2 or (
                    isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code not in {408, 429, 500, 502, 503, 504}
                ):
                    raise
                time.sleep(0.25 * (2**attempt))
        data = response.json()
        seconds = time.perf_counter() - start
        if self.backend == "ollama":
            return Reply(
                data["message"]["content"],
                data.get("prompt_eval_count"),
                data.get("eval_count"),
                seconds=seconds,
            )
        choice = data["choices"][0]
        usage = data.get("usage") or {}
        values = [
            token["logprob"] for token in ((choice.get("logprobs") or {}).get("content") or [])
        ]
        return Reply(
            choice["message"]["content"],
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
            mean(values) if values else None,
            seconds,
        )
