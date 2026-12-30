from enum import Enum
import json
import os
import re
import threading
import time
from pathlib import Path

from openai import OpenAI

from async_collab.llm.llm_client import LLMClient


class LLMModelName(Enum):
    dev_gpt_4_turbo = "dev-gpt-4-turbo"
    dev_gpt_35_turbo = "dev-gpt-35-turbo"
    dev_gpt_4_turbo_chat_completions = "dev-gpt-4-turbo-chat-completions"
    dev_gpt_4o_2024_05_13 = "dev-gpt-4o-2024-05-13"
    dev_phi3_medium_128k_instruct = "dev-phi-3-medium-128k-instruct"


_ACTION_RE = re.compile(r"(?:Enterprise|EnterpriseSearch|System|Reflection)\.\w+\(")


def _first_balanced_call(text: str) -> str:
    """Return the first complete Class.method(...) call, allowing multiline strings."""
    match = _ACTION_RE.search(text)
    if match is None:
        return text.strip()
    depth = 0
    quote = None
    escaped = False
    for index in range(match.end() - 1, len(text)):
        char = text[index]
        if quote is not None:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return text[match.start():index + 1].strip()
    return text[match.start():].strip()


_LOG_LOCK = threading.Lock()


def _log(record: dict):
    path = os.getenv("PEOPLEJOIN_CALL_LOG")
    if not path:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with _LOG_LOCK:
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())


class MyLLMClient(LLMClient):
    default_model: str

    def __init__(self, default_model: str = "dev-gpt-4-turbo"):
        self.default_model = default_model
        self.base_url = os.getenv("PEOPLEJOIN_BASE_URL", "http://127.0.0.1:8000/v1")
        self.api_key = os.getenv("PEOPLEJOIN_API_KEY", "EMPTY")
        self.model = os.getenv("PEOPLEJOIN_MODEL", "Qwen3.8-27B")
        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key,
                             timeout=600.0, max_retries=0)

    def get_response_str(
        self,
        user_prompt: str,
        temperature: float = 0,
        max_tokens: int = 2800,
        top_p: float = 0.95,
        system_instruction: str = "",
        stop: str | None = None,
        model: str | None = None,
    ) -> str | None:
        max_tokens = int(os.getenv("PEOPLEJOIN_MAX_OUTPUT_TOKENS", max_tokens))
        if model is None:
            model = self.default_model
        if system_instruction:
            user_prompt = f"{system_instruction}\n{user_prompt}"
        temperature = float(os.getenv("PEOPLEJOIN_TEMPERATURE", temperature))
        seed_env = os.getenv("PEOPLEJOIN_SEED", "")
        request = {
            "model": self.model,
            "messages": [{"role": "user", "content": user_prompt}],
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        }
        if os.getenv("PEOPLEJOIN_NO_EXTRA_BODY") != "1":
            request["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        if seed_env:
            request["seed"] = int(seed_env)
        agent_turn = user_prompt.rstrip().endswith(">>>")
        if agent_turn:
            request["stop"] = "\n>>>"
        elif stop:
            request["stop"] = stop
        started = time.monotonic()
        try:
            response = self.client.chat.completions.create(**request)
            text = response.choices[0].message.content or ""
            # The official agent prompt is completion-style and ends with ">>>".
            # Chat-tuned models echo that marker; strip it before the action parser.
            if agent_turn:
                text = text.lstrip()
                while text.startswith(">>>"):
                    text = text[3:].lstrip()
                text = _first_balanced_call(text)
            usage = getattr(response, "usage", None)
            _log({
                "time": time.time(), "model": self.model, "requested_model": model,
                "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0,
                "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0,
                "elapsed_sec": time.monotonic() - started, "ok": True,
                "max_tokens": max_tokens, "stop": stop,
                "prompt_sha256": __import__("hashlib").sha256(user_prompt.encode()).hexdigest(),
                "response_sha256": __import__("hashlib").sha256(text.encode()).hexdigest(),
            })
            return text
        except Exception as exc:
            _log({"time": time.time(), "model": self.model, "requested_model": model,
                  "elapsed_sec": time.monotonic() - started, "ok": False,
                  "error": type(exc).__name__, "detail": str(exc)[:500],
                  "max_tokens": max_tokens})
            raise


llm_client: LLMClient | None = None


def get_llm_client(default_model: str = str(LLMModelName.dev_gpt_4_turbo.value)) -> LLMClient:
    global llm_client
    if llm_client is None or llm_client.default_model != default_model:
        llm_client = MyLLMClient(default_model=default_model)
    return llm_client
