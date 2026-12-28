"""A small Ollama client that always returns JSON matching a schema."""

import httpx
from pydantic import BaseModel, ValidationError

from app.config import Settings


class LLMError(RuntimeError):
    """The LLM could not be reached or gave an unusable reply."""


class OllamaLLM:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.http = httpx.Client(
            base_url=settings.ollama_url, timeout=settings.llm_timeout_s
        )

    def chat[T: BaseModel](self, messages: list[dict], schema: type[T]) -> T:
        s = self.settings
        request = {
            "model": s.llm_model,
            "messages": messages,
            "format": schema.model_json_schema(),  # forces valid JSON
            "stream": False,
            "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 1500},
        }
        if s.llm_think is not None:
            request["think"] = s.llm_think
        try:
            reply = self.http.post("/api/chat", json=request)
        except httpx.TimeoutException as error:
            raise LLMError(f"The model took longer than {s.llm_timeout_s:.0f}s.") from error
        except httpx.HTTPError as error:
            raise LLMError(f"Cannot reach Ollama at {s.ollama_url}. Is it running?") from error
        if reply.status_code == 404:
            raise LLMError(f"Model missing. Run: ollama pull {s.llm_model}")
        if reply.is_error:
            raise LLMError(f"Ollama returned {reply.status_code}: {reply.text[:200]}")
        try:
            return schema.model_validate_json(reply.json()["message"]["content"])
        except (ValidationError, KeyError, ValueError) as error:
            raise LLMError("The model's reply was not valid JSON (possibly cut off).") from error
