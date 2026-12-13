"""LLM client.

`LLMClient` talks to any provider LiteLLM supports. The default is Claude Haiku
5.5 (`anthropic/claude-haiku-5-5`); set `TC_LLM_MODEL=groq/llama-3.3-70b-versatile` to run the spec's
Groq stack (needs GROQ_API_KEY). Structured outputs go through Instructor in MD_JSON mode,
which works on every provider. Transient errors are retried with exponential
backoff and then raised as `LLMError`, so callers can degrade gracefully.
Every response is cached on disk, which makes evaluation re-runs free and
reproducible."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Callable, TypeVar

from pydantic import BaseModel

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """The LLM call failed after all retries (or the output did not validate)."""


class DiskCache:
    def __init__(self, directory: str | Path | None):
        self.dir = Path(directory) if directory else None
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(*parts: object) -> str:
        return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()

    def get(self, key: str) -> str | None:
        if not self.dir:
            return None
        p = self.dir / key[:2] / f"{key}.json"
        return json.loads(p.read_text())["value"] if p.exists() else None

    def put(self, key: str, value: str) -> None:
        if self.dir:
            (self.dir / key[:2]).mkdir(exist_ok=True)
            (self.dir / key[:2] / f"{key}.json").write_text(json.dumps({"value": value}))


def with_retries(fn: Callable[[], T], retries: int, what: str):
    import litellm
    retryable = (litellm.RateLimitError, litellm.APIConnectionError, litellm.Timeout,
                 litellm.ServiceUnavailableError, litellm.InternalServerError)
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return fn()
        except retryable as exc:
            last = exc
            wait = min(30.0, 2.0 * 2 ** attempt)
            log.warning("%s failed (%s), retry %d/%d in %.0fs", what, type(exc).__name__, attempt + 1, retries, wait)
            time.sleep(wait)
        except Exception as exc:  # auth / bad request / validation: not retryable
            raise LLMError(f"{what} failed: {type(exc).__name__}: {exc}") from exc
    raise LLMError(f"{what} failed after {retries} retries: {last}")


class LLMClient:
    def __init__(self, model: str = "anthropic/claude-haiku-5-5", max_tokens: int = 1500,
                 timeout: float = 60.0, max_retries: int = 3, cache_dir: str | Path | None = None):
        import litellm
        from dotenv import load_dotenv
        load_dotenv()
        litellm.drop_params = True  # Claude 5.5 rejects non-default temperature; never send one
        litellm.suppress_debug_info = True
        self.model, self.max_tokens, self.timeout, self.max_retries = model, max_tokens, timeout, max_retries
        self.cache = DiskCache(cache_dir)
        self.usage = {"calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def _params(self) -> dict:
        return {"model": self.model, "max_tokens": self.max_tokens, "timeout": self.timeout}

    @staticmethod
    def _messages(prompt: str, system: str | None) -> list[dict]:
        return ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]

    def _track(self, resp) -> None:
        self.usage["calls"] += 1
        if u := getattr(resp, "usage", None):
            self.usage["prompt_tokens"] += getattr(u, "prompt_tokens", 0) or 0
            self.usage["completion_tokens"] += getattr(u, "completion_tokens", 0) or 0

    def generate(self, prompt: str, system: str | None = None) -> str:
        import litellm
        params = self._params()
        key = self.cache.key("text", params, system, prompt)
        if (hit := self.cache.get(key)) is not None:
            self.usage["cached"] += 1
            return hit

        def call():
            resp = litellm.completion(messages=self._messages(prompt, system), **params)
            self._track(resp)
            return resp.choices[0].message.content or ""

        text = with_retries(call, self.max_retries, f"LLM call to {self.model}")
        self.cache.put(key, text)
        return text

    def structured(self, prompt: str, response_model: type[T], system: str | None = None) -> T:
        import instructor
        import litellm
        params = self._params()
        key = self.cache.key("struct", params, system, prompt, response_model.model_json_schema())
        if (hit := self.cache.get(key)) is not None:
            self.usage["cached"] += 1
            return response_model.model_validate_json(hit)
        client = _instructor_client()

        def call():
            p = dict(params)
            for attempt in range(2):
                try:
                    obj, raw = client.chat.completions.create_with_completion(
                        messages=self._messages(prompt, system), response_model=response_model, max_retries=2, **p)
                    self._track(raw)
                    return obj
                except Exception as exc:  # noqa: BLE001
                    # output cut off by max_tokens: retry once with double the budget (cache key unchanged)
                    if attempt == 0 and type(exc).__name__ == "IncompleteOutputException":
                        p["max_tokens"] = p["max_tokens"] * 2
                        continue
                    raise

        obj = with_retries(call, self.max_retries, f"structured LLM call to {self.model}")
        self.cache.put(key, obj.model_dump_json())
        return obj


_CLIENT_LOCK = __import__("threading").Lock()
_CLIENT = None


def _instructor_client():
    """One shared Instructor client: instructor's mode registry is populated lazily and is not
    thread-safe on first use, so concurrent first calls must not each build their own client."""
    global _CLIENT
    with _CLIENT_LOCK:
        if _CLIENT is None:
            import instructor
            import litellm
            from instructor.v2.core.registry import mode_registry
            for prov, mode in list(mode_registry._lazy_loaders):   # load lazily-registered handlers up front
                if prov.value in ("openai", "anthropic"):
                    try:
                        mode_registry.get_handlers(prov, mode)
                    except Exception:   # noqa: BLE001 - an optional provider SDK may be missing
                        pass
            _CLIENT = instructor.from_litellm(litellm.completion, mode=instructor.Mode.MD_JSON)
        return _CLIENT


class FakeLLM:
    """Deterministic offline LLM for tests (and for running without a key)."""

    model = "fake"

    def __init__(self, responder: Callable[[str], str] | None = None, fail: bool = False):
        self.responder = responder or (lambda prompt: "placeholder")
        self.fail = fail
        self.usage = {"calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0}
        self.prompts: list[str] = []

    def generate(self, prompt: str, system: str | None = None) -> str:
        if self.fail:
            raise LLMError("simulated API outage")
        self.prompts.append(prompt)
        self.usage["calls"] += 1
        return self.responder(prompt)

    def structured(self, prompt: str, response_model: type[T], system: str | None = None) -> T:
        text = self.generate(prompt, system)
        try:
            return response_model.model_validate_json(text)
        except ValueError as exc:
            raise LLMError(f"structured output did not validate: {exc}") from exc
