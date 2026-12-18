"""Ollama HTTP client for Maestro.

Reads configuration from environment variables:
    OLLAMA_BASE_URL   default: http://localhost:11434
    OLLAMA_MODEL      default: qwen3:8b

All agents share this single client; the model is configured once and agents
differentiate themselves through system prompts / context, not separate models.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any


# ---------------------------------------------------------------------------
# Configuration (environment-driven, never hard-coded)
# ---------------------------------------------------------------------------
DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL    = "qwen3:8b"

OLLAMA_BASE_URL: str = os.environ.get("OLLAMA_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
OLLAMA_MODEL:    str = os.environ.get("OLLAMA_MODEL",    DEFAULT_MODEL)

REQUEST_TIMEOUT  = int(os.environ.get("OLLAMA_TIMEOUT",  "120"))   # seconds


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------
class OllamaConnectionError(RuntimeError):
    """Raised when Ollama is not reachable at the configured base URL."""


class OllamaTimeoutError(RuntimeError):
    """Raised when an Ollama request exceeds the configured timeout."""


class OllamaModelError(RuntimeError):
    """Raised when the requested model is not available in Ollama."""


# ---------------------------------------------------------------------------
# Low-level HTTP helper
# ---------------------------------------------------------------------------
def _post(url: str, payload: dict, timeout: int = REQUEST_TIMEOUT) -> dict:
    """POST JSON payload to *url* and return the parsed response dict."""
    data = json.dumps(payload).encode()
    req  = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.URLError as exc:
        if "timed out" in str(exc).lower() or "timeout" in str(exc).lower():
            raise OllamaTimeoutError(
                f"Ollama request timed out after {timeout}s. "
                "Try increasing OLLAMA_TIMEOUT environment variable."
            ) from exc
        raise OllamaConnectionError(
            f"Cannot reach Ollama at {OLLAMA_BASE_URL}.\n"
            "  → Is 'ollama serve' running?\n"
            f"  → Original error: {exc}"
        ) from exc
    except TimeoutError as exc:
        raise OllamaTimeoutError(f"Ollama request timed out after {timeout}s.") from exc


def _get(url: str, timeout: int = 10) -> dict:
    """GET *url* and return parsed JSON."""
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.URLError as exc:
        raise OllamaConnectionError(
            f"Cannot reach Ollama at {OLLAMA_BASE_URL}.\n"
            "  → Is 'ollama serve' running?\n"
            f"  → Original error: {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# OllamaClient
# ---------------------------------------------------------------------------
class OllamaClient:
    """Thin client around the Ollama /api/chat endpoint.

    All Maestro agents share one instance of this client.  The agent's
    *role* is expressed through ``system_prompt``; the model itself is shared.
    """

    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        model:    str = OLLAMA_MODEL,
        timeout:  int = REQUEST_TIMEOUT,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model    = model
        self.timeout  = timeout

    # -- connectivity --------------------------------------------------------
    def ping(self) -> bool:
        """Return True if Ollama is reachable (does NOT check model availability)."""
        try:
            _get(f"{self.base_url}/api/tags", timeout=5)
            return True
        except OllamaConnectionError:
            return False

    def check_model(self) -> bool:
        """Return True if *self.model* is available locally."""
        try:
            data = _get(f"{self.base_url}/api/tags", timeout=5)
            models = [m.get("name", "") for m in data.get("models", [])]
            # Match either exact name or prefix (e.g. "qwen3:8b" matches "qwen3:8b")
            return any(m == self.model or m.startswith(self.model.split(":")[0]) for m in models)
        except OllamaConnectionError:
            return False

    def assert_ready(self) -> None:
        """Raise clear errors if Ollama or the model is not ready."""
        if not self.ping():
            raise OllamaConnectionError(
                f"Ollama is not reachable at {self.base_url}.\n"
                "  → Run: ollama serve"
            )
        if not self.check_model():
            raise OllamaModelError(
                f"Model '{self.model}' is not available in Ollama.\n"
                f"  → Run: ollama pull {self.model}\n"
                f"  → Or set OLLAMA_MODEL to an installed model."
            )

    # -- generation ----------------------------------------------------------
    def chat(
        self,
        system_prompt: str,
        user_prompt:   str,
        temperature:   float = 0.3,
        stream:        bool  = False,
    ) -> str:
        """Send a chat request and return the assistant's text response.

        Handles Qwen3:8b's extended-thinking mode by:
        1. Passing ``think: false`` in the payload to disable thinking where
           the Ollama version supports it (harmlessly ignored otherwise).
        2. Stripping any ``<think>...</think>`` blocks from the response.
        3. Retrying once with an explicit /no-think instruction if the
           stripped content is empty.
        """
        payload = {
            "model":  self.model,
            "stream": stream,
            # think:false disables Qwen3 extended-thinking mode in Ollama >=0.6.5
            "think":   False,
            "options": {
                "temperature": temperature,
                "num_predict": 4096,   # max output tokens — prevents artifact truncation
                "num_ctx":     8192,   # context window for large prompts + history
            },
            "messages": [
                {"role": "system",  "content": system_prompt},
                {"role": "user",    "content": user_prompt},
            ],
        }
        resp = _post(f"{self.base_url}/api/chat", payload, timeout=self.timeout)
        # /api/chat (non-stream) returns {"message": {"content": "..."}, ...}
        raw_content = resp.get("message", {}).get("content", "")
        content = _strip_think_tags(raw_content).strip()

        # If the model returned only <think>…</think> with no actual output,
        # retry once with an explicit instruction to skip the thinking block.
        if not content:
            retry_prompt = (
                "/no-think\n\n"
                + user_prompt
                + "\n\nRespond directly. Do not use <think> tags."
            )
            payload2 = dict(payload)
            payload2["messages"] = [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": retry_prompt},
            ]
            resp2    = _post(f"{self.base_url}/api/chat", payload2, timeout=self.timeout)
            raw2     = resp2.get("message", {}).get("content", "")
            content  = _strip_think_tags(raw2).strip()
        if not content:
            raise RuntimeError(
                f"Ollama returned an empty response.\n"
                f"Full response: {resp}"
            )
        return content.strip()

    def chat_json(
        self,
        system_prompt: str,
        user_prompt:   str,
        temperature:   float = 0.2,
        repair_attempts: int = 3,
    ) -> Any:
        """Like ``chat`` but parses and returns a JSON object.

        If the model wraps its JSON in markdown code fences (```json ... ```)
        those are stripped automatically.  Up to *repair_attempts* retries
        are made if the response is not valid JSON.
        """
        last_exc: Exception | None = None
        for attempt in range(1, repair_attempts + 1):
            raw = self.chat(system_prompt, user_prompt, temperature=temperature)
            try:
                return _extract_json(raw)
            except (json.JSONDecodeError, ValueError) as exc:
                last_exc = exc
                if attempt < repair_attempts:
                    # Ask the model to correct itself
                    user_prompt = (
                        f"Your previous response was not valid JSON.\n"
                        f"Error: {exc}\n\n"
                        f"Original response:\n{raw}\n\n"
                        "Please respond ONLY with valid JSON, no markdown, no explanation."
                    )
        raise ValueError(
            f"Could not obtain valid JSON from Ollama after {repair_attempts} attempts.\n"
            f"Last error: {last_exc}"
        )


# ---------------------------------------------------------------------------
# Qwen3 thinking-block stripper
# ---------------------------------------------------------------------------
_THINK_TAG = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _strip_think_tags(text: str) -> str:
    """Remove Qwen3's <think>...</think> reasoning blocks from a response.

    Qwen3:8b may emit an extended chain-of-thought block before the actual
    answer.  We strip these so callers always receive clean output.
    """
    return _THINK_TAG.sub("", text).strip()


# ---------------------------------------------------------------------------
# JSON extraction helper
# ---------------------------------------------------------------------------
_CODE_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _extract_json(text: str) -> Any:
    """Extract and parse JSON from a string, stripping markdown fences if present."""
    # Try direct parse first
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    # Try to find a code fence
    m = _CODE_FENCE.search(stripped)
    if m:
        candidate = m.group(1).strip()
        return json.loads(candidate)

    # Try to find first { ... } or [ ... ] block
    for start_char, end_char in [("{", "}"), ("[", "]")]:
        start = stripped.find(start_char)
        end   = stripped.rfind(end_char)
        if start != -1 and end != -1 and end > start:
            candidate = stripped[start:end + 1]
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass

    raise ValueError(f"No valid JSON found in response:\n{text[:500]}")
