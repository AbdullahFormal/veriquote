"""Local model gateway.

Ollama is the only backend that touches a model. It is reached over HTTP on
localhost, which keeps the hard constraint easy to verify: no credentialed text
ever leaves this machine.

Two details are load-bearing and easy to get wrong:

`num_ctx` defaults to 2048 in Ollama. Reports reach ~6,000 tokens (F8) and the
prompt adds more, so the default would silently truncate the tail of long
reports -- producing plausible-looking answers from a report the model never
finished reading. It is set explicitly here and recorded in the manifest.

The model *digest* is captured, not just its name. Tags like `qwen3:8b` are
mutable; the digest is what makes a run reproducible.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

HOST = "http://localhost:11434"
NUM_CTX = 8192

# A legitimate extraction finishes in seconds: median latency is ~3 s and the
# 95th percentile of output is ~120 tokens. Requests that pass this are not slow,
# they are hung -- llama3.1 stalled on a handful of calls and every one sat at
# exactly the old 300 s limit. A tight ceiling turns a hang into a fast retry
# instead of 15 minutes of dead time across three attempts.
REQUEST_TIMEOUT = 90

# Bounds a runaway generation. Well above the observed p95 of ~120 tokens, so it
# never truncates a real answer, but stops one pathological call consuming a
# whole context window.
NUM_PREDICT = 512


class BackendError(RuntimeError):
    pass


@dataclass
class Completion:
    text: str
    parsed: dict | None
    latency_s: float
    eval_count: int | None = None
    prompt_eval_count: int | None = None
    truncated: bool = False


def _post(path: str, payload: dict, timeout: int = 300) -> dict:
    req = urllib.request.Request(
        f"{HOST}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise BackendError(f"{path} -> {e.code}: {e.read()[:300].decode(errors='replace')}") from e
    except (urllib.error.URLError, TimeoutError) as e:
        raise BackendError(f"{path} unreachable: {e}. Is `ollama serve` running?") from e


def available() -> bool:
    try:
        urllib.request.urlopen(f"{HOST}/api/tags", timeout=5).read()
        return True
    except Exception:
        return False


def list_models() -> list[str]:
    with urllib.request.urlopen(f"{HOST}/api/tags", timeout=10) as r:
        return [m["name"] for m in json.load(r).get("models", [])]


def model_fingerprint(model: str) -> dict[str, Any]:
    """Provenance for the manifest: digest, parameter count, quantisation."""
    info = _post("/api/show", {"model": model}, timeout=60)
    details = info.get("details", {})
    return {
        "model": model,
        "digest": info.get("digest"),
        "family": details.get("family"),
        "parameter_size": details.get("parameter_size"),
        "quantization_level": details.get("quantization_level"),
    }


class Ollama:
    """
    `think` controls test-time reasoning on models that support it. It is a
    first-class experimental variable, not a tuning knob: on qwen3:8b, leaving
    it at the default costs ~5.7x the latency and ~35x the output tokens, and
    whether that buys accuracy on evidence-grounded extraction is an open
    question this project is well placed to answer. Recorded in every manifest
    so no run is ambiguous about which regime produced it.
    """

    def __init__(self, model: str, seed: int = 0, temperature: float = 0.0,
                 num_ctx: int = NUM_CTX, retries: int = 2,
                 think: bool | None = None, timeout: int = REQUEST_TIMEOUT,
                 num_predict: int = NUM_PREDICT):
        self.model = model
        self.seed = seed
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.retries = retries
        self.think = think
        self.timeout = timeout
        self.num_predict = num_predict

    def fingerprint(self) -> dict[str, Any]:
        return {**model_fingerprint(self.model), "seed": self.seed,
                "temperature": self.temperature, "num_ctx": self.num_ctx,
                "think": self.think, "timeout_s": self.timeout,
                "num_predict": self.num_predict}

    def generate(self, system: str, user: str, schema: dict | None = None) -> Completion:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "seed": self.seed,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
            },
        }
        if schema is not None:
            payload["format"] = schema
        if self.think is not None:
            payload["think"] = self.think

        last: Exception | None = None
        for attempt in range(self.retries + 1):
            t0 = time.time()
            try:
                r = _post("/api/chat", payload, timeout=self.timeout)
            except BackendError as e:
                last = e
                time.sleep(2 * (attempt + 1))
                continue

            text = r.get("message", {}).get("content", "")
            try:
                parsed = json.loads(text) if text.strip() else None
            except json.JSONDecodeError:
                parsed = None

            prompt_tokens = r.get("prompt_eval_count")
            return Completion(
                text=text,
                parsed=parsed,
                latency_s=round(time.time() - t0, 3),
                eval_count=r.get("eval_count"),
                prompt_eval_count=prompt_tokens,
                # Ollama silently drops the overflow rather than erroring, so a
                # prompt at the context limit is a red flag, not a coincidence.
                truncated=bool(prompt_tokens and prompt_tokens >= self.num_ctx - 8),
            )

        raise BackendError(f"generate failed after {self.retries + 1} attempts: {last}")


class Mock:
    """Deterministic stand-in so the pipeline can be exercised without a GPU."""

    def __init__(self, value: str = "T2", evidence: str = "Tumor Size: Greatest diameter is 2.4 cm"):
        self.value, self.evidence = value, evidence
        self.model = "mock"

    def fingerprint(self) -> dict[str, Any]:
        return {"model": "mock", "digest": None}

    def generate(self, system: str, user: str, schema: dict | None = None) -> Completion:
        obj: dict[str, Any] = {"value": self.value}
        if schema and "evidence" in schema.get("properties", {}):
            obj["evidence"] = self.evidence
        return Completion(json.dumps(obj), obj, 0.0)
