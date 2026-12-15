"""Chat backends for the model-driven agent.

* ``LlamaCppBackend`` — a local open-weights GGUF model via llama-cpp-python
  (default; nothing leaves the machine).
* ``ReplayBackend`` — returns scripted outputs; used in tests and CI.

There is deliberately no paid-API backend. Adding one means implementing
``ChatBackend`` and is gated on the project owner's approval.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

Messages = list[dict[str, str]]


class ChatBackend(Protocol):
    def complete(self, messages: Messages) -> str: ...

    def describe(self) -> dict[str, Any]: ...


class ReplayBackend:
    """Returns the given outputs in order; repeats the last one when exhausted."""

    def __init__(self, outputs: Sequence[str]) -> None:
        if not outputs:
            raise ValueError("ReplayBackend needs at least one output")
        self.outputs = list(outputs)
        self.i = 0
        self.prompts: list[Messages] = []

    def complete(self, messages: Messages) -> str:
        self.prompts.append([dict(m) for m in messages])
        out = self.outputs[min(self.i, len(self.outputs) - 1)]
        self.i += 1
        return out

    def describe(self) -> dict[str, Any]:
        return {"backend": "replay", "n_outputs": len(self.outputs)}


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


class LlamaCppBackend:
    """Greedy (temperature 0) decoding with a fixed seed, for reproducibility."""

    def __init__(
        self,
        model_path: str | Path,
        n_ctx: int = 8192,
        seed: int = 0,
        temperature: float = 0.0,
        max_tokens: int = 320,
        n_threads: int | None = None,
    ) -> None:
        try:
            from llama_cpp import Llama
        except ImportError as e:  # pragma: no cover - depends on optional extra
            raise RuntimeError(
                "llama-cpp-python is not installed; `pip install -e .[llama]`"
            ) from e
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"model file not found: {self.model_path}")
        self.n_ctx, self.seed, self.temperature, self.max_tokens = (
            n_ctx,
            seed,
            temperature,
            max_tokens,
        )
        self.n_threads = n_threads
        self._llm = Llama(
            model_path=str(self.model_path),
            n_ctx=n_ctx,
            seed=seed,
            n_threads=n_threads,
            verbose=False,
        )
        self._sha: str | None = None

    def complete(self, messages: Messages) -> str:  # pragma: no cover - needs weights
        out = self._llm.create_chat_completion(
            messages=messages,
            temperature=self.temperature,
            top_p=1.0,
            top_k=1,
            max_tokens=self.max_tokens,
            seed=self.seed,
        )
        return str(out["choices"][0]["message"]["content"] or "")

    def describe(self) -> dict[str, Any]:  # pragma: no cover - needs weights
        import llama_cpp

        if self._sha is None:
            self._sha = sha256_file(self.model_path)
        return {
            "backend": "llama.cpp",
            "llama_cpp_python": llama_cpp.__version__,
            "model_file": self.model_path.name,
            "model_sha256": self._sha,
            "temperature": self.temperature,
            "top_k": 1,
            "seed": self.seed,
            "n_ctx": self.n_ctx,
            "max_tokens": self.max_tokens,
        }
