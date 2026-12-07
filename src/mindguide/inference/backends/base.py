from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float            # end-to-end generate() wall time
    ttft_s: float | None = None  # time to first generated token
    extra: dict = field(default_factory=dict)

    @property
    def tokens_per_s(self) -> float:
        decode = self.latency_s - (self.ttft_s or 0.0)
        return self.completion_tokens / decode if decode > 0 else 0.0


class Backend(Protocol):
    def generate(self, messages: list[dict], **gen_kwargs) -> GenerationResult: ...
