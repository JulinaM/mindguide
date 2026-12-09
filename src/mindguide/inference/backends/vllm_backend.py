"""vLLM offline backend (in-process engine). Runs in the separate vLLM env (hpc/setup_vllm_env.sh).

For streaming TTFT/ITL under concurrent load, use the OpenAI-compatible server + bench/load_test.py instead;
this backend is for eval runs and offline throughput.
"""
from __future__ import annotations

import time

from .base import GenerationResult


class VLLMBackend:
    name = "vllm"

    def __init__(self, model_id: str, dtype: str = "bfloat16", generation: dict | None = None,
                 quantization: str | None = None, gpu_memory_utilization: float = 0.85,
                 max_model_len: int = 8192, enforce_eager: bool = False,
                 enable_prefix_caching: bool = True, **_):
        from vllm import LLM

        t0 = time.perf_counter()
        self.llm = LLM(model=model_id, dtype=dtype,
                       quantization=None if quantization in (None, "none") else quantization,
                       gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len,
                       enforce_eager=enforce_eager, enable_prefix_caching=enable_prefix_caching,
                       seed=0)
        self.load_time_s = time.perf_counter() - t0
        self.tokenizer = self.llm.get_tokenizer()
        self.model_id = model_id
        self.quantization = quantization or "none"
        self.enable_prefix_caching = enable_prefix_caching
        self.gen_defaults = generation or {}

    def _params(self, overrides: dict):
        from vllm import SamplingParams

        cfg = {**self.gen_defaults, **overrides}
        return SamplingParams(
            max_tokens=cfg.get("max_new_tokens", 512),
            temperature=cfg.get("temperature", 0.0),
            top_p=cfg.get("top_p", 1.0) if cfg.get("temperature", 0.0) else 1.0,
            repetition_penalty=cfg.get("repetition_penalty", 1.0),
            ignore_eos=bool(cfg.get("fixed_length")),
        )

    def format(self, messages: list[dict]) -> str:
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def generate(self, messages: list[dict], **overrides) -> GenerationResult:
        t0 = time.perf_counter()
        out = self.llm.generate([self.format(messages)], self._params(overrides), use_tqdm=False)[0]
        dt = time.perf_counter() - t0
        return GenerationResult(out.outputs[0].text.strip(), len(out.prompt_token_ids),
                                len(out.outputs[0].token_ids), dt, None)

    def generate_batch(self, batch: list[list[dict]], **overrides) -> dict:
        prompts = [self.format(m) for m in batch]
        t0 = time.perf_counter()
        outs = self.llm.generate(prompts, self._params(overrides), use_tqdm=False)
        dt = time.perf_counter() - t0
        return {"latency_s": dt,
                "prompt_tokens": sum(len(o.prompt_token_ids) for o in outs),
                "completion_tokens": sum(len(o.outputs[0].token_ids) for o in outs)}
