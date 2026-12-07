"""Hugging Face Transformers backend: the Phase 2 reference implementation."""
from __future__ import annotations

import threading
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from .base import GenerationResult

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


class HFBackend:
    def __init__(self, model_id: str, dtype: str = "bfloat16", attn_implementation: str = "sdpa",
                 generation: dict | None = None):
        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=_DTYPES[dtype],
            attn_implementation=attn_implementation,
            device_map="cuda" if torch.cuda.is_available() else "cpu",
        )
        self.model.eval()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.load_time_s = time.perf_counter() - t0
        self.model_id = model_id
        self.gen_defaults = generation or {}

    def _gen_kwargs(self, overrides: dict) -> dict:
        cfg = {**self.gen_defaults, **overrides}
        temp = cfg.get("temperature", 0.0)
        kw = dict(
            max_new_tokens=cfg.get("max_new_tokens", 512),
            repetition_penalty=cfg.get("repetition_penalty", 1.0),
            pad_token_id=self.tokenizer.eos_token_id,
        )
        if temp and temp > 0:
            kw.update(do_sample=True, temperature=temp, top_p=cfg.get("top_p", 1.0))
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        return kw

    @torch.inference_mode()
    def generate(self, messages: list[dict], **overrides) -> GenerationResult:
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        n_prompt = inputs["input_ids"].shape[1]

        # Stream tokens on a worker thread so we can timestamp the first one (TTFT).
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        out_holder: dict = {}

        def _run():
            out_holder["ids"] = self.model.generate(**inputs, streamer=streamer, **self._gen_kwargs(overrides))

        t0 = time.perf_counter()
        th = threading.Thread(target=_run)
        th.start()
        ttft = None
        pieces = []
        for piece in streamer:
            if ttft is None:
                ttft = time.perf_counter() - t0
            pieces.append(piece)
        th.join()
        latency = time.perf_counter() - t0

        n_completion = int(out_holder["ids"].shape[1] - n_prompt)
        return GenerationResult(
            text="".join(pieces).strip(),
            prompt_tokens=n_prompt,
            completion_tokens=n_completion,
            latency_s=latency,
            ttft_s=ttft,
        )
