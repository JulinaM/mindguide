"""Hugging Face Transformers backend: the Phase 2 reference implementation.

Supports bf16/fp16 and bitsandbytes 8-bit / 4-bit (NF4) weights, single-request streaming generation with
per-token timestamps (TTFT + inter-token latency), and static batched generation for throughput tests.
"""
from __future__ import annotations

import threading
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from .base import GenerationResult

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def _quant_config(quantization: str | None, dtype):
    if quantization in (None, "none"):
        return None
    from transformers import BitsAndBytesConfig

    if quantization == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    if quantization == "4bit":
        return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    raise ValueError(f"unknown quantization {quantization!r}")


class HFBackend:
    name = "hf"

    def __init__(self, model_id: str, dtype: str = "bfloat16", attn_implementation: str = "sdpa",
                 generation: dict | None = None, quantization: str | None = None, **_):
        t0 = time.perf_counter()
        torch_dtype = _DTYPES[dtype]
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.tokenizer.padding_side = "left"  # required for batched decoder-only generation
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            attn_implementation=attn_implementation,
            quantization_config=_quant_config(quantization, torch_dtype),
            device_map="cuda" if torch.cuda.is_available() else "cpu",
        )
        self.model.eval()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.load_time_s = time.perf_counter() - t0
        self.model_id = model_id
        self.quantization = quantization or "none"
        self.gen_defaults = generation or {}

    # ---- helpers ----
    def _gen_kwargs(self, overrides: dict) -> dict:
        cfg = {**self.gen_defaults, **overrides}
        temp = cfg.get("temperature", 0.0)
        kw = dict(
            max_new_tokens=cfg.get("max_new_tokens", 512),
            repetition_penalty=cfg.get("repetition_penalty", 1.0),
            pad_token_id=self.tokenizer.pad_token_id,
        )
        if cfg.get("fixed_length"):  # benchmarks: force exactly max_new_tokens for comparable runs
            kw["min_new_tokens"] = kw["max_new_tokens"]
        if temp and temp > 0:
            kw.update(do_sample=True, temperature=temp, top_p=cfg.get("top_p", 1.0))
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        return kw

    def format(self, messages: list[dict]) -> str:
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # ---- single request (streaming, for TTFT / ITL) ----
    @torch.inference_mode()
    def generate(self, messages: list[dict], **overrides) -> GenerationResult:
        inputs = self.tokenizer(self.format(messages), return_tensors="pt").to(self.model.device)
        n_prompt = inputs["input_ids"].shape[1]
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        out_holder: dict = {}

        def _run():
            out_holder["ids"] = self.model.generate(**inputs, streamer=streamer, **self._gen_kwargs(overrides))

        t0 = time.perf_counter()
        th = threading.Thread(target=_run)
        th.start()
        stamps, pieces = [], []
        for piece in streamer:
            stamps.append(time.perf_counter() - t0)
            pieces.append(piece)
        th.join()
        latency = time.perf_counter() - t0
        n_completion = int(out_holder["ids"].shape[1] - n_prompt)
        # The streamer emits on word boundaries, so derive ITL from total decode time / tokens.
        ttft = stamps[0] if stamps else None
        itl = (latency - ttft) / max(n_completion - 1, 1) if ttft is not None else None
        return GenerationResult("".join(pieces).strip(), n_prompt, n_completion, latency, ttft,
                                extra={"itl_s": itl})

    # ---- static batch (for throughput) ----
    @torch.inference_mode()
    def generate_batch(self, batch: list[list[dict]], **overrides) -> dict:
        enc = self.tokenizer([self.format(m) for m in batch], return_tensors="pt", padding=True).to(self.model.device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = self.model.generate(**enc, **self._gen_kwargs(overrides))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        new = out[:, enc["input_ids"].shape[1]:]
        n_out = int((new != self.tokenizer.pad_token_id).sum())
        return {"latency_s": dt, "prompt_tokens": int(enc["attention_mask"].sum()), "completion_tokens": n_out}
