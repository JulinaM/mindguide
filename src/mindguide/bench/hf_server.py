"""Minimal OpenAI-compatible streaming server around the HF backend: the "naive serving" baseline.

One model, one request at a time (a lock), which is what a plain Transformers deployment does unless you
build batching yourself. bench/load_test.py hits this and `vllm serve` with the same client, so the
concurrency comparison is apples to apples.

    python -m mindguide.bench.hf_server --config configs/inference/hf_bf16.yaml --port 8001
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import uuid

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

app = FastAPI()
STATE: dict = {}
LOCK = threading.Lock()


@app.get("/v1/models")
def models():
    return {"data": [{"id": STATE["be"].model_id}]}


@app.post("/v1/chat/completions")
async def chat(req: Request):
    body = await req.json()
    be = STATE["be"]
    max_tokens = body.get("max_tokens", 256)
    fixed = bool(body.get("ignore_eos", False))

    def stream():
        from transformers import TextIteratorStreamer

        rid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        with LOCK:  # serialize: no batching in the naive baseline
            inputs = be.tokenizer(be.format(body["messages"]), return_tensors="pt").to(be.model.device)
            streamer = TextIteratorStreamer(be.tokenizer, skip_prompt=True, skip_special_tokens=True)
            holder = {}
            th = threading.Thread(target=lambda: holder.update(ids=be.model.generate(
                **inputs, streamer=streamer, **be._gen_kwargs({"max_new_tokens": max_tokens, "fixed_length": fixed,
                                                               "temperature": body.get("temperature", 0.0)}))))
            th.start()
            for piece in streamer:
                if piece:
                    chunk = {"id": rid, "object": "chat.completion.chunk", "created": int(time.time()),
                             "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
                    yield f"data: {json.dumps(chunk)}\n\n"
            th.join()
            n_prompt = inputs["input_ids"].shape[1]
            n_out = int(holder["ids"].shape[1] - n_prompt)
        final = {"id": rid, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                 "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_out, "total_tokens": n_prompt + n_out}}
        yield f"data: {json.dumps(final)}\n\ndata: [DONE]\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/inference/hf_bf16.yaml")
    ap.add_argument("--port", type=int, default=8001)
    args = ap.parse_args()
    from mindguide.inference.generate import load_backend

    STATE["be"] = load_backend(args.config)
    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
