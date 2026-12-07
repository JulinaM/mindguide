"""FastAPI app. Questions are NOT logged by default (privacy); only route and latency are."""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool

from mindguide.api.schemas import AskRequest, AskResponse, Citation

log = logging.getLogger("mindguide.api")
logging.basicConfig(level=logging.INFO)
STATE: dict = {}


def build_pipeline():
    from mindguide.inference.generate import load_backend
    from mindguide.pipeline import MindGuidePipeline
    from mindguide.rag.retrieve import Retriever

    return MindGuidePipeline(
        backend=load_backend(os.getenv("MG_INFERENCE_CONFIG", "configs/inference.yaml")),
        retriever=Retriever(os.getenv("MG_RAG_CONFIG", "configs/rag.yaml")),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    if "pipeline" not in STATE:  # tests inject a fake pipeline
        STATE["pipeline"] = build_pipeline()
    yield
    STATE.clear()


app = FastAPI(title="MindGuide", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "ready": "pipeline" in STATE}


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    pipe = STATE.get("pipeline")
    if pipe is None:
        raise HTTPException(503, "model not loaded")
    # Generation is blocking; run it off the event loop. (Phase 2 swaps in vLLM for real concurrency.)
    ans = await run_in_threadpool(pipe.answer, req.question, req.use_rag, req.top_k)
    latency_ms = ans.timings.get("total_s", 0.0) * 1000
    log.info("route=%s safety=%s latency_ms=%.0f n_cit=%d", ans.route, ans.safety_level, latency_ms, len(ans.citations))
    return AskResponse(
        answer=ans.answer,
        route=ans.route,
        citations=[Citation(n=c["n"], org=c["org"], title=c["title"], url=c["url"]) for c in ans.citations],
        latency_ms=round(latency_ms, 1),
    )
