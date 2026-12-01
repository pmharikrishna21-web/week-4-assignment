"""FastAPI RAG chatbot: streaming answers, hallucination checks, cost monitoring."""
import json
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .config import get_settings
from .hallucination import check_answer
from .llm import LLM
from .monitoring import UsageTracker
from .rag import Retriever

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    state["s"] = s
    state["retriever"] = Retriever(s.docs_dir)
    state["llm"] = LLM(s)
    state["tracker"] = UsageTracker(s.usage_db, s.pricing_file)
    yield


app = FastAPI(
    title="RAG Chatbot API",
    version="1.0.0",
    description="Retrieval-augmented chatbot with streaming, hallucination detection and cost monitoring.",
    lifespan=lifespan,
)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, examples=["What is the refund window?"])


class Source(BaseModel):
    source: str
    score: float
    text: str


def _guard_budget():
    s, t = state["s"], state["tracker"]
    if s.daily_budget_usd > 0 and t.today_cost() >= s.daily_budget_usd:
        raise HTTPException(429, "Daily budget exceeded")


def _sources(chunks):
    return [{"source": c.source, "score": round(c.score, 3), "text": c.text} for c in chunks]


def _finish(request_id, question_start, answer, chunks, usage):
    report = check_answer(answer, _sources(chunks), state["s"].grounding_threshold)
    in_tok, out_tok = usage
    latency = (time.time() - question_start) * 1000
    cost = state["tracker"].record(request_id, state["llm"].model, in_tok, out_tok, latency,
                                   report["groundedness"], report["flagged"])
    return {
        "request_id": request_id,
        "hallucination": report,
        "usage": {"model": state["llm"].model, "input_tokens": in_tok, "output_tokens": out_tok,
                  "cost_usd": round(cost, 6), "latency_ms": round(latency, 1)},
    }


@app.get("/health", tags=["system"])
def health():
    return {"status": "ok", "chunks_indexed": len(state["retriever"].chunks),
            "model": state["llm"].model, "mock_mode": state["s"].mock_llm}


@app.post("/chat", tags=["chat"], summary="Ask a question (single JSON response)")
async def chat(req: ChatRequest):
    _guard_budget()
    start, rid = time.time(), uuid.uuid4().hex[:12]
    chunks = state["retriever"].search(req.question, state["s"].top_k)
    answer, usage = "", (0, 0)
    async for kind, val in state["llm"].stream(req.question, chunks):
        if kind == "text":
            answer += val
        else:
            usage = val
    return {"answer": answer.strip(), "sources": _sources(chunks),
            **_finish(rid, start, answer, chunks, usage)}


@app.post("/chat/stream", tags=["chat"], summary="Ask a question (Server-Sent Events stream)")
async def chat_stream(req: ChatRequest):
    """Events: `sources` -> many `token` -> `final` (hallucination report + usage)."""
    _guard_budget()
    start, rid = time.time(), uuid.uuid4().hex[:12]
    chunks = state["retriever"].search(req.question, state["s"].top_k)

    def sse(event: str, data) -> str:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n"

    async def gen():
        yield sse("sources", _sources(chunks))
        answer, usage = "", (0, 0)
        try:
            async for kind, val in state["llm"].stream(req.question, chunks):
                if kind == "text":
                    answer += val
                    yield sse("token", {"text": val})
                else:
                    usage = val
            yield sse("final", {"answer": answer.strip(), **_finish(rid, start, answer, chunks, usage)})
        except Exception as e:  # surface errors to the client instead of dropping the stream
            yield sse("error", {"message": str(e)})

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/metrics", tags=["monitoring"], summary="Token usage, cost and hallucination stats")
def metrics():
    s = state["s"]
    out = state["tracker"].summary()
    out["today_cost_usd"] = round(state["tracker"].today_cost(), 6)
    out["daily_budget_usd"] = s.daily_budget_usd
    out["budget_exceeded"] = bool(s.daily_budget_usd and out["today_cost_usd"] >= s.daily_budget_usd)
    return out


@app.post("/reindex", tags=["system"], summary="Reload documents from DOCS_DIR")
def reindex():
    return {"chunks_indexed": state["retriever"].reindex()}
