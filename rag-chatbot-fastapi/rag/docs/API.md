# API Reference

Base URL: `http://localhost:8000`. Interactive docs: `/docs` (Swagger) and `/redoc`.

## POST /chat
Returns one JSON response.

**Request**
```json
{"question": "How long do I have to request a refund?"}
```
`question`: string, 1 to 2000 characters.

**Response 200**
```json
{
  "answer": "Customers can request a full refund within 30 days of purchase.",
  "sources": [{"source": "refund_policy.md", "score": 0.61, "text": "..."}],
  "request_id": "a1b2c3d4e5f6",
  "hallucination": {
    "groundedness": 1.0,
    "flagged": false,
    "claims": [{"claim": "...", "supported": true, "similarity": 0.74,
                "best_source": "refund_policy.md", "reason": "supported"}],
    "unsupported": []
  },
  "usage": {"model": "claude-sonnet-5-5", "input_tokens": 412, "output_tokens": 38,
            "cost_usd": 0.001806, "latency_ms": 950.2}
}
```
**Errors:** `422` invalid body, `429` daily budget exceeded.

## POST /chat/stream
Same request, but the response is `text/event-stream`:

| Event | Data |
|---|---|
| `sources` | list of retrieved chunks |
| `token` | `{"text": "..."}`, one per generated piece |
| `final` | `{"answer", "request_id", "hallucination", "usage"}` |
| `error` | `{"message": "..."}` if generation fails mid-stream |

**JavaScript client**
```js
const res = await fetch("/chat/stream", {method: "POST",
  headers: {"Content-Type": "application/json"},
  body: JSON.stringify({question: "express shipping cost"})});
const reader = res.body.getReader(), dec = new TextDecoder();
while (true) {
  const {done, value} = await reader.read();
  if (done) break;
  console.log(dec.decode(value));   // parse "event:" / "data:" lines
}
```

## GET /metrics
Aggregate usage: request count, input/output tokens, total and average cost, average latency, flagged responses, average groundedness, last 14 days, `today_cost_usd`, `daily_budget_usd`, `budget_exceeded`.

## GET /health
`{"status": "ok", "chunks_indexed": 3, "model": "...", "mock_mode": false}`

## POST /reindex
Reloads `.md`/`.txt` files from `DOCS_DIR`. Returns `{"chunks_indexed": N}`.

## Configuration (environment variables)
| Variable | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | none | API key. If unset, mock mode is used |
| `CLAUDE_MODEL` | `claude-sonnet-5-5` | Model name |
| `MOCK_LLM` | `0` | `1` forces mock mode |
| `DOCS_DIR` | `data/docs` | Knowledge base folder |
| `TOP_K` | `4` | Chunks retrieved per question |
| `DAILY_BUDGET_USD` | `0` | Reject requests with 429 once today's spend reaches this. 0 disables |
| `GROUNDING_THRESHOLD` | `0.25` | Minimum similarity for a sentence to count as supported |
| `USAGE_DB` | `usage.db` | SQLite file for usage logs |
