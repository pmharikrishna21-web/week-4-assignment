# Architecture

```
client -> FastAPI (/chat, /chat/stream)
            |-- budget guard (429 if daily cap hit)
            |-- Retriever: TF-IDF top-k chunks from data/docs
            |-- LLM (async streaming) -> tokens streamed to client as SSE
            |-- Hallucination checker: answer sentences vs retrieved chunks
            `-- UsageTracker: tokens, cost, latency, groundedness -> SQLite -> /metrics
```

## Request lifecycle
1. Check today's spend against `DAILY_BUDGET_USD`.
2. Retrieve the top-k chunks for the question.
3. Prompt the model with the context and an instruction to answer only from it.
4. Stream tokens to the client. Token counts come from the provider's final message.
5. After the stream ends, split the answer into sentences and compare each to the retrieved chunks.
6. Log usage and cost, and emit the `final` event with the hallucination report.

## Hallucination detection
Each sentence is **supported** if its TF-IDF cosine similarity to the best chunk is at least `GROUNDING_THRESHOLD` and every number it contains also appears in that chunk. `groundedness` is the fraction of supported sentences, and a response is `flagged` below 0.7.

Known gaps: negation and paraphrase-level contradictions. To harden it, send only the flagged claims plus their best source to an LLM or NLI model and ask "does the source support this claim?", then merge the verdicts.

## Cost monitoring
Cost = (input tokens x input price + output tokens x output price) / 1,000,000, with prices from `pricing.json`. Every request is stored in the `usage` table (day, model, tokens, cost, latency, groundedness, flagged), and `/metrics` aggregates it.

## Production hardening checklist
- Replace TF-IDF with embeddings plus a vector store
- Add authentication and rate limiting
- Move SQLite to Postgres if you run multiple workers
- Add structured logging and Prometheus export
