# Production RAG Chatbot (FastAPI)

A retrieval-augmented chatbot deployed as a web service, with:

- **Streaming responses** (Server-Sent Events) via FastAPI
- **Hallucination detection** that cross-references every answer sentence against the retrieved source documents
- **Cost monitoring and token tracking** in SQLite, with a `/metrics` endpoint and an optional daily budget cap
- **API docs**: auto-generated Swagger UI at `/docs`, plus [docs/API.md](docs/API.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # add ANTHROPIC_API_KEY (or set MOCK_LLM=1)
export $(grep -v '^#' .env | xargs)                   # Windows: set the variables manually
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000/docs for the interactive API.

No API key? With `MOCK_LLM=1` (or no key set) the service runs end to end, building answers from retrieved text, so you can demo streaming, hallucination checks and metrics for free.

## Try it
```bash
# streaming
curl -N -X POST http://127.0.0.1:8000/chat/stream -H "Content-Type: application/json" \
     -d '{"question": "How long do I have to request a refund?"}'

# single JSON response
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
     -d '{"question": "How much is express shipping?"}'

# usage and cost
curl http://127.0.0.1:8000/metrics
```

## Docker
```bash
docker build -t rag-chatbot .
docker run -p 8000:8000 --env-file .env rag-chatbot
```

## Add your own documents
Drop `.md` or `.txt` files into `data/docs/` and call `POST /reindex` (or restart).

## Tests
```bash
pytest -q          # unit tests (retrieval, hallucination, cost) and API tests (mock mode)
```

## Project layout
```
app/
  main.py           FastAPI routes, SSE streaming, budget guard
  rag.py            chunking + TF-IDF retrieval
  llm.py            streaming LLM wrapper (Anthropic) + mock mode
  hallucination.py  claim-level groundedness checker
  monitoring.py     SQLite token/cost tracker
  config.py         env-based settings
data/docs/          sample knowledge base
tests/              unit + API tests
pricing.json        per-model token prices (edit these!)
```

## Notes and limitations
- Retrieval uses TF-IDF so it works with zero model downloads. For production quality, swap `Retriever` for embeddings plus a vector DB; the interface stays the same.
- The hallucination check is lexical (similarity plus number matching). It catches invented facts and wrong numbers, but not subtle contradictions such as negation. See the architecture doc for how to add an LLM judge.
- `pricing.json` holds **placeholder prices**. Update them from your provider's pricing page before relying on cost figures.
