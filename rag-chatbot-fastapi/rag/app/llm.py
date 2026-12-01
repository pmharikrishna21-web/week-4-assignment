"""LLM wrapper with streaming. Yields ('text', str) chunks, then ('usage', (input_tokens, output_tokens)).
MOCK mode builds an answer from retrieved text so the full pipeline runs without an API key."""
import re
from typing import AsyncIterator

from .config import Settings

SYSTEM = (
    "You are a helpful assistant. Answer ONLY using the provided context. "
    "If the context does not contain the answer, say you don't know. Be concise."
)


def build_prompt(question: str, chunks) -> str:
    ctx = "\n\n".join(f"[{c.source}]\n{c.text}" for c in chunks) or "(no context found)"
    return f"Context:\n{ctx}\n\nQuestion: {question}"


def _approx_tokens(text: str) -> int:
    return max(1, int(len(text.split()) * 1.3))


class LLM:
    def __init__(self, settings: Settings):
        self.s = settings
        self.model = "mock" if settings.mock_llm else settings.model
        self._client = None
        if not settings.mock_llm:
            import anthropic
            self._client = anthropic.AsyncAnthropic(api_key=settings.api_key)

    async def stream(self, question: str, chunks) -> AsyncIterator[tuple[str, object]]:
        prompt = build_prompt(question, chunks)
        if self._client is None:
            if chunks:
                sentences = re.split(r"(?<=[.!?])\s+", chunks[0].text)
                answer = " ".join(sentences[:2])
            else:
                answer = "I don't know based on the provided documents."
            for word in answer.split(" "):
                yield "text", word + " "
            yield "usage", (_approx_tokens(SYSTEM + prompt), _approx_tokens(answer))
            return
        async with self._client.messages.stream(
            model=self.model, max_tokens=800, system=SYSTEM,
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            async for text in stream.text_stream:
                yield "text", text
            final = await stream.get_final_message()
            yield "usage", (final.usage.input_tokens, final.usage.output_tokens)
