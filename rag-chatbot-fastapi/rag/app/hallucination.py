"""Hallucination detection by cross-referencing an answer with its source chunks.

Method (no extra model needed):
1. Split the answer into sentences (claims).
2. For each claim, find the most similar source chunk (TF-IDF cosine similarity).
3. A claim is SUPPORTED when similarity >= threshold AND every number in the claim appears in that source.
4. groundedness = supported claims / total claims. Unsupported claims are returned for review.

Limitations: lexical similarity can't catch subtle contradictions (e.g. negation). For higher precision,
add an LLM or NLI judge on top of the claims flagged here."""
import re
from dataclasses import dataclass, asdict

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_SENT = re.compile(r"(?<=[.!?])\s+|\n+")
_NUM = re.compile(r"\d+(?:[.,]\d+)?")


@dataclass
class ClaimResult:
    claim: str
    supported: bool
    similarity: float
    best_source: str | None
    reason: str


def split_claims(answer: str) -> list[str]:
    return [s.strip(" -*#\t") for s in _SENT.split(answer) if len(s.split()) >= 4]


def check_answer(answer: str, sources: list[dict], threshold: float = 0.25) -> dict:
    """sources: [{"source": filename, "text": chunk_text}, ...]"""
    claims = split_claims(answer)
    if not claims:
        return {"groundedness": 1.0, "flagged": False, "claims": [], "unsupported": []}
    if not sources:
        results = [ClaimResult(c, False, 0.0, None, "no source documents retrieved") for c in claims]
    else:
        texts = [s["text"] for s in sources]
        vec = TfidfVectorizer(stop_words="english").fit(texts + claims)
        sim = cosine_similarity(vec.transform(claims), vec.transform(texts))
        results = []
        for i, claim in enumerate(claims):
            j = int(sim[i].argmax())
            score = float(sim[i][j])
            missing = [n for n in _NUM.findall(claim) if n not in texts[j]]
            if score < threshold:
                ok, why = False, f"low similarity to sources ({score:.2f} < {threshold})"
            elif missing:
                ok, why = False, f"numbers not found in source: {', '.join(missing)}"
            else:
                ok, why = True, "supported"
            results.append(ClaimResult(claim, ok, round(score, 3), sources[j]["source"], why))
    supported = sum(r.supported for r in results)
    score = supported / len(results)
    return {
        "groundedness": round(score, 3),
        "flagged": score < 0.7,
        "claims": [asdict(r) for r in results],
        "unsupported": [r.claim for r in results if not r.supported],
    }
