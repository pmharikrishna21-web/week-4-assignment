import json
import pytest

from app.hallucination import check_answer
from app.monitoring import UsageTracker
from app.rag import Retriever, chunk_text


def test_chunking_overlap():
    chunks = chunk_text(" ".join(str(i) for i in range(300)), size=100, overlap=20)
    assert len(chunks) >= 3 and chunks[0].split()[-20:] == chunks[1].split()[:20]


def test_retrieval_finds_right_doc():
    r = Retriever("data/docs")
    assert r.search("how long do refunds take", 1)[0].source == "refund_policy.md"
    assert r.search("express shipping cost", 1)[0].source == "shipping.md"


SRC = [{"source": "refund_policy.md",
        "text": "Customers can request a full refund within 30 days of purchase. Refunds are issued within 5 business days."}]


def test_grounded_answer_passes():
    rep = check_answer("Customers can request a full refund within 30 days of purchase.", SRC)
    assert rep["groundedness"] == 1.0 and not rep["flagged"]


def test_wrong_number_is_flagged():
    rep = check_answer("Customers can request a full refund within 90 days of purchase.", SRC)
    assert rep["flagged"] and "90" in rep["claims"][0]["reason"]


def test_invented_claim_is_flagged():
    rep = check_answer("Our headquarters is located in a large building in Paris, France.", SRC)
    assert rep["flagged"] and rep["unsupported"]


def test_no_sources_flags_everything():
    assert check_answer("Refunds are available within thirty days.", [])["flagged"]


def test_cost_tracking(tmp_path):
    pricing = tmp_path / "p.json"
    pricing.write_text(json.dumps({"default": {"input": 1.0, "output": 2.0}}))
    t = UsageTracker(str(tmp_path / "u.db"), str(pricing))
    cost = t.record("r1", "any-model", 1_000_000, 500_000, 120.0, 0.9, False)
    assert cost == pytest.approx(2.0)
    t.record("r2", "any-model", 0, 0, 80.0, 0.4, True)
    s = t.summary()
    assert s["requests"] == 2 and s["flagged_responses"] == 1
    assert s["total_cost_usd"] == pytest.approx(2.0) and t.today_cost() == pytest.approx(2.0)
