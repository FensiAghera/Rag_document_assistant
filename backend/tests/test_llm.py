"""Run stream_answer against the real SDK, with HTTP mocked."""

import json

import httpx2 as httpx
import pytest

from app import llm, main
from app.retrieval import Hit
from tests import fake_gemini as fake


def _hit(i: int, doc: str, page: int | None = None, section: str | None = None) -> Hit:
    return Hit(chunk_id=i, document=doc, title=doc, source_type="pdf" if page else "markdown",
               page_start=page, page_end=page, section=section, content=f"chunk {i}",
               similarity=0.8)


HITS = [_hit(1, "a.pdf", page=3), _hit(2, "b.md", section="Intro")]


def _parse(chunks: list[str]) -> list[tuple[str, list[int]]]:
    """Feed chunks through the parser; return (block text, cited sources) pairs."""
    p = llm.CitationParser(HITS)
    blocks: list[tuple[str, list[int]]] = []
    events = [e for c in chunks for e in p.feed(c)] + list(p.feed("", last=True))
    for e in events:
        if e["type"] == "block":
            blocks.append(("", []))
        elif e["type"] == "delta":
            blocks[-1] = (blocks[-1][0] + e["text"], blocks[-1][1])
        else:
            blocks[-1][1].append(e["source"])
    return blocks


def test_stream_answer_maps_citations_and_usage(monkeypatch):
    seen = {}

    def handler(request):
        seen["body"], seen["url"] = json.loads(request.read()), str(request.url)
        return fake.stream_response(fake.sse(
            ["Use Argon2id [", "2]. Also salt every", " password [1][2]."], prompt=1800, output=100, thoughts=20))

    monkeypatch.setattr(llm, "get_client", lambda: fake.client(handler))
    events = list(llm.stream_answer("How do I store passwords?", HITS))
    final = events[-1]
    assert final["type"] == "final" and final["stop_reason"] == "stop"
    assert final["answer"] == "Use Argon2id. Also salt every password."
    assert final["input_tokens"] == 1800 and final["output_tokens"] == 120  # thinking included
    cites = [e for e in events if e["type"] == "citation"]
    assert [e["source"] for e in cites] == [1, 0, 1]
    assert cites[0]["cited_text"] == "chunk 2"

    prompt = seen["body"]["contents"][-1]["parts"][0]["text"]
    assert '<source n="1" title="a.pdf, p. 3">' in prompt and "How do I store passwords?" in prompt
    assert "streamGenerateContent" in seen["url"]


ANSWER = "Hash it [1, 2]. Salt it [2] [1] too.\n- See [the docs] and a[0]."


@pytest.mark.parametrize("size", [1, 2, 3, 5, 100])
def test_citations_survive_any_chunk_boundary(size):
    chunks = [ANSWER[i:i + size] for i in range(0, len(ANSWER), size)]
    assert _parse(chunks) == [
        ("Hash it", [0, 1]), (". Salt it", [1, 0]), (" too.\n- See [the docs] and a.", [])]


def test_citation_of_a_source_that_was_not_sent_is_dropped():
    assert _parse(["True [9]. Real [1]"]) == [("True. Real", [0])]


def test_blocked_answer_is_a_refusal(monkeypatch):
    monkeypatch.setattr(llm, "get_client", lambda: fake.client(
        lambda r: fake.stream_response(fake.sse([""], finish="SAFETY"))))
    assert list(llm.stream_answer("q", HITS))[-1]["stop_reason"] == "refusal"


@pytest.mark.parametrize("code,message,expected", [
    (429, "Quota exceeded", "rate limit"),
    (400, "API key not valid. Please pass a valid API key.", "rejected the API key"),
])
def test_api_errors_are_readable(monkeypatch, code, message, expected):
    monkeypatch.setattr(llm, "get_client", lambda: fake.client(
        lambda r: httpx.Response(code, json={"error": {"code": code, "message": message, "status": "X"}})))
    monkeypatch.setattr(main, "search", lambda q: (HITS, 5))
    monkeypatch.setattr(main, "_log_query", lambda **row: None)
    last = json.loads(list(main._ask_stream("q"))[-1][len("data: "):])
    assert last["type"] == "error" and expected in last["message"]


def test_missing_key_is_explained(monkeypatch):
    llm.get_client.cache_clear()
    monkeypatch.setattr(llm.get_settings(), "gemini_api_key", None)
    with pytest.raises(llm.MissingKeyError, match="GEMINI_API_KEY"):
        llm.get_client()


def test_cost_estimate():
    from app.pricing import estimate_cost

    assert estimate_cost("gemini-3.8-flash", 1_000_000, 0) == 1.5
    assert estimate_cost("gemini-3.8-flash", 2000, 300) == round((2000 * 1.5 + 300 * 7.5) / 1e6, 6)
