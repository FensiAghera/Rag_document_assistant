"""Follow-up questions: history is sent to Gemini, and the search query is rewritten."""

import json

import httpx2 as httpx

from app import llm, main
from app.retrieval import Hit
from tests import fake_gemini as fake

HISTORY = [{"question": "How much is the home office stipend?",
            "answer": "New employees get a one-time $1,000 stipend."}]


def test_rewrite_resolves_follow_up(monkeypatch):
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.read())
        return httpx.Response(200, json=fake.message("Does the home office stipend apply to contractors?\n"))

    monkeypatch.setattr(llm, "get_client", lambda: fake.client(handler))
    r = llm.rewrite_question("what about contractors?", HISTORY)
    assert r["query"] == "Does the home office stipend apply to contractors?"
    assert (r["input_tokens"], r["output_tokens"]) == (150, 20)
    prompt = seen["body"]["contents"][0]["parts"][0]["text"]
    assert "home office stipend" in prompt and "what about contractors?" in prompt
    assert seen["body"]["generationConfig"]["thinkingConfig"] == {"thinking_level": "LOW"}


def test_rewrite_falls_back_to_join_on_refusal_or_empty(monkeypatch):
    for msg in (fake.message("", "SAFETY"), fake.message("")):
        monkeypatch.setattr(llm, "get_client",
                            lambda m=msg: fake.client(lambda req: httpx.Response(200, json=m)))
        r = llm.rewrite_question("what about contractors?", HISTORY)
        assert r["query"] == "How much is the home office stipend? what about contractors?"


def test_recent_history_keeps_last_turns_and_trims():
    turns = [{"question": f"q{i}", "answer": "a" * 5000} for i in range(10)] + [{"question": "x", "answer": ""}]
    kept = llm.recent_history(turns)
    assert [t["question"] for t in kept] == ["q6", "q7", "q8", "q9"]
    assert all(len(t["answer"]) == llm.MAX_HISTORY_ANSWER_CHARS for t in kept)


def test_stream_answer_sends_history_before_sources(monkeypatch):
    seen = {}
    body = fake.sse(["Contractors are not covered [1]."])

    def handler(request):
        seen["body"] = json.loads(request.read())
        return fake.stream_response(body)

    monkeypatch.setattr(llm, "get_client", lambda: fake.client(handler))
    hit = Hit(1, "e.md", "Handbook", "markdown", None, None, "Stipend", "text", 0.8)
    list(llm.stream_answer("what about contractors?", [hit], HISTORY))
    contents = seen["body"]["contents"]
    assert [m["role"] for m in contents] == ["user", "model", "user"]
    assert contents[1]["parts"][0]["text"] == HISTORY[0]["answer"]
    assert '<source n="1"' in contents[2]["parts"][0]["text"]


# -- Endpoint flow (search, Gemini and the query log stubbed) ----------------

def _events(gen) -> list[dict]:
    return [json.loads(chunk[len("data: "):]) for chunk in gen]


def _stub(monkeypatch, rewrite):
    calls = {}
    monkeypatch.setattr(main, "rewrite_question", rewrite)
    monkeypatch.setattr(main, "search", lambda q: (calls.setdefault("query", q), ([], 5))[1])
    monkeypatch.setattr(main, "_log_query", lambda **row: calls.setdefault("log", row))
    return calls


def test_follow_up_searches_with_rewritten_query_and_counts_its_cost(monkeypatch):
    calls = _stub(monkeypatch, lambda q, h: {"query": "stipend for contractors", "model": "gemini-3.8-flash",
                                            "input_tokens": 1000, "output_tokens": 50})
    events = _events(main._ask_stream("what about contractors?", HISTORY))
    assert events[0] == {"type": "rewrite", "query": "stipend for contractors"}
    assert calls["query"] == "stipend for contractors"
    done = events[-1]
    assert done["status"] == "not_found" and done["cost_usd"] == round((1000 * 1.5 + 50 * 7.5) / 1e6, 6)
    assert calls["log"]["question"] == "what about contractors?"


def test_rewrite_api_error_does_not_fail_the_request(monkeypatch):
    def broken(q, h):
        raise httpx.ConnectError("offline")

    calls = _stub(monkeypatch, broken)
    events = _events(main._ask_stream("what about contractors?", HISTORY))
    assert calls["query"] == "How much is the home office stipend? what about contractors?"
    assert events[-1]["type"] == "done"


def test_no_history_means_no_rewrite(monkeypatch):
    def never(q, h):
        raise AssertionError("rewrite should not run without history")

    calls = _stub(monkeypatch, never)
    events = _events(main._ask_stream("How much is the stipend?"))
    assert calls["query"] == "How much is the stipend?"
    assert all(e["type"] != "rewrite" for e in events)
