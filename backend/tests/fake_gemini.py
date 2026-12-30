"""A real Gemini SDK client whose HTTP calls are answered by a test handler.

No network access or API key needed; the SDK's own request building and stream
parsing still run.
"""

from __future__ import annotations

import json

import httpx2 as httpx
from google import genai
from google.genai import types


def client(handler) -> genai.Client:
    return genai.Client(api_key="test", http_options=types.HttpOptions(
        httpx_client=httpx.Client(transport=httpx.MockTransport(handler))))


def message(text: str, finish: str | None = "STOP", prompt=150, output=20, thoughts=0) -> dict:
    candidate: dict = {"index": 0, "content": {"role": "model", "parts": [{"text": text}] if text else []}}
    if finish:
        candidate["finishReason"] = finish
    return {"candidates": [candidate], "modelVersion": "gemini-3.8-flash",
            "usageMetadata": {"promptTokenCount": prompt, "candidatesTokenCount": output,
                              "thoughtsTokenCount": thoughts}}


def sse(chunks: list[str], finish: str | None = "STOP", **usage) -> bytes:
    """A streamed response; the finish reason is on the last chunk."""
    msgs = [message(c, finish if i == len(chunks) - 1 else None, **usage) for i, c in enumerate(chunks)]
    return "".join(f"data: {json.dumps(m)}\n\n" for m in msgs).encode()


def stream_response(body: bytes) -> httpx.Response:
    return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})
