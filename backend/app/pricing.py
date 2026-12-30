"""Estimated cost per request, from the token usage the API reports.

Prices are USD per million tokens: Gemini API paid tier, from January 1, 2027.
On the free tier you pay nothing, so treat these as "what it would cost".
Check https://ai.google.dev/gemini-api/docs/pricing before relying on them.
"""

from __future__ import annotations

# model: (input, output, cache_write, cache_read)
PRICES: dict[str, tuple[float, float, float, float]] = {
    "gemini-3.8-flash": (1.50, 7.50, 0.0, 0.15),
    "gemini-3.5-flash-lite": (0.30, 2.50, 0.0, 0.03),
}


def estimate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_write_tokens: int = 0,
    cache_read_tokens: int = 0,
) -> float:
    price = PRICES.get(model)
    if price is None:
        # Unknown model (e.g. a newer one): fall back to the default model's price.
        price = PRICES["gemini-3.8-flash"]
    p_in, p_out, p_cw, p_cr = price
    cost = (
        input_tokens * p_in
        + output_tokens * p_out
        + cache_write_tokens * p_cw
        + cache_read_tokens * p_cr
    ) / 1_000_000
    return round(cost, 6)
