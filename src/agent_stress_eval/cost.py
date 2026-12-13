"""Deterministic cost estimate for offline runs.

Providers that return token usage should pass those counts through instead.
When they do not, each agent turn is priced as:

- input tokens = characters of transcript so far / 4
- output tokens = characters of the assistant text, tool arguments, and tool
  results / 4
- rates = $0.15 / 1M input tokens and $0.60 / 1M output tokens

The rates are a stable stand-in for a small tool-calling model, not an invoice.
Because the formula does not use the wall clock, the same transcript always
yields the same cost in CI.
"""

from __future__ import annotations

import json
from typing import Any

INPUT_USD_PER_MILLION = 0.15
OUTPUT_USD_PER_MILLION = 0.60


def estimate_cost_usd(input_chars: int, output_chars: int) -> float:
    input_tokens = input_chars / 4.0
    output_tokens = output_chars / 4.0
    return (input_tokens * INPUT_USD_PER_MILLION + output_tokens * OUTPUT_USD_PER_MILLION) / 1_000_000


def transcript_cost_usd(transcript: list[dict[str, Any]]) -> float:
    seen_chars = 0
    total = 0.0
    for turn in transcript:
        text = str(turn.get("text") or "")
        if turn.get("role") == "user":
            seen_chars += len(text)
            continue
        output = text
        for call in turn.get("tool_calls") or []:
            output += json.dumps(call.get("args") or {}, sort_keys=True)
            output += json.dumps(call.get("result"), sort_keys=True, default=str)
        total += estimate_cost_usd(seen_chars, len(output))
        seen_chars += len(text)
    return total
