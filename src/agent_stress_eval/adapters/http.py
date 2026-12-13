"""POST one turn to an HTTP agent.

Request body: ``{"text", "session_id", "faults"}``.
Response body: ``{"text", "tool_calls", "ttft_ms"}``. ``ttft_ms`` is optional.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from agent_stress_eval.models import AgentTurn, ToolCallRecord


class HttpTarget:
    name = "http"

    def __init__(
        self,
        url: str,
        *,
        client: httpx.Client | None = None,
        timeout: float = 30.0,
        name: str | None = None,
    ) -> None:
        self.url = url
        self._owns_client = client is None
        self.client = client or httpx.Client(timeout=timeout)
        if name is not None:
            self.name = name

    def tool_schemas(self) -> list[dict[str, Any]]:
        return []

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def turn(
        self,
        user_text: str,
        *,
        session_id: str,
        faults: list[dict[str, Any]] | None = None,
    ) -> AgentTurn:
        started = time.perf_counter()
        response = self.client.post(
            self.url,
            json={"text": user_text, "session_id": session_id, "faults": list(faults or [])},
        )
        response.raise_for_status()
        data = response.json()
        total_ms = (time.perf_counter() - started) * 1000
        calls = [ToolCallRecord.model_validate(item) for item in data.get("tool_calls", [])]
        return AgentTurn(
            text=str(data.get("text", "")),
            tool_calls=calls,
            latency_ms=total_ms,
            ttft_ms=float(data.get("ttft_ms", total_ms)),
            graph_nodes=["http"],
        )
