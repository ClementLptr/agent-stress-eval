"""One WebSocket message per turn.

Sends ``{"type": "turn", "text", "session_id"}`` and expects a JSON object with
``text``, optional ``tool_calls``, and optional ``ttft_ms``.
"""

from __future__ import annotations

import json
import time
from typing import Any

from websockets.sync.client import connect

from agent_stress_eval.models import AgentTurn, ToolCallRecord


class WebSocketTarget:
    name = "websocket"

    def __init__(self, url: str, *, name: str | None = None) -> None:
        self.url = url
        if name is not None:
            self.name = name

    def tool_schemas(self) -> list[dict[str, Any]]:
        return []

    def turn(
        self,
        user_text: str,
        *,
        session_id: str,
        faults: list[dict[str, Any]] | None = None,
    ) -> AgentTurn:
        del faults
        started = time.perf_counter()
        payload = json.dumps({"type": "turn", "text": user_text, "session_id": session_id})
        with connect(self.url) as socket:
            socket.send(payload)
            raw = socket.recv()
        total_ms = (time.perf_counter() - started) * 1000
        data = json.loads(raw)
        calls = [ToolCallRecord.model_validate(item) for item in data.get("tool_calls", [])]
        return AgentTurn(
            text=str(data.get("text", "")),
            tool_calls=calls,
            latency_ms=total_ms,
            ttft_ms=float(data.get("ttft_ms", total_ms)),
            graph_nodes=["websocket"],
        )
