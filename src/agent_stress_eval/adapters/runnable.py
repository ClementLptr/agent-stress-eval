"""Wrap a LangChain runnable. The runnable is invoked with ``{"text", "session_id"}``."""

from __future__ import annotations

import time
from typing import Any

from agent_stress_eval.models import AgentTurn, ToolCallRecord


class RunnableTarget:
    name = "runnable"

    def __init__(self, runnable: Any, *, name: str | None = None) -> None:
        self.runnable = runnable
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
        result = self.runnable.invoke({"text": user_text, "session_id": session_id})
        total_ms = (time.perf_counter() - started) * 1000
        if isinstance(result, str):
            return AgentTurn(text=result, latency_ms=total_ms, ttft_ms=total_ms)
        text = str(result.get("text", ""))
        calls = [ToolCallRecord.model_validate(item) for item in result.get("tool_calls", [])]
        ttft = float(result.get("ttft_ms", total_ms))
        return AgentTurn(text=text, tool_calls=calls, latency_ms=total_ms, ttft_ms=ttft)
