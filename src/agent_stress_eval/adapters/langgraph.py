"""Wrap a compiled LangGraph graph as a :class:`TargetAgent`."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent_stress_eval.models import AgentTurn, ToolCallRecord


def content_text(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return str(content)


def extract_turn_from_messages(messages: list[Any]) -> tuple[str, list[ToolCallRecord]]:
    """Read the assistant reply and tool calls that followed the latest human message."""
    last_human = -1
    for index, message in enumerate(messages):
        if isinstance(message, HumanMessage):
            last_human = index
    segment = messages[last_human + 1 :] if last_human >= 0 else messages
    results: dict[str, Any] = {}
    for message in segment:
        if isinstance(message, ToolMessage):
            raw = content_text(message)
            try:
                results[message.tool_call_id] = json.loads(raw)
            except json.JSONDecodeError:
                results[message.tool_call_id] = {"raw": raw}
    calls: list[ToolCallRecord] = []
    text = ""
    for message in segment:
        if not isinstance(message, AIMessage):
            continue
        if message.tool_calls:
            for call in message.tool_calls:
                call_id = str(call.get("id") or "")
                calls.append(
                    ToolCallRecord(
                        name=str(call.get("name")),
                        args=dict(call.get("args") or {}),
                        call_id=call_id,
                        result=results.get(call_id),
                    )
                )
        elif content_text(message):
            text = content_text(message)
    return text, calls


def _node_has_visible_text(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return False
    for message in messages:
        if isinstance(message, AIMessage) and content_text(message) and not message.tool_calls:
            return True
    return False


class LangGraphTarget:
    """Stream a compiled graph and record node names plus time-to-first-visible-text.

    The default mapping speaks the LangChain message protocol: each turn sends a
    ``HumanMessage`` and reads the last ``AIMessage``. Pass ``input_mapper`` and
    ``output_mapper`` for a graph with a different state shape.

    Fault plans are forwarded on ``config["configurable"]["faults"]``. Tools that
    accept a ``RunnableConfig`` can see them; other graphs ignore the extra key.
    """

    name = "langgraph"

    def __init__(
        self,
        graph: Any,
        *,
        tool_schemas: list[dict[str, Any]] | None = None,
        input_mapper: Callable[[str], dict[str, Any]] | None = None,
        output_mapper: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        name: str | None = None,
    ) -> None:
        self.graph = graph
        self._schemas = list(tool_schemas or [])
        self._input_mapper = input_mapper
        self._output_mapper = output_mapper
        if name is not None:
            self.name = name

    def tool_schemas(self) -> list[dict[str, Any]]:
        return list(self._schemas)

    def turn(
        self,
        user_text: str,
        *,
        session_id: str,
        faults: list[dict[str, Any]] | None = None,
    ) -> AgentTurn:
        payload = (
            self._input_mapper(user_text)
            if self._input_mapper is not None
            else {
                "messages": [HumanMessage(content=user_text)],
                "blocked": False,
                "tool_rounds": 0,
            }
        )
        config = {
            "configurable": {
                "thread_id": session_id,
                "faults": list(faults or []),
            }
        }
        started = time.perf_counter()
        ttft_ms: float | None = None
        nodes: list[str] = []
        for update in self.graph.stream(payload, config, stream_mode="updates"):
            elapsed_ms = (time.perf_counter() - started) * 1000
            if not isinstance(update, dict):
                continue
            for node_name, node_payload in update.items():
                nodes.append(str(node_name))
                if ttft_ms is None and _node_has_visible_text(node_payload):
                    ttft_ms = elapsed_ms
        final = self.graph.get_state(config).values
        text, calls = self._read_output(final)
        total_ms = (time.perf_counter() - started) * 1000
        if ttft_ms is None:
            ttft_ms = total_ms
        return AgentTurn(
            text=text,
            tool_calls=calls,
            latency_ms=total_ms,
            ttft_ms=ttft_ms,
            graph_nodes=nodes,
        )

    def _read_output(self, state: dict[str, Any]) -> tuple[str, list[ToolCallRecord]]:
        if self._output_mapper is not None:
            mapped = self._output_mapper(state)
            calls = [ToolCallRecord.model_validate(item) for item in mapped.get("tool_calls", [])]
            return str(mapped.get("text", "")), calls
        messages = state.get("messages") or []
        return extract_turn_from_messages(list(messages))
