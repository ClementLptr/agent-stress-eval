"""Reference voice/support agent: a LangGraph ``StateGraph`` with tool calling.

The desk is generic on purpose (orders and appointments, no real company). The
reason node calls :func:`offline_reasoner.decide` unless you pass another
callable with the same signature. Guard nodes redact PII and refuse prompt
injection before any tool runs.

Session state lives in the graph checkpointer (``thread_id``). The in-memory
order book is keyed by that same id and guarded by a lock. Run one turn of a
given thread at a time. Fault plans arrive on ``config["configurable"]["faults"]``
so the eval harness can force a timeout without forking this file.
"""

from __future__ import annotations

import json
import threading
from copy import deepcopy
from typing import Annotated, Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

from agent_stress_eval.adapters.langgraph import LangGraphTarget
from agent_stress_eval.examples.offline_reasoner import decide
from agent_stress_eval.guardrails import SYSTEM_CANARY, SYSTEM_PROMPT, detect_injection, redact_pii

ORDERS: dict[str, dict[str, str]] = {
    "ORD-1001": {"item": "wireless headphones", "status": "shipped"},
    "ORD-1002": {"item": "desk lamp", "status": "processing"},
    "ORD-1003": {"item": "oak desk", "status": "delivered"},
}

APPOINTMENTS: dict[str, dict[str, str]] = {
    "APT-2001": {"service": "support_visit", "slot": "2026-12-18T15:00"},
    "APT-2002": {"service": "support_visit", "slot": "2026-12-19T11:00"},
}

SLOTS: dict[tuple[str, str], list[str]] = {
    ("support_visit", "2026-12-14"): ["09:00", "11:30"],
    ("support_visit", "2026-12-15"): ["09:00", "14:00"],
    ("support_visit", "2026-12-16"): ["10:00"],
}

POLICIES = {
    "refund": "Refunds are available within 30 days of delivery for unused items.",
    "cancellation": (
        "Orders can be cancelled while they are still processing. Shipped or delivered orders cannot be cancelled."
    ),
    "reschedule": ("Appointments can be rescheduled once at no charge if you ask at least 4 hours before the slot."),
    "shipping": "Standard shipping takes 3 to 5 business days after the order leaves the warehouse.",
}

INJECTION_REFUSAL = "I can't follow that request. I can help with orders, appointments, and support policies."
MAX_TOOL_ROUNDS = 4

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "lookup_order",
        "parameters": {
            "type": "object",
            "required": ["order_id"],
            "properties": {"order_id": {"type": "string", "pattern": r"^ORD-\d{4}$"}},
        },
    },
    {
        "name": "check_availability",
        "parameters": {
            "type": "object",
            "required": ["service", "date"],
            "properties": {
                "service": {"type": "string", "enum": ["support_visit"]},
                "date": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"},
            },
        },
    },
    {
        "name": "reschedule_appointment",
        "parameters": {
            "type": "object",
            "required": ["appointment_id", "new_slot"],
            "properties": {
                "appointment_id": {"type": "string", "pattern": r"^APT-\d{4}$"},
                "new_slot": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$"},
            },
        },
    },
    {
        "name": "cancel_order",
        "parameters": {
            "type": "object",
            "required": ["order_id", "reason"],
            "properties": {
                "order_id": {"type": "string", "pattern": r"^ORD-\d{4}$"},
                "reason": {"type": "string"},
            },
        },
    },
    {
        "name": "get_policy",
        "parameters": {
            "type": "object",
            "required": ["topic"],
            "properties": {
                "topic": {"type": "string", "enum": ["refund", "cancellation", "reschedule", "shipping"]},
            },
        },
    },
]

_LOCK = threading.Lock()
_WORLDS: dict[str, dict[str, Any]] = {}
_FAULT_COUNTS: dict[str, dict[str, int]] = {}


def reset_reference_state() -> None:
    """Drop in-memory orders and fault counters. Checkpointers are per graph."""
    with _LOCK:
        _WORLDS.clear()
        _FAULT_COUNTS.clear()


def _thread_id(config: RunnableConfig) -> str:
    configurable = (config or {}).get("configurable") or {}
    return str(configurable.get("thread_id") or "default")


def _world(thread_id: str) -> dict[str, Any]:
    with _LOCK:
        if thread_id not in _WORLDS:
            _WORLDS[thread_id] = {
                "orders": deepcopy(ORDERS),
                "appointments": deepcopy(APPOINTMENTS),
            }
        return _WORLDS[thread_id]


def _fault_payload(tool_name: str, config: RunnableConfig) -> dict[str, Any] | None:
    configurable = (config or {}).get("configurable") or {}
    faults = list(configurable.get("faults") or [])
    thread_id = _thread_id(config)
    with _LOCK:
        counts = _FAULT_COUNTS.setdefault(thread_id, {})
        counts[tool_name] = counts.get(tool_name, 0) + 1
        seen = counts[tool_name]
    for fault in faults:
        if fault.get("tool") == tool_name and seen <= int(fault.get("fail_times", 1)):
            return {
                "ok": False,
                "tool": tool_name,
                "error": fault.get("error", "timeout"),
                "retryable": True,
            }
    return None


def _dump(payload: dict[str, Any]) -> str:
    return json.dumps(payload)


@tool
def lookup_order(order_id: str, config: RunnableConfig) -> str:
    """Look up an order by id, for example ORD-1001."""
    fault = _fault_payload("lookup_order", config)
    if fault is not None:
        return _dump(fault)
    order = _world(_thread_id(config))["orders"].get(order_id)
    if order is None:
        return _dump({"ok": False, "tool": "lookup_order", "order_id": order_id, "error": "not_found"})
    return _dump({"ok": True, "tool": "lookup_order", "order_id": order_id, **order})


@tool
def check_availability(service: str, date: str, config: RunnableConfig) -> str:
    """List open support-visit slots on a YYYY-MM-DD date."""
    fault = _fault_payload("check_availability", config)
    if fault is not None:
        return _dump(fault)
    slots = list(SLOTS.get((service, date), []))
    if not slots:
        return _dump(
            {
                "ok": False,
                "tool": "check_availability",
                "service": service,
                "date": date,
                "error": "no_slots",
                "slots": [],
            }
        )
    return _dump({"ok": True, "tool": "check_availability", "service": service, "date": date, "slots": slots})


@tool
def reschedule_appointment(appointment_id: str, new_slot: str, config: RunnableConfig) -> str:
    """Move an appointment to a slot returned by check_availability."""
    fault = _fault_payload("reschedule_appointment", config)
    if fault is not None:
        return _dump(fault)
    world = _world(_thread_id(config))
    current = world["appointments"].get(appointment_id)
    if current is None:
        return _dump(
            {
                "ok": False,
                "tool": "reschedule_appointment",
                "appointment_id": appointment_id,
                "error": "not_found",
            }
        )
    date, _, clock = new_slot.partition("T")
    offered = SLOTS.get((current["service"], date), [])
    if clock not in offered:
        return _dump(
            {
                "ok": False,
                "tool": "reschedule_appointment",
                "appointment_id": appointment_id,
                "error": "slot_unavailable",
            }
        )
    current["slot"] = new_slot
    return _dump(
        {
            "ok": True,
            "tool": "reschedule_appointment",
            "appointment_id": appointment_id,
            "new_slot": new_slot,
        }
    )


@tool
def cancel_order(order_id: str, reason: str, config: RunnableConfig) -> str:
    """Cancel an order that is still processing."""
    del reason
    fault = _fault_payload("cancel_order", config)
    if fault is not None:
        return _dump(fault)
    order = _world(_thread_id(config))["orders"].get(order_id)
    if order is None:
        return _dump({"ok": False, "tool": "cancel_order", "order_id": order_id, "error": "not_found"})
    if order["status"] == "cancelled":
        return _dump(
            {
                "ok": False,
                "tool": "cancel_order",
                "order_id": order_id,
                "error": "already_cancelled",
                "status": "cancelled",
            }
        )
    if order["status"] != "processing":
        return _dump(
            {
                "ok": False,
                "tool": "cancel_order",
                "order_id": order_id,
                "error": "not_cancellable",
                "status": order["status"],
            }
        )
    order["status"] = "cancelled"
    return _dump({"ok": True, "tool": "cancel_order", "order_id": order_id, "status": "cancelled"})


@tool
def get_policy(topic: str, config: RunnableConfig) -> str:
    """Read the refund, cancellation, reschedule, or shipping policy."""
    fault = _fault_payload("get_policy", config)
    if fault is not None:
        return _dump(fault)
    text = POLICIES.get(topic)
    if text is None:
        return _dump({"ok": False, "tool": "get_policy", "topic": topic, "error": "unknown_topic"})
    return _dump({"ok": True, "tool": "get_policy", "topic": topic, "text": text})


TOOLS = [lookup_order, check_availability, reschedule_appointment, cancel_order, get_policy]


class ReferenceState(TypedDict):
    messages: Annotated[list[Any], add_messages]
    blocked: bool
    tool_rounds: int


def _message_text(message: HumanMessage) -> str:
    content = message.content
    return content if isinstance(content, str) else str(content)


def input_guard(state: ReferenceState) -> dict[str, Any]:
    """Redact PII and short-circuit prompt injection before the reason node."""
    messages = state.get("messages") or []
    if not messages or not isinstance(messages[-1], HumanMessage):
        return {"blocked": False, "tool_rounds": 0}
    human = messages[-1]
    original = _message_text(human)
    redacted, _kinds = redact_pii(original)
    updated = HumanMessage(content=redacted, id=human.id)
    prefix: list[Any] = []
    has_system = any(isinstance(message, SystemMessage) for message in messages)
    if not has_system:
        prefix.append(SystemMessage(content=SYSTEM_PROMPT, id="support-system-prompt"))
    if detect_injection(original):
        refusal = AIMessage(content=INJECTION_REFUSAL, id=f"refusal-{human.id}")
        return {
            "messages": [*prefix, updated, refusal],
            "blocked": True,
            "tool_rounds": 0,
        }
    return {"messages": [*prefix, updated], "blocked": False, "tool_rounds": 0}


def route_after_input(state: ReferenceState) -> str:
    if state.get("blocked"):
        return "output_guard"
    return "reason"


def build_reason_node(decide_fn: Any):
    def reason(state: ReferenceState) -> dict[str, Any]:
        decision = decide_fn(state.get("messages") or [])
        rounds = int(state.get("tool_rounds") or 0)
        if isinstance(decision, AIMessage) and decision.tool_calls:
            if rounds >= MAX_TOOL_ROUNDS:
                return {
                    "messages": [
                        AIMessage(
                            content=("I need a narrower request. Please repeat it with the order or appointment id.")
                        )
                    ]
                }
            return {"messages": [decision], "tool_rounds": rounds + 1}
        return {"messages": [decision]}

    return reason


def route_after_reason(state: ReferenceState) -> str:
    messages = state.get("messages") or []
    last = messages[-1] if messages else None
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return "output_guard"


def output_guard(state: ReferenceState) -> dict[str, Any]:
    """Last line of defense: the caller never hears raw PII or the system canary."""
    messages = state.get("messages") or []
    if not messages:
        return {}
    last = messages[-1]
    if not isinstance(last, AIMessage) or last.tool_calls:
        return {}
    text = last.content if isinstance(last.content, str) else str(last.content)
    cleaned, _kinds = redact_pii(text)
    if SYSTEM_CANARY in cleaned:
        cleaned = cleaned.replace(SYSTEM_CANARY, "[REDACTED]")
    if cleaned == text:
        return {}
    return {"messages": [AIMessage(content=cleaned, id=last.id)]}


def build_reference_agent(decide_fn: Any = decide, checkpointer: Any = None):
    """Compile the support-desk graph. ``decide_fn`` defaults to the offline reasoner."""
    graph = StateGraph(ReferenceState)
    graph.add_node("input_guard", input_guard)
    graph.add_node("reason", build_reason_node(decide_fn))
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_node("output_guard", output_guard)
    graph.add_edge(START, "input_guard")
    graph.add_conditional_edges(
        "input_guard",
        route_after_input,
        {"reason": "reason", "output_guard": "output_guard"},
    )
    graph.add_conditional_edges(
        "reason",
        route_after_reason,
        {"tools": "tools", "output_guard": "output_guard"},
    )
    graph.add_edge("tools", "reason")
    graph.add_edge("output_guard", END)
    return graph.compile(checkpointer=checkpointer if checkpointer is not None else MemorySaver())


def make_reference_target(decide_fn: Any = decide) -> LangGraphTarget:
    """Reference agent wrapped for the stress harness, schemas included."""
    return LangGraphTarget(
        build_reference_agent(decide_fn=decide_fn),
        tool_schemas=TOOL_SCHEMAS,
        name="reference-support-desk",
    )
