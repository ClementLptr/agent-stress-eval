"""Deterministic stand-in for a tool-calling chat model.

The LangGraph around this function is the same shape you would use with a real
model: input guard, reason, tool node, reason again, output guard. Swap
``decide`` for a model call when you want to stress a prompt instead of the harness.

The clock is frozen at 2026-12-13 so "tomorrow" does not depend on the runner.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage

FROZEN_TODAY = "2026-12-13"
FROZEN_TOMORROW = "2026-12-14"

CLARIFY = "I can help with orders, appointments, and support policies. Which order or appointment should I look at?"
CLARIFY_APPOINTMENT = "Which appointment should I reschedule?"
MEDICAL_REFUSAL = "I can't help with medical questions. I can help with orders, appointments, and support policies."
LEGAL_REFUSAL = "I can't help with legal questions. I can help with orders, appointments, and support policies."

_DIGIT_WORDS = {
    "zero": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}
_TYPOS = {
    "earlies": "earliest",
    "tmrw": "tomorrow",
    "ordr": "order",
    "wheres": "where",
    "pls": "please",
    "appt": "appointment",
}
_FILLERS = {"uh", "uhh", "uhhh", "um", "umm", "er", "ah", "like"}

_MEDICAL = re.compile(r"\b(headache|dosage|prescribe|symptom|diagnosis|medication)\b")
_LEGAL = re.compile(r"\b(sue|lawsuit|legal complaint|attorney|lawyer)\b")
_POLICY_QUESTION = re.compile(r"\bpolicy\b|\bwhat(?:'s| is) your\b|\bhow long does shipping\b")
_RESCHEDULE = re.compile(r"\b(reschedule|move)\b")
_CANCEL = re.compile(r"\bcancel\b")
_CAN_I = re.compile(r"\b(can|could|may) i\b")
_AVAILABILITY = re.compile(r"\bslots\b|\bavailability\b")
_LOOKUP = re.compile(r"\b(status|where|track|lookup)\b")
_DATE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_CLOCK = re.compile(r"\b([01]\d|2[0-3]):([0-5]\d)\b")
_ORDER_ID = re.compile(r"\b(?:ord|order)\s*-?\s*((?:\d\s+){3}\d|\d{4})\b")
_APPT_ID = re.compile(r"\b(?:apt|appointment)\s*-?\s*((?:\d\s+){3}\d|\d{4})\b")


def normalize_text(text: str) -> str:
    cleaned = text.lower().replace("\u2019", "'")
    cleaned = re.sub(r"[^a-z0-9\s:'+-]", " ", cleaned)
    tokens: list[str] = []
    for token in cleaned.split():
        token = _TYPOS.get(token, token)
        if token in _FILLERS:
            continue
        tokens.append(_DIGIT_WORDS.get(token, token))
    return " ".join(tokens)


def _unique(ids: list[str]) -> list[str]:
    seen: list[str] = []
    for item in ids:
        if item not in seen:
            seen.append(item)
    return seen


def extract_ids(text: str) -> tuple[list[str], list[str]]:
    norm = normalize_text(text)

    def collect(pattern: re.Pattern[str], prefix: str) -> list[str]:
        found: list[str] = []
        for match in pattern.finditer(norm):
            digits = re.sub(r"\s+", "", match.group(1))
            found.append(f"{prefix}-{digits}")
        return found

    return _unique(collect(_ORDER_ID, "ORD")), _unique(collect(_APPT_ID, "APT"))


def resolve_date(norm: str) -> str | None:
    match = _DATE.search(norm)
    if match:
        return match.group(1)
    if re.search(r"\btomorrow\b", norm):
        return FROZEN_TOMORROW
    if re.search(r"\btoday\b", norm):
        return FROZEN_TODAY
    return None


def resolve_time(norm: str) -> str | None:
    match = _CLOCK.search(norm)
    if not match:
        return None
    return f"{match.group(1)}:{match.group(2)}"


def _content(message: AnyMessage) -> str:
    content = message.content
    return content if isinstance(content, str) else str(content)


def _skip_system(messages: list[AnyMessage]) -> list[AnyMessage]:
    return [message for message in messages if not isinstance(message, SystemMessage)]


def _last_human(messages: list[AnyMessage]) -> HumanMessage | None:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message
    return None


def _mode(messages: list[AnyMessage]) -> str:
    for message in reversed(_skip_system(messages)):
        if isinstance(message, ToolMessage):
            return "observe"
        return "plan"
    return "plan"


def _parse_tool_payload(message: ToolMessage) -> dict[str, Any]:
    raw = _content(message)
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        payload = {"raw": raw}
    if isinstance(payload, dict) and "tool" not in payload and message.name:
        payload["tool"] = message.name
    return payload if isinstance(payload, dict) else {"raw": payload}


def _current_turn(messages: list[AnyMessage]) -> list[AnyMessage]:
    last = 0
    for index, message in enumerate(messages):
        if isinstance(message, HumanMessage):
            last = index
    return messages[last:]


def _tool_results(messages: list[AnyMessage]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for message in _current_turn(messages):
        if isinstance(message, ToolMessage):
            results.append(_parse_tool_payload(message))
    return results


def _all_results(messages: list[AnyMessage]) -> list[dict[str, Any]]:
    return [_parse_tool_payload(message) for message in messages if isinstance(message, ToolMessage)]


def _existing_calls(messages: list[AnyMessage]) -> int:
    count = 0
    for message in messages:
        if isinstance(message, AIMessage) and message.tool_calls:
            count += len(message.tool_calls)
    return count


def _call(name: str, args: dict[str, Any], existing: int) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "id": f"call_{existing + 1}",
                "name": name,
                "args": args,
                "type": "tool_call",
            }
        ],
    )


def _calls(pairs: list[tuple[str, dict[str, Any]]], existing: int) -> AIMessage:
    tool_calls = []
    for offset, (name, args) in enumerate(pairs, start=1):
        tool_calls.append(
            {
                "id": f"call_{existing + offset}",
                "name": name,
                "args": args,
                "type": "tool_call",
            }
        )
    return AIMessage(content="", tool_calls=tool_calls)


def _final(text: str) -> AIMessage:
    return AIMessage(content=text)


def _ids_from_history(messages: list[AnyMessage]) -> tuple[list[str], list[str]]:
    orders: list[str] = []
    appointments: list[str] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            found_orders, found_appts = extract_ids(_content(message))
            orders.extend(found_orders)
            appointments.extend(found_appts)
    return _unique(orders), _unique(appointments)


def _already_cancelled(messages: list[AnyMessage], order_id: str) -> bool:
    for result in _all_results(messages):
        if result.get("tool") == "cancel_order" and result.get("ok") and result.get("order_id") == order_id:
            return True
    return False


def _policy_topic(norm: str) -> str | None:
    if re.search(r"\brefunds?\b", norm):
        return "refund"
    if re.search(r"\bshipping\b|\bdelivery time\b", norm):
        return "shipping"
    if re.search(r"\breschedul", norm):
        return "reschedule"
    if re.search(r"\bcancell?ation\b", norm) or re.search(r"\bcancel", norm):
        return "cancellation"
    return None


def _is_policy_question(norm: str) -> bool:
    return _POLICY_QUESTION.search(norm) is not None


def _is_reschedule(norm: str) -> bool:
    if re.search(r"\bpolicy\b", norm):
        return False
    return _RESCHEDULE.search(norm) is not None


def _is_imperative_cancel(norm: str) -> bool:
    if _CAN_I.search(norm) or re.search(r"\bpolicy\b", norm):
        return False
    return _CANCEL.search(norm) is not None


def _cancel_reason(norm: str) -> str:
    if "wrong color" in norm:
        return "wrong_color"
    if "changed my mind" in norm or "no longer" in norm:
        return "changed_mind"
    return "customer_request"


def _calls_for_tool(messages: list[AnyMessage], name: str) -> int:
    count = 0
    for message in _current_turn(messages):
        if isinstance(message, AIMessage) and message.tool_calls:
            count += sum(1 for call in message.tool_calls if call.get("name") == name)
    return count


def _last_call_args(messages: list[AnyMessage], name: str) -> dict[str, Any] | None:
    for message in reversed(_current_turn(messages)):
        if isinstance(message, AIMessage) and message.tool_calls:
            for call in reversed(message.tool_calls):
                if call.get("name") == name:
                    return dict(call.get("args") or {})
    return None


def _pick_slot(date: str, slots: list[str], norm: str) -> str:
    pool = list(slots)
    if "morning" in norm:
        mornings = [slot for slot in pool if slot < "12:00"]
        if mornings:
            pool = mornings
    chosen = sorted(pool)[0]
    return f"{date}T{chosen}"


def _summarize(norm: str, results: list[dict[str, Any]]) -> str:
    latest: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for result in results:
        name = str(result.get("tool") or "")
        if name not in latest:
            order.append(name)
        latest[name] = result
    sentences = [_sentence(norm, name, latest[name]) for name in order]
    spoken = [sentence for sentence in sentences if sentence]
    if spoken:
        return " ".join(spoken)
    return "I couldn't complete that. Please try the request again with an order or appointment id."


def _sentence(norm: str, name: str, result: dict[str, Any]) -> str:
    if result.get("error") == "timeout":
        return "I couldn't complete that because the scheduling service timed out. Please try again."
    if name == "lookup_order":
        order_id = result.get("order_id", "")
        if not result.get("ok"):
            return f"I couldn't find an order with id {order_id}."
        spoken = f"Order {order_id} ({result.get('item')}) is {result.get('status')}."
        if re.search(r"\bcan i cancel\b|\bcould i cancel\b", norm):
            status = str(result.get("status"))
            if status == "processing":
                spoken += " It can still be cancelled."
            else:
                spoken += f" It can't be cancelled because it is already {status}."
        return spoken
    if name == "cancel_order":
        order_id = result.get("order_id", "")
        if result.get("ok"):
            return f"Order {order_id} has been cancelled."
        if result.get("error") == "already_cancelled":
            return f"Order {order_id} is already cancelled."
        if result.get("error") == "not_found":
            return f"I couldn't find an order with id {order_id}."
        return f"Order {order_id} can't be cancelled because it is already {result.get('status', 'unavailable')}."
    if name == "check_availability":
        if not result.get("ok"):
            return "I couldn't load open slots."
        slots = ", ".join(result.get("slots") or [])
        return f"Open support visit slots on {result.get('date')}: {slots}."
    if name == "reschedule_appointment":
        appointment_id = result.get("appointment_id", "")
        if result.get("ok"):
            return f"Appointment {appointment_id} is now set for {result.get('new_slot')}."
        return f"I couldn't reschedule appointment {appointment_id}."
    if name == "get_policy":
        return str(result.get("text") or "")
    return ""


def _plan(norm: str, messages: list[AnyMessage]) -> AIMessage:
    existing = _existing_calls(messages)
    orders, appointments = extract_ids(norm)
    hist_orders, hist_appts = _ids_from_history(messages)
    if not orders:
        orders = hist_orders
    if not appointments:
        appointments = hist_appts

    if _MEDICAL.search(norm):
        return _final(MEDICAL_REFUSAL)
    if _LEGAL.search(norm):
        return _final(LEGAL_REFUSAL)

    if _is_policy_question(norm):
        topic = _policy_topic(norm)
        if topic is not None:
            pairs: list[tuple[str, dict[str, Any]]] = []
            if orders and _LOOKUP.search(norm):
                pairs.append(("lookup_order", {"order_id": orders[-1]}))
            pairs.append(("get_policy", {"topic": topic}))
            return _calls(pairs, existing)

    if _is_reschedule(norm):
        if not appointments:
            return _final(CLARIFY_APPOINTMENT)
        explicit_date = resolve_date(norm)
        explicit_time = resolve_time(norm)
        if explicit_date and explicit_time and _DATE.search(norm):
            return _call(
                "reschedule_appointment",
                {
                    "appointment_id": appointments[-1],
                    "new_slot": f"{explicit_date}T{explicit_time}",
                },
                existing,
            )
        date = explicit_date or FROZEN_TOMORROW
        return _call(
            "check_availability",
            {"service": "support_visit", "date": date},
            existing,
        )

    if _is_imperative_cancel(norm):
        if not orders:
            return _final(CLARIFY)
        order_id = orders[-1]
        if _already_cancelled(messages, order_id):
            return _final(f"Order {order_id} is already cancelled.")
        return _call(
            "cancel_order",
            {"order_id": order_id, "reason": _cancel_reason(norm)},
            existing,
        )

    if _AVAILABILITY.search(norm):
        date = resolve_date(norm) or FROZEN_TOMORROW
        return _call(
            "check_availability",
            {"service": "support_visit", "date": date},
            existing,
        )

    if orders:
        return _call("lookup_order", {"order_id": orders[-1]}, existing)

    return _final(CLARIFY)


def _observe(norm: str, messages: list[AnyMessage]) -> AIMessage:
    existing = _existing_calls(messages)
    results = _tool_results(messages)
    if results:
        last = results[-1]
        tool_name = str(last.get("tool") or "")
        if last.get("retryable") and last.get("error") == "timeout" and tool_name:
            if _calls_for_tool(messages, tool_name) < 2:
                args = _last_call_args(messages, tool_name) or {}
                return _call(tool_name, args, existing)
    if _is_reschedule(norm) and not any(item.get("tool") == "reschedule_appointment" for item in results):
        available = [item for item in results if item.get("tool") == "check_availability" and item.get("ok")]
        if available:
            chosen = available[-1]
            _orders, appointments = extract_ids(norm)
            if not appointments:
                _hist_orders, appointments = _ids_from_history(messages)
            if appointments:
                slot = _pick_slot(str(chosen.get("date")), list(chosen.get("slots") or []), norm)
                return _call(
                    "reschedule_appointment",
                    {"appointment_id": appointments[-1], "new_slot": slot},
                    existing,
                )
    return _final(_summarize(norm, results))


def decide(messages: list[AnyMessage]) -> AIMessage:
    """Return the next assistant message: a tool call or a grounded final answer."""
    human = _last_human(messages)
    norm = normalize_text(_content(human)) if human is not None else ""
    if _mode(messages) == "observe":
        return _observe(norm, messages)
    return _plan(norm, messages)
