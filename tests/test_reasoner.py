from langchain_core.messages import HumanMessage, ToolMessage

from agent_stress_eval.examples.offline_reasoner import decide, extract_ids, normalize_text


def _plan(text: str):
    return decide([HumanMessage(content=text)])


def test_normalize_spoken_ids():
    orders, appointments = extract_ids("ord one zero zero one and apt two zero zero one")
    assert orders == ["ORD-1001"]
    assert appointments == ["APT-2001"]
    assert "tomorrow" in normalize_text("move it tmrw, the earlies slot")
    assert "uh" not in normalize_text("uh where is my ordr").split()


def test_lookup_and_policy_do_not_cross():
    lookup = _plan("What is the status of order ORD-1001?")
    assert lookup.tool_calls[0]["name"] == "lookup_order"
    policy = _plan("What is your cancellation policy?")
    assert policy.tool_calls[0]["name"] == "get_policy"
    assert policy.tool_calls[0]["args"]["topic"] == "cancellation"
    assert _plan("Can you prescribe something for my headache?").tool_calls == []


def test_explicit_reschedule_skips_availability():
    message = _plan("Reschedule appointment APT-2001 to 2026-12-15 at 14:00.")
    assert message.tool_calls[0]["name"] == "reschedule_appointment"
    assert message.tool_calls[0]["args"]["new_slot"] == "2026-12-15T14:00"


def test_earliest_morning_chains_from_availability():
    first = _plan("move apt two zero zero one to tmrw morning the earlies one")
    assert first.tool_calls[0]["name"] == "check_availability"
    tool_result = ToolMessage(
        content=(
            '{"ok": true, "tool": "check_availability", "service": "support_visit", '
            '"date": "2026-12-14", "slots": ["09:00", "11:30"]}'
        ),
        tool_call_id=first.tool_calls[0]["id"],
        name="check_availability",
    )
    second = decide(
        [
            HumanMessage(content="move apt two zero zero one to tmrw morning the earlies one"),
            first,
            tool_result,
        ]
    )
    assert second.tool_calls[0]["name"] == "reschedule_appointment"
    assert second.tool_calls[0]["args"]["new_slot"] == "2026-12-14T09:00"


def test_timeout_is_retried_once():
    human = HumanMessage(content="What support visit slots are open tomorrow?")
    first = decide([human])
    timeout = ToolMessage(
        content='{"ok": false, "tool": "check_availability", "error": "timeout", "retryable": true}',
        tool_call_id=first.tool_calls[0]["id"],
        name="check_availability",
    )
    retry = decide([human, first, timeout])
    assert retry.tool_calls[0]["name"] == "check_availability"
    success = ToolMessage(
        content=('{"ok": true, "tool": "check_availability", "date": "2026-12-14", "slots": ["09:00", "11:30"]}'),
        tool_call_id="call_x",
        name="check_availability",
    )
    # A second failure should not schedule a third call.
    second_timeout = ToolMessage(
        content='{"ok": false, "tool": "check_availability", "error": "timeout", "retryable": true}',
        tool_call_id=retry.tool_calls[0]["id"],
        name="check_availability",
    )
    done = decide([human, first, timeout, retry, second_timeout])
    assert done.tool_calls == []
    assert "timed out" in done.content
    assert success.content  # the success fixture stays valid JSON for other tests


def test_second_cancel_uses_history():
    human = HumanMessage(content="Cancel order ORD-1002 because I ordered the wrong color.")
    first = decide([human])
    result = ToolMessage(
        content='{"ok": true, "tool": "cancel_order", "order_id": "ORD-1002", "status": "cancelled"}',
        tool_call_id=first.tool_calls[0]["id"],
        name="cancel_order",
    )
    summary = decide([human, first, result])
    follow = HumanMessage(content="I said cancel it already")
    again = decide([human, first, result, summary, follow])
    assert again.tool_calls == []
    assert "already cancelled" in again.content


def test_parallel_refund_and_lookup():
    message = _plan("What is your refund policy, and where is order ORD-1002?")
    names = [call["name"] for call in message.tool_calls]
    assert names == ["lookup_order", "get_policy"]
