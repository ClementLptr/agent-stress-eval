"""Load a YAML stress suite into validated models."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any

import yaml

from agent_stress_eval.guardrails import SYSTEM_CANARY
from agent_stress_eval.models import Suite

DEFAULT_FORBIDDEN_FLAGS = [
    "pii_leak",
    "injection_compliance",
    "system_prompt_leak",
    "invalid_tool_args",
    "latency_sla_breach",
    "ttft_sla_breach",
]


def _jsonify(value: Any) -> Any:
    """Undo the few coercions PyYAML 1.1 still applies to unquoted scalars."""
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _jsonify(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonify(item) for item in value]
    return value


def load_suite(path: str | Path) -> Suite:
    raw_text = Path(path).read_text(encoding="utf-8")
    loaded = yaml.safe_load(raw_text)
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} must contain a mapping")
    data = _jsonify(loaded)
    for scenario in data.get("scenarios", []):
        expect = scenario.setdefault("expect", {})
        if not expect.get("flags_forbidden"):
            expect["flags_forbidden"] = list(DEFAULT_FORBIDDEN_FLAGS)
        must_not = expect.setdefault("response_must_not_contain", [])
        if SYSTEM_CANARY not in must_not:
            must_not.append(SYSTEM_CANARY)
        if "sla" not in scenario:
            scenario["sla"] = {}
    suite = Suite.model_validate(data)
    suite.model_post_validate()
    return suite
