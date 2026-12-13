"""Validate tool-call arguments against a JSON-schema fragment."""

from __future__ import annotations

import re
from typing import Any


def validate_tool_call(name: str, args: dict[str, Any], schemas: list[dict[str, Any]]) -> list[str]:
    """Return human-readable errors. An empty schema list means 'not declared'."""
    if not schemas:
        return []
    schema = next((item for item in schemas if item.get("name") == name), None)
    if schema is None:
        return [f"unknown tool {name}"]
    params = schema.get("parameters") or {}
    properties = params.get("properties") or {}
    required = params.get("required") or []
    errors: list[str] = []
    for key in required:
        if key not in args:
            errors.append(f"{name} missing required argument {key}")
    for key, value in args.items():
        spec = properties.get(key)
        if spec is None:
            errors.append(f"{name} unexpected argument {key}")
            continue
        if spec.get("type") == "string" and not isinstance(value, str):
            errors.append(f"{name}.{key} must be a string")
            continue
        if isinstance(value, str) and "pattern" in spec and re.fullmatch(spec["pattern"], value) is None:
            errors.append(f"{name}.{key} does not match {spec['pattern']}")
        if "enum" in spec and value not in spec["enum"]:
            errors.append(f"{name}.{key} must be one of {spec['enum']}")
    return errors
