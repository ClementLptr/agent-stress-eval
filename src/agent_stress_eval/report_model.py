"""JSON-ready evaluation report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class EvaluationReport:
    """A finished suite run. ``payload`` is JSON-serializable."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    @property
    def summary(self) -> dict[str, Any]:
        return self.payload["summary"]

    def write(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.payload, indent=2) + "\n", encoding="utf-8")

    def to_json(self) -> str:
        return json.dumps(self.payload, indent=2)
