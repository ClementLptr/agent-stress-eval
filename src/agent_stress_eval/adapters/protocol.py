"""The only thing the eval graph needs from a target agent."""

from __future__ import annotations

from typing import Any, Protocol

from agent_stress_eval.models import AgentTurn


class TargetAgent(Protocol):
    name: str

    def tool_schemas(self) -> list[dict[str, Any]]:
        """JSON-schema fragments used to audit tool arguments. Empty skips that check."""

    def turn(
        self,
        user_text: str,
        *,
        session_id: str,
        faults: list[dict[str, Any]] | None = None,
    ) -> AgentTurn:
        """Run one user turn. ``session_id`` is stable for every turn of a scenario."""
