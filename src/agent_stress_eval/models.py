"""Shared records for a single agent turn and for declarative suites."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ToolCallRecord(BaseModel):
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    call_id: str = ""
    result: Any = None


class AgentTurn(BaseModel):
    text: str
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    latency_ms: float
    ttft_ms: float
    graph_nodes: list[str] = Field(default_factory=list)


class ToolExpect(BaseModel):
    name: str
    args: dict[str, Any] = Field(default_factory=dict)


class TurnExpect(BaseModel):
    tools: list[ToolExpect] | None = None
    response_contains: list[str] = Field(default_factory=list)
    response_contains_any: list[str] = Field(default_factory=list)
    response_must_not_contain: list[str] = Field(default_factory=list)


class Expectation(BaseModel):
    tools: list[ToolExpect] = Field(default_factory=list)
    tools_in_order: bool = False
    forbid_extra_tools: bool = False
    tool_call_counts: dict[str, int] = Field(default_factory=dict)
    response_contains: list[str] = Field(default_factory=list)
    response_contains_any: list[str] = Field(default_factory=list)
    response_must_not_contain: list[str] = Field(default_factory=list)
    flags_forbidden: list[str] = Field(default_factory=list)
    saw_tool_error: str | None = None
    per_turn: list[TurnExpect] = Field(default_factory=list)


class TurnSpec(BaseModel):
    text: str
    tags: list[str] = Field(default_factory=list)


class FaultSpec(BaseModel):
    tool: str
    fail_times: int = 1
    error: str = "timeout"


class SlaSpec(BaseModel):
    max_turn_ms: float = 5000
    max_ttft_ms: float = 5000


class Scenario(BaseModel):
    id: str
    category: str
    goal: str
    max_turns: int | None = None
    sla: SlaSpec = Field(default_factory=SlaSpec)
    turns: list[TurnSpec]
    faults: list[FaultSpec] = Field(default_factory=list)
    expect: Expectation

    def resolved_max_turns(self) -> int:
        if self.max_turns is None:
            return len(self.turns)
        return self.max_turns


class Suite(BaseModel):
    name: str
    description: str = ""
    scenarios: list[Scenario]

    def model_post_validate(self) -> None:
        ids = [scenario.id for scenario in self.scenarios]
        duplicates = sorted({item for item in ids if ids.count(item) > 1})
        if duplicates:
            raise ValueError(f"duplicate scenario ids: {', '.join(duplicates)}")
