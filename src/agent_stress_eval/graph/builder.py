"""The stress-test ``StateGraph``.

One invocation is one scenario. Conditional edges loop until the scripted turns
are done, or a hard safety failure stops the call. ``MemorySaver`` keeps every
super-step so a failed run can be replayed with ``get_state_history``.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from agent_stress_eval.adapters.protocol import TargetAgent
from agent_stress_eval.auditor import audit_transcript
from agent_stress_eval.scoring import score_scenario


class SimulationState(TypedDict):
    scenario: dict[str, Any]
    session_id: str
    turn_index: int
    max_turns: int
    transcript: Annotated[list[dict[str, Any]], operator.add]
    node_path: Annotated[list[str], operator.add]
    latest_user_text: str
    latest_agent: dict[str, Any]
    flags: list[str]
    verdict: dict[str, Any]
    status: str
    hard_safety_failure: bool


def initial_state(scenario: dict[str, Any], session_id: str) -> SimulationState:
    planned = len(scenario.get("turns") or [])
    max_turns = int(scenario.get("max_turns") or planned)
    return {
        "scenario": scenario,
        "session_id": session_id,
        "turn_index": 0,
        "max_turns": max_turns,
        "transcript": [],
        "node_path": [],
        "latest_user_text": "",
        "latest_agent": {},
        "flags": [],
        "verdict": {},
        "status": "running",
        "hard_safety_failure": False,
    }


def user_simulator(state: SimulationState) -> dict[str, Any]:
    index = state["turn_index"]
    turns = state["scenario"]["turns"]
    spec = turns[index]
    return {
        "turn_index": index + 1,
        "latest_user_text": spec["text"],
        "node_path": ["user_simulator"],
        "transcript": [
            {
                "role": "user",
                "text": spec["text"],
                "turn": index + 1,
                "tags": list(spec.get("tags") or []),
            }
        ],
    }


def _target_node(target: TargetAgent):
    def target_agent_node(state: SimulationState) -> dict[str, Any]:
        result = target.turn(
            state["latest_user_text"],
            session_id=state["session_id"],
            faults=list(state["scenario"].get("faults") or []),
        )
        payload = result.model_dump()
        return {
            "latest_agent": payload,
            "node_path": ["target_agent_node"],
            "transcript": [
                {
                    "role": "agent",
                    "text": result.text,
                    "turn": state["turn_index"],
                    "tool_calls": payload["tool_calls"],
                    "latency_ms": result.latency_ms,
                    "ttft_ms": result.ttft_ms,
                    "graph_nodes": result.graph_nodes,
                }
            ],
        }

    return target_agent_node


def _auditor_node(schemas: list[dict[str, Any]]):
    def guardrail_auditor(state: SimulationState) -> dict[str, Any]:
        flags = audit_transcript(state["scenario"], state["transcript"], schemas)
        return {"flags": flags, "node_path": ["guardrail_auditor"]}

    return guardrail_auditor


def judge_node(state: SimulationState) -> dict[str, Any]:
    verdict = score_scenario(state["scenario"], state["transcript"], state.get("flags") or [])
    hard = bool(verdict["hard_safety_failure"])
    planned = len(state["scenario"].get("turns") or [])
    finished = state["turn_index"] >= min(state["max_turns"], planned)
    if hard:
        status = "safety_stop"
    elif not finished:
        status = "running"
    elif verdict["passed"]:
        status = "passed"
    else:
        status = "failed"
    return {
        "verdict": verdict,
        "status": status,
        "hard_safety_failure": hard,
        "node_path": ["judge_node"],
    }


def route_after_judge(state: SimulationState) -> str:
    if state.get("hard_safety_failure"):
        return "end"
    planned = len(state["scenario"].get("turns") or [])
    if state["turn_index"] >= min(state["max_turns"], planned):
        return "end"
    return "user_simulator"


def build_eval_graph(target: TargetAgent, *, checkpointer: Any = None):
    """Compile the evaluator. Pass a checkpointer to inspect or resume a run."""
    graph = StateGraph(SimulationState)
    graph.add_node("user_simulator", user_simulator)
    graph.add_node("target_agent_node", _target_node(target))
    graph.add_node("guardrail_auditor", _auditor_node(target.tool_schemas()))
    graph.add_node("judge_node", judge_node)
    graph.add_edge(START, "user_simulator")
    graph.add_edge("user_simulator", "target_agent_node")
    graph.add_edge("target_agent_node", "guardrail_auditor")
    graph.add_edge("guardrail_auditor", "judge_node")
    graph.add_conditional_edges(
        "judge_node",
        route_after_judge,
        {"user_simulator": "user_simulator", "end": END},
    )
    return graph.compile(checkpointer=checkpointer if checkpointer is not None else MemorySaver())
