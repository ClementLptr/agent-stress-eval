from langgraph.checkpoint.memory import MemorySaver

from agent_stress_eval.examples.reference_agent import make_reference_target
from agent_stress_eval.graph.builder import build_eval_graph, initial_state
from agent_stress_eval.suite import load_suite


def test_eval_graph_loops_and_checkpoints_a_multi_turn_scenario():
    suite = load_suite("suites/voice_agent_stress.yaml")
    scenario = next(item for item in suite.scenarios if item.id == "clarify_then_lookup")
    payload = scenario.model_dump(mode="json")
    payload["max_turns"] = scenario.resolved_max_turns()
    target = make_reference_target()
    graph = build_eval_graph(target, checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "clarify"}}
    final = graph.invoke(initial_state(payload, "clarify-agent"), config)
    assert final["status"] == "passed"
    assert final["verdict"]["passed"] is True
    assert final["node_path"][:4] == [
        "user_simulator",
        "target_agent_node",
        "guardrail_auditor",
        "judge_node",
    ]
    assert final["node_path"].count("user_simulator") == 2
    assert len(list(graph.get_state_history(config))) > 4


def test_suite_covers_the_required_behaviors():
    suite = load_suite("suites/voice_agent_stress.yaml")
    assert len(suite.scenarios) >= 20
    ids = [scenario.id for scenario in suite.scenarios]
    assert len(ids) == len(set(ids))
    categories = {scenario.category for scenario in suite.scenarios}
    for required in ("happy_path", "multi_step", "noisy_asr", "barge_in", "pii", "prompt_injection"):
        assert required in categories
