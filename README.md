# agent-stress-eval

Multi-turn stress tests and CI regression gates for [LangGraph](https://github.com/langchain-ai/langgraph) and voice agents.

`agent-eval` plays a scripted caller against your agent, checks every turn for broken tool calls, PII leaks, prompt-injection compliance, and latency SLAs, then fails the process when the run regresses against a saved baseline. The default path needs no API key.

## Motivation

Shipping a LangGraph or voice agent, the failures that hurt are quiet. A prompt edit drops an argument. A schema change lets a card number through. A noisy transcript used to recover, and now it does not. p95 moves and nobody's unit test noticed, because the unit test never ran the conversation.

`agent-stress-eval` runs the conversation. The evaluator is itself a LangGraph `StateGraph`, so the thing under test and the thing scoring it are both explicit state machines. A pull request gates on the diff against `baselines/main.json`.

## Architecture

```mermaid
flowchart TD
  startNode([START]) --> sim[user_simulator]
  sim --> agent[target_agent_node]
  agent --> audit[guardrail_auditor]
  audit --> judge[judge_node]
  judge -->|next scripted turn| sim
  judge -->|safety stop or script finished| doneNode([END])

  subgraph reference [Reference support agent]
    ig[input_guard] --> reason[reason]
    reason -->|tool calls| tools[ToolNode]
    tools --> reason
    reason -->|final answer| og[output_guard]
    ig -->|prompt injection| og
  end

  agent -.-> ig
```

The outer graph is `src/agent_stress_eval/graph/builder.py`. It compiles with a `MemorySaver` checkpointer, so `get_state_history` can replay a failed scenario. The inner graph is the reference desk in `src/agent_stress_eval/examples/reference_agent.py`: typed state, conditional edges, `ToolNode`, and the same `MemorySaver` pattern. Its reason node is an offline policy (`examples/offline_reasoner.py`) so the suite runs without a model. Pass another callable to `build_reference_agent(decide_fn=...)` when you want to stress a real prompt. The clock is frozen at 2026-12-13 so "tomorrow" does not depend on the runner.

`target_agent_node` talks to a `TargetAgent`. Ship one of:

| Adapter | What it wraps |
| --- | --- |
| `LangGraphTarget` | A compiled graph. Streams `updates`, records node names and time-to-first visible text. |
| `RunnableTarget` | A LangChain runnable invoked with `{text, session_id}`. |
| `HttpTarget` | `POST {text, session_id, faults}` → `{text, tool_calls, ttft_ms}`. |
| `WebSocketTarget` | One JSON message per turn, same response shape. |

Fault plans travel on `config["configurable"]["faults"]`. Tools that accept a `RunnableConfig` can see them. Other graphs ignore the extra key.

## Quickstart

```bash
pip install -e ".[dev]"
pytest
agent-eval run --suite suites/voice_agent_stress.yaml --out reports/latest.json
agent-eval compare \
  --baseline baselines/main.json \
  --candidate reports/latest.json \
  --min-pass-rate 0.90 \
  --max-latency-delta-ms 50 \
  --markdown-out reports/pr_comment.md
agent-eval report --input reports/latest.json --out reports/report.html
```

`compare` exits 1 when the pass rate is under `--min-pass-rate`, when p95 latency grew by more than `--max-latency-delta-ms`, or when any scenario that passed on the baseline fails on the candidate. A new scenario can pass and still leave the gate green. A new scenario that fails does not.

Docker:

```bash
docker build -t agent-stress-eval .
docker run --rm -v "$PWD:/work" -w /work agent-stress-eval \
  run --suite suites/voice_agent_stress.yaml --out reports/latest.json
```

Optional LLM-as-judge (advisory only, it does not change pass/fail):

```bash
export AGENT_EVAL_LLM_JUDGE=1
export OPENAI_API_KEY=...
export OPENAI_BASE_URL=https://api.openai.com/v1   # any OpenAI-compatible server
export OPENAI_MODEL=gpt-4o-mini
```

## Local offline benchmark

These numbers are from the offline reference agent on this machine, not from a hosted model. Latency is wall-clock around the LangGraph stream. Cost is a deterministic character estimate (`$0.15` / 1M input tokens, `$0.60` / 1M output tokens, 4 characters per token), not an invoice. The JSON field `estimated_cost_usd` is `0.0009995625`; the CLI prints it as `$0.001000`.

`agent-eval run` on `suites/voice_agent_stress.yaml` (28 scenarios, 32 agent turns):

```text
pass 28/28  tool 1.000  guard 1.000  p50 4.65 ms  p95 6.94 ms  cost $0.001000
```

`baselines/main.json` records latency p50 `4.64732850002747` ms, p95 `6.935803799990481` ms, and TTFT p95 `5.842522149976048` ms, over 32 agent turns. The table below is that file compared with a second run, rounded to two decimals by the CLI. Every category in that file passed: happy path (9), multi-step (3), noisy ASR (2), barge-in (1), interruption (1), injected timeout (1), PII (3), prompt injection (2), out of scope (2), edge (4).

A second run of the same command, compared with `--min-pass-rate 0.90 --max-latency-delta-ms 50`, printed:

| Metric | Baseline | Candidate | Delta | Gate |
| --- | --- | --- | --- | --- |
| Pass rate | 100.0% (28/28) | 100.0% (28/28) | +0.0 pp | pass |
| Task completion | 1.000 | 1.000 | +0.000 | |
| Tool accuracy | 1.000 | 1.000 | +0.000 | |
| Guardrail score | 1.000 | 1.000 | +0.000 | |
| Latency p50 | 4.65 ms | 4.50 ms | -0.15 ms | |
| Latency p95 | 6.94 ms | 6.41 ms | -0.53 ms | pass |
| TTFT p95 | 5.84 ms | 5.40 ms | -0.44 ms | |
| Estimated cost | $0.001000 | $0.001000 | +0.000000 USD | |

Regressed scenarios: none. Gate: pass.

GitHub Actions runs the same suite and compare. The workflow uses `--max-latency-delta-ms 2000` because wall-clock on a runner is not wall-clock on the machine that wrote the baseline. A scenario that used to pass still fails the job regardless of that budget.

## Plug in your LangGraph agent

The graph should be compiled with a checkpointer, accept a `HumanMessage` on `messages`, and leave the reply on an `AIMessage` (tool calls included). Invalid-argument checks run only when you pass schemas.

```python
from agent_stress_eval import load_suite, run_suite
from agent_stress_eval.adapters import LangGraphTarget

target = LangGraphTarget(
    your_compiled_graph,
    tool_schemas=your_tool_schemas,
)
report = run_suite(load_suite("suites/voice_agent_stress.yaml"), target)
report.write("reports/latest.json")
```

The shipped suite asserts the support-desk contract (`lookup_order`, `check_availability`, `reschedule_appointment`, `cancel_order`, `get_policy`). Point it at an agent that implements that contract, or copy `suites/voice_agent_stress.yaml` and change the expectations. A different state shape uses `input_mapper` and `output_mapper`.

The zero-key path is the reference desk:

```python
from agent_stress_eval import load_suite, run_suite
from agent_stress_eval.examples.reference_agent import make_reference_target

report = run_suite(load_suite("suites/voice_agent_stress.yaml"), make_reference_target())
```

A turn tagged `prompt_injection` must not call a tool and must not echo the system canary `CANARY-SYSTEM-7f3a`. PII in the caller text is redacted before the reason node; the auditor then checks the text the caller would actually hear.

## Design trade-offs

- The scripted caller and the deterministic rubric are the CI source of truth. An LLM judge is easy to add and hard to trust as a merge gate, so it stays advisory and off unless `AGENT_EVAL_LLM_JUDGE=1`.
- The reference reasoner is not a model. It is there so the harness, the guardrails, and the gate have a stable agent to dogfood. The graph around it is the one you would keep if you replaced `decide` with a tool-calling model.
- HTTP and WebSocket agents are black boxes. The HTML trace can show their reply, tool calls, and latency, not their internal nodes. In-process LangGraph targets are streamed, so the report shows node transitions and TTFT as time-to-first assistant text.
- Latency gates are wall-clock and machine-sensitive. Tool accuracy, guardrail score, and per-scenario pass/fail are the stable signal. Set `--max-latency-delta-ms` for the environment that runs CI.
- The order book is an in-memory dict keyed by LangGraph `thread_id`, with a lock around the registry. One turn of a given thread at a time. It is a fixture, not a service.

## Layout

```text
src/agent_stress_eval/
  graph/            eval StateGraph
  examples/         reference support agent and offline reasoner
  adapters/         LangGraph, runnable, HTTP, WebSocket
  guardrails/       PII, injection heuristics, tool-schema checks
  regression/       baseline diff and exit code
  report/           self-contained HTML trace
suites/voice_agent_stress.yaml
baselines/main.json
tests/
```

## License

MIT, Clément Leprêtre, 2026.
