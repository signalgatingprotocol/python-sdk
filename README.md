# Signal Gating Protocol: Python SDK

[![ci](https://github.com/signalgatingprotocol/python-sdk/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/signalgatingprotocol/python-sdk/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%E2%80%933.15-black)
![license](https://img.shields.io/badge/license-Apache--2.0-black)
![status](https://img.shields.io/badge/status-alpha-black)

Signal Gating is a Python library that sits between your agents. Gates decide
which messages each agent sees. Every decision is recorded.

When every agent sees every message, the ones that matter get lost in the rest,
and one bad output spreads to every agent after it. A gate stops a message
before the agent sees it, and you can test a gate like any other code.

## See it in one command

Nothing to install. [uv](https://docs.astral.sh/uv/) fetches the SDK and runs
the demo in a throwaway environment:

```bash
uvx signal-gating demo
```

```text
12 alerts -> incident-triage, gates: by_priority(7) >> deduplicate(60s)
drop  p2  checkout  informational-0  priority_filter
drop  p2  checkout  informational-1  priority_filter
drop  p2  checkout  informational-2  priority_filter
drop  p2  checkout  informational-3  priority_filter
drop  p2  checkout  informational-4  priority_filter
drop  p2  checkout  informational-5  priority_filter
admit p9  checkout  payments-down
admit p9  identity  login-errors
admit p9  orders    queue-stalled
drop  p9  checkout  payments-down    dedup
drop  p9  identity  login-errors     dedup
drop  p9  orders    queue-stalled    dedup

signals_in=12
signals_admitted=3
handler_load_reduction=75.0%
priority_drops=6
duplicate_drops=3
critical_incidents_preserved=3/3
result=PASS
```

Twelve alerts hit an incident-triage agent through two real gates. Three reach
it. Every other line names the gate that stopped the alert, read back from the
SDK's own trace. `PASS` requires every count to match, and the command exits
non-zero otherwise. This is a behavioral proof on a fixed fixture, not a
throughput, token, latency or cost benchmark.

## Try it on your own events

`signal-gating filter` runs one JSON object per line through the same gates.
Say `alerts.jsonl` holds a page, some noise, and the page again on retry:

```json
{"service": "checkout", "fingerprint": "payments-down", "priority": 9, "attempt": 1}
{"service": "checkout", "fingerprint": "cpu-ok", "priority": 2}
{"service": "checkout", "fingerprint": "payments-down", "priority": 9, "attempt": 2}
```

```bash
signal-gating filter --min-priority 7 --dedup 60 --key service,fingerprint alerts.jsonl
```

```text
{"service": "checkout", "fingerprint": "payments-down", "priority": 9, "attempt": 1}
3 in, 1 admitted, 1 dropped by priority_filter, 1 dropped by dedup
```

Admitted lines go to stdout unchanged and the counts to stderr, so it fits in a
pipe or behind `tail -f`. For a saved log, add `--time-field` so repeats are
judged by when they happened. `--explain` prints a verdict for every line.
`signal-gating policy policy.yaml` checks a tool policy file. See the
[command line reference](https://github.com/signalgatingprotocol/python-sdk/blob/main/docs/reference.md#command-line).

## The four parts

| Part | What it does |
| --- | --- |
| [Signal](https://signalgatingprotocol.github.io/guides/signals/) | A message with a type. It cannot be changed once made. |
| [Gate](https://signalgatingprotocol.github.io/guides/gates/) | Passes a signal, changes it or drops it. Combine gates with `>>`, `\|`, `&` and `~`. |
| [Agent](https://signalgatingprotocol.github.io/guides/agents/) | Receives signals and acts on them. |
| [Mesh](https://signalgatingprotocol.github.io/guides/mesh/) | Connects agents and carries signals between them. |

It works alongside MCP, which gives agents tools, and A2A, which lets agents
hand work to each other. It does not replace them.

## Install

```bash
pip install signal-gating

# Optional extras: llm (OpenAI-compatible client), otel (OpenTelemetry export)
pip install "signal-gating[llm,otel]"
```

## Quick start

```python
import asyncio
from signal_gating.core import Agent, Gate, Mesh, Signal

class Task(Signal):
    text: str

planner = Agent("planner")
worker = Agent("worker", gates=[Gate.by_priority(3)])

@worker.on(Task)
async def handle(task: Task) -> None:
    print("worker got:", task.text)

mesh = Mesh([planner, worker])
mesh.connect(planner, worker)

async def main() -> None:
    async with mesh:
        await planner.emit(Task(text="ship the fix", priority=5))
        await planner.emit(Task(text="reformat a comment", priority=1))

    for span in mesh.tracer.get_agent_spans("worker"):
        print(span.gate, span.action)

asyncio.run(main())
```

```text
worker got: ship the fix
priority_filter passed
dispatch processed
priority_filter rejected
```

The low-priority task never reaches the worker, and the trace says which gate
stopped it. A clean `async with mesh` exit waits for queued and in-flight work.

## What's in the package

| Module | Status | Guide |
| --- | --- | --- |
| `signal_gating.core`: signals, gates, agents, meshes, receipts, trajectories | Stable through `0.1.x` | [Core primitives](https://github.com/signalgatingprotocol/python-sdk/blob/main/docs/reference.md#core-primitives) |
| `signal_gating.security`: default-deny tool authorization, approvals, audit trail, dry-run shadow mode | Alpha | [Tool authorization](https://github.com/signalgatingprotocol/python-sdk/blob/main/docs/reference.md#fail-closed-tool-authorization) |
| `signal_gating.policy`: YAML policies, first match wins | Alpha | [Tool authorization](https://github.com/signalgatingprotocol/python-sdk/blob/main/docs/reference.md#fail-closed-tool-authorization) |
| Decision-model gating: a model judges uncertain work, the gate enforces and records it | Example | [Guide](https://github.com/signalgatingprotocol/python-sdk/blob/main/docs/decision-gating.md) |
| Pools, teams, scripts, LLM agents, task boards, improvement loops | Alpha | [Reference](https://github.com/signalgatingprotocol/python-sdk/blob/main/docs/reference.md) |
| `signal_gating.executive`: durable goals, bounded workers, crash recovery | Experimental | [Operator guide](https://github.com/signalgatingprotocol/python-sdk/blob/main/docs/executive-kernel.md) |

Production integrations should import from `signal_gating.core`.

## What is not established

- **An advantage over plain rules.** On the demo fixture, a short plain-Python
  filter admits the same three incidents. Expansion is frozen until a gate beats
  the strongest cheap baseline on a real workload, per
  [community#6](https://github.com/signalgatingprotocol/community/issues/6).
- **Model quality, savings or latency.** Fixtures establish behavior only. No
  live inference result is claimed.
- **Security protection.** The policy engine is not a sandbox or a
  prompt-injection detector. See [SECURITY.md](https://github.com/signalgatingprotocol/python-sdk/blob/main/SECURITY.md) for the mediation
  boundary.

## Develop

```bash
python -m pip install -e ".[dev]" build twine
python -m pytest   # inner loop: skips the 8 slow executive-kernel runs
make check         # ruff, strict mypy, every test including the slow ones
make smoke         # build, install the wheel, run both installed demos
```

CI runs the same targets on Python 3.10 through 3.15.

## License

Apache 2.0
