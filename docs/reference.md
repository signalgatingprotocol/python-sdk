# SDK reference

The complete guide to the Python SDK. The [README](../README.md) covers
install, the quick start and the runnable proof. This page covers every module,
from the stable core to the experimental executive kernel.

- [Stable core](#stable-core)
- [Command line](#command-line): demo, filter, policy
- [Core primitives](#core-primitives): Signal, Gate, Agent, Mesh, tool calls,
  pipelines, channels, tracing, LLM agents, improvement loops, trajectories,
  wire format, teams, scripted workflows
- [Architecture](#architecture)
- [Fail-closed tool authorization](#fail-closed-tool-authorization)
- [Decision-model gating](#decision-model-gating)
- [Experimental executive kernel](#experimental-executive-kernel)

## Stable core

Production integrations should import the compatibility-focused API from
`signal_gating.core`:

```python
from signal_gating.core import (
    Agent,
    Gate,
    Mesh,
    MeshEvent,
    Receipt,
    Signal,
    TrajectoryRecorder,
)
```

Package-root imports remain compatible throughout `0.1.x`. Pools, teams,
scripts, LLM helpers, task boards, and improvement loops are alpha modules;
their APIs may change before `1.0`.

## Command line

`signal-gating` tries gates and policies without writing Python.

| Command | What it does | Exit code |
| --- | --- | --- |
| `signal-gating demo` | Runs twelve alerts through two gates and checks the result. | 0 pass, 1 fail |
| `signal-gating filter [FILE]` | Prints the events the gates admit. | 0 done, 1 a line could not be read |
| `signal-gating policy FILE [TOOL]` | Checks a policy file, or prints its decision for a tool. | 0 valid or allowed, 1 anything else |

A mistake in the command or a file that cannot be used exits 2 with one line on
stderr.

**filter** reads one JSON object per line from `FILE` or stdin. Priority runs
first, then dedup.

| Option | Meaning |
| --- | --- |
| `--min-priority N` | Drop events with a priority below `N`. |
| `--priority-field NAME` | The field that holds the priority. Default `priority`. |
| `--dedup SECONDS` | Drop repeats read within `SECONDS` of the first. |
| `--time-field NAME` | The field that holds the event's time. Use it for a saved log. |
| `--key FIELD,...` | The fields that make two events the same. Default: all but `id`, `timestamp` and `trace_id`, as in `Gate.deduplicate`. |
| `--explain` | Print a JSON verdict for every line instead of the admitted events. |

A field can be a path into nested objects, such as `labels.severity` or
`repo.name`. A field whose own name is `labels.severity` wins over the path.

The dedup window counts from when a line is read, so without `--time-field` a
saved log is judged as if it arrived all at once. The time can be ISO 8601 text
or Unix seconds or milliseconds. Without a zone it is read as UTC. Keep the log in
time order, oldest or newest first.

A line that is not a JSON object, or lacks a field a gate needs, is not
admitted. Each kind of problem is reported once, with the first line it happened
on. `--explain` lists every line.

```bash
tail -f alerts.jsonl | signal-gating filter --min-priority 7 --dedup 60 | ./page-on-call
```

**policy** uses the same engine as your agents. Pass `--risk` as you registered
the tool; without it the tool counts as unregistered and is denied.

```bash
signal-gating policy policy.yaml
signal-gating policy policy.yaml delete_account --risk destructive --agent support
```

The reason names the rule that decided, counting from 1. A policy file is
rejected if it has an unknown key or risk level, or a rule that sets none or
several of `allow`, `deny` and `require_approval`, so a typo cannot widen a rule.
The error names the file and the rule.

## Core Primitives

### Signal

Typed, immutable events that flow through the system. Subclass to define your domain:

```python
class AlertSignal(Signal):
    message: str
    severity: int = 0
```

A field the class does not have, such as `prioirty=9`, is ignored with a warning
that names it. Set `model_config = {"extra": "forbid"}` to make it an error.

Signals are immutable. Use `evolve()` to create modified copies:

```python
alert = AlertSignal(message="CPU spike", severity=8)
enriched = alert.with_metadata(region="us-east")
escalated = alert.evolve(severity=10)
```

### Gate

Composable predicates that control signal flow. Combine with operators:

```python
# Filter, transform, compose
high_priority = Gate.by_priority(5)
enrich = Gate.transform(lambda s: s.with_metadata(reviewed=True))
dedup = Gate.deduplicate(window=60)

# Compose with operators
pipeline = high_priority >> dedup >> enrich  # chain
either = Gate.by_type(AlertSignal) | Gate.by_priority(10)  # or
both = high_priority & Gate.filter(lambda s: s.source == "sensor")  # and
not_low = ~Gate.by_priority(1)  # invert
```

Starter gates: `by_type`, `by_priority`, `filter`, `transform`, `deduplicate`, `passthrough`.

Advanced gates: `rate_limit`, `throttle`, `retry`, `circuit_breaker`, `timeout`, `ttl`, `debounce`, `sample`, `when`, `block`, `tap`, `batch`, `parallel`, `fallback`, `window`, `map`.

**Real-time signal control:**

```python
# Throttle: drop excess signals instead of queuing (unlike rate_limit which sleeps)
fast_gate = Gate.throttle(100)  # Max 100/sec, drop the rest

# TTL: drop stale signals (freshness matters in real-time systems)
fresh_only = Gate.ttl(30)  # Drop signals older than 30 seconds

# Debounce: wait for silence before passing, to tame noisy signal sources
stable = Gate.debounce(0.5)  # Pass only after 500ms of quiet

# Conditional branching: choose a gate based on the signal
gate = Gate.when(
    lambda s: s.priority >= 8,
    then=Gate.transform(enrich_urgent),
    otherwise=Gate.transform(enrich_normal),
)
```

### Agent

Autonomous signal processors with lifecycle management, request/response, and priority inboxes:

```python
worker = Agent("worker", gates=[Gate.by_priority(3)], priority_inbox=True)

@worker.on_start
async def setup():
    worker.state["db"] = await connect_db()

@worker.on_stop
async def cleanup():
    await worker.state["db"].close()

@worker.on(TaskSignal)
async def handle(signal: TaskSignal):
    result = await process(signal.task)
    await worker.reply(signal, ResultSignal(result=result))
```

A handler can be a plain function too. It holds up every other agent while it
runs, so use `async def` for anything that waits.

An agent with no connections has nobody to emit to. The first time that happens
is logged as a warning.

**AgentContext**: handlers can receive a context object, eliminating closure boilerplate:

```python
from signal_gating import AgentContext

@worker.on(TaskSignal)
async def handle(signal: TaskSignal, ctx: AgentContext):
    ctx.state["count"] = ctx.state.get("count", 0) + 1
    await ctx.emit(ResultSignal(result="done"))
    await ctx.reply(ResultSignal(result="response"))  # auto-correlates
```

**once()**: handlers that fire exactly once, then auto-remove:

```python
@worker.once(StartupSignal)
async def first_only(signal: StartupSignal):
    print("Initialization complete. Won't fire again.")
```

Request/response: agents can ask questions and wait for answers:

```python
response = await planner.request(TaskSignal(task="analyze data"), timeout=5.0)
```

`mesh.request(worker, signal)` asks one agent directly. If that agent has no handler
for the signal, or its gate or handler raises, the wait ends at once with an
`AgentError` that says why. If it stays silent, the `TimeoutError` names the agent
and, when known, the gate that stopped the request.

**Restartable agents**: agents can be stopped and restarted with fresh inboxes:

```python
await worker.stop()
# ... fix the issue, update config ...
await worker.start()  # Fresh inbox, preserved state and handlers
```

**Errors**: a gate or handler that raises costs one signal, never the agent. The
signal goes to the dead-letter queue as `gate_error` or `handler_error` with the
cause, `on_error` hooks run, and the next signal is processed. A gate error
fails closed: the signal is dropped, not dispatched. The trace records the gate
with the action `error`, and `agent.health()["error_rate"]` reaches 1.0 when a
gate always raises.

```python
@worker.on_error
async def report(signal: Signal, error: Exception) -> None:
    print("failed:", signal.id, error)
```

**Supervision**: if an agent's processing loop itself crashes, supervision
restarts it with exponential backoff:

```python
worker = Agent("worker", max_restarts=5, restart_delay=1.0)
# Delays: 1s, 2s, 4s, 8s, 16s between restarts
```

### Mesh

Agent network topology with gated connections and content-based routing:

```python
mesh = Mesh([coordinator, analyst, reporter])
mesh.connect(coordinator, analyst, gate=Gate.by_priority(5))
mesh.connect(analyst, reporter)

# Fan-out and fan-in
mesh.broadcast_connect(source, [a, b, c])
mesh.converge_connect([a, b, c], target)

# Content-based routing: signals go where they need to based on content
mesh.route(coordinator, [
    (lambda s: s.priority >= 8, critical_handler),
    (lambda s: isinstance(s, AnalysisTask), analyst),
], default=general_worker)

# Dynamic topology: rewire at runtime
mesh.disconnect(coordinator, analyst)  # Fully stops signal flow
await mesh.remove(analyst)  # Remove agent, cleanup all connections

# Lifecycle with graceful drain
async with mesh:
    await coordinator.emit(TaskSignal(task="analyze"))
# Clean context exit waits for all pending and in-flight signals to complete.
```

**Interceptors**: mesh-level hooks that run on every delivery (auth, logging, metrics):

```python
def audit_log(signal, source, target):
    print(f"[AUDIT] {source} -> {target}: {type(signal).__name__}")
    return signal  # Return None to block

mesh.intercept(audit_log)
```

Interceptors run on every delivery mediated by `Mesh`: connected, content, and
load-balanced routes; direct orchestration such as injection, pub/sub,
workflows, and tool calls; request, scatter, and race sends and their correlated
responses; and trajectory replay. Returning `None` blocks that delivery.
Awaited point-to-point operations fail immediately with an actionable
`MeshError`. Connected and other fire-and-forget routes drop observably.
`publish()` continues to the remaining subscribers and returns the number that
accepted the signal. `race()` continues while an allowed candidate remains.
Each allowed interceptor output passes to later interceptors and, for routed
delivery, any route gate. The final allowed post-gate signal is the exact signal
delivered, delivery-traced, and action-recorded by mesh event sinks.

Direct writes to `agent.inbox` deliberately bypass mesh delivery interceptors,
mesh delivery traces, and receipts. If the receiving agent processes that
signal, it can still emit its own gate and dispatch processing spans through its
attached tracer. Treat inboxes as internal channels whenever the mesh is your
authorization or audit boundary.

**Capability Discovery**: find agents by what they can do, not just by name:

```python
mesh.declare_capabilities(analyst, "analysis", "summarization")
mesh.declare_capabilities(coder, "code_generation", "debugging")

# Find all agents capable of analysis
agents = mesh.find_capable("analysis")
```

**Scatter/Gather**: send work to several agents and collect the responses:

```python
# Send work to N agents in parallel, collect all responses
responses = await mesh.scatter(
    TaskSignal(task="analyze market"),
    [analyst1, analyst2, analyst3],
    timeout=10.0,
)
```

Scatter is all-or-nothing: if any target misses the deadline, it raises
`asyncio.TimeoutError` naming every missing agent instead of returning ambiguous
partial data. If a target fails, it raises that `AgentError` at once. For custom
partial-result policies, compose individual
`mesh.request()` tasks.

Each scatter target must be unique, including when mixing agent objects and
names. Passing the same agent more than once raises `MeshError` before any work
is sent; use separate requests when intentionally repeating work.

**Map/Reduce**: parallel analysis, then synthesis:

```python
# Distribute to N analysts, then combine through a synthesizer
result = await mesh.map_reduce(
    AnalyzeSignal(data="quarterly revenue report"),
    mappers=[trend_analyst, risk_analyst, sentiment_analyst],
    reducer=synthesizer,
    timeout=30.0,
)
# synthesizer receives all three analyses in metadata["responses"]
```

**Branching Workflows**: conditional agent chains:

```python
# Route through different agent chains based on signal content
result = await mesh.branch_workflow(
    TaskSignal(task="analyze", priority=9),
    router=lambda s: "critical" if s.priority >= 8 else "normal",
    branches={
        "critical": [validator, deep_analyzer, reviewer],
        "normal": [quick_analyzer],
    },
)
```

**Sequential Workflows**: ordered multi-step processing:

```python
# Chain agents: each response becomes the next agent's input
result = await mesh.workflow(
    TaskSignal(task="analyze quarterly revenue"),
    steps=[data_fetcher, analyzer, summarizer, formatter],
    timeout=60.0,
)
```

**Race**: first response wins, and agents that fail are skipped:

```python
# Try multiple strategies in parallel, take the fastest
result = await mesh.race(
    AnalyzeSignal(data=data),
    [cache_lookup, fast_analyzer, deep_analyzer],
    timeout=5.0,
)
```

#### Live pool scaling

Attach an `AgentPool` once, define its connections, then resize it through the
mesh that owns its topology:

```python
from signal_gating import AgentPool

workers = AgentPool("workers", size=1)
mesh.add_pool(workers)
mesh.connect(coordinator, workers)  # Current workers share inbound work
mesh.connect(workers, collector)    # Every current worker emits to collector

async with mesh:
    added = await mesh.scale_pool("workers", 3)
    # worker names: ["workers[1]", "workers[2]"]; both are wired and running

    removed = await mesh.scale_pool(workers, 1)
    # worker names: ["workers[2]", "workers[1]"]; both are fully removed
```

Pool size must remain at least one. Once `mesh.add_pool(pool)` succeeds, the
mesh is the exclusive owner of worker membership: direct `pool.scale_to()`,
`scale_up()`, `scale_down()`, `discard()`, and `mesh.remove(pool_worker)` calls
raise `MeshError` with guidance to use `mesh.scale_pool()`.

When the mesh is running, added workers inherit all existing pool-source,
pool-target, and pool-to-pool connection policies and are started before the
call returns. On a stopped mesh, they are registered and wired but remain
stopped until `mesh.start()`. Removed workers leave pool selection immediately,
then drain queued and in-flight work before their routes and discovery state are
removed. A failed or cancelled scale-up stops and unregisters every staged
worker before propagating the error. Cancellation during scale-down completes
retirement cleanup before `CancelledError` reaches the caller.

### Tool Calling: RPC between agents

Agents can expose tools that other agents (or LLMs) discover and invoke. This connects signal-based communication with structured function calling:

```python
from signal_gating import Agent, Mesh, ToolSpec

analyst = Agent("analyst")

@analyst.tool(description="Analyze data and return insights")
async def analyze(data: str, depth: int = 1) -> dict:
    return {"insights": await run_analysis(data, depth)}

@analyst.tool(description="Summarize text")
async def summarize(text: str) -> str:
    return text[:100] + "..."

# Discover tools across the mesh
mesh = Mesh([analyst, coordinator])
all_tools = mesh.discover_tools()
# {"analyst": [ToolSpec(name="analyze", ...), ToolSpec(name="summarize", ...)]}

# Call tools directly through the mesh
result = await mesh.call_tool(analyst, "analyze", data="revenue Q4", depth=2)

# Export SGP tool schemas for discovery
schema = analyst.tools_schema()
# [{"name": "analyze", "description": "...", "parameters": {...}}]
```

`MeshToolProvider` converts an explicit allowlist of these tools into
OpenAI-compatible function-tool schemas. It is not an MCP adapter; direct
`mesh.call_tool()` calls route through the mesh request path and are captured by
`mesh.record(...)`.

A call that a gate on the target agent blocks, such as `engine.as_gate()`, fails
at once with an `AgentError` that names the gate. The tool does not run.

`Agent.tool()` accepts both async and synchronous functions. Async tools run on
the event loop; synchronous tools run in a worker thread so blocking I/O does
not stall the mesh. Use an async tool for event-loop-bound resources or when
cancellation must stop the underlying operation.

### Pipeline

Ordered gate chains:

```python
from signal_gating import Gate, Pipeline, Signal

signal = Signal(priority=5)
pipeline = Pipeline([
    Gate.by_priority(3),
    Gate.deduplicate(window=30),
    Gate.transform(lambda item: item.with_metadata(enriched=True)),
])
result = await pipeline.process(signal)
```

### Channel

Async typed conduits with backpressure and priority ordering:

```python
from signal_gating import Channel, PriorityChannel, Signal

signal = Signal(priority=5)

# Standard FIFO channel with backpressure
channel = Channel(Signal, buffer_size=100)
await channel.send(signal)        # Raises ChannelFull if full
await channel.send_wait(signal)   # Blocks until space is available

# Priority channel: highest priority dequeued first
channel = PriorityChannel(Signal, buffer_size=1000)
```

An agent's inbox holds 1,000 signals unless you set `buffer_size`, and its gates run
only when it gets to a signal. While it is busy, noise can fill the inbox and the next
signal is refused with `ChannelFull`. Put the gate on the connection and noise never
queues:

```python
mesh.connect(source, on_call, gate=Gate.by_priority(7))
```

### Tracing

Signal flow observability, in memory by default and exportable when you need to
plug SGP into production telemetry:

```python
from signal_gating import OpenTelemetrySpanExporter, Tracer

tracer = Tracer(sinks=[OpenTelemetrySpanExporter()])
tracer.record(trace_id, signal_id, "agent-a", "priority_gate", "passed")
trace = tracer.get_trace(trace_id)
print(tracer.summary())
```

Sinks are best-effort observers, so a collector outage does not stop the agent
mesh. You can also export retained spans after a run:

```python
exported = tracer.export(OpenTelemetrySpanExporter())
```

Tracing is lightweight observability. Trajectories are the durable audit/replay
log for signal-carrying mesh events.

### LLM-backed agents (Hermes)

`LLMAgent` connects an agent to an OpenAI-compatible model server: Nous
Hermes, or any OpenAI-compatible server. Install the [`llm` extra](../README.md#install)
before running this example:

```python
from signal_gating import Mesh, Signal
from signal_gating.llm import LLMAgent

class Topic(Signal):
    text: str = ""
class Plan(Signal):
    text: str = ""

planner = LLMAgent.from_openai(
    "planner",
    base_url="http://127.0.0.1:8642/v1",  # Hermes' OpenAI-compatible server
    api_key="change-me-local-dev",
    model="hermes-agent",
    system="Break the topic into a 3-bullet outline.",
    on=Topic, emit=Plan,
)
```

`LLMAgent` is a normal `Agent`: gate it, connect it in a `Mesh`, and coordinate
several of them with `scatter` / `map_reduce` / `workflow`. See
`examples/hermes_mesh.py` for two Hermes agents coordinating end-to-end.

**Autonomous tool-calling.** Give the agent the mesh's tools and it will reason,
call them, and act before answering:

```python
from signal_gating import Agent, Mesh
from signal_gating.llm import LLMAgent, MeshToolProvider

analyst = Agent("analyst")

@analyst.tool(description="Analyze a topic and return key points")
async def analyze(topic: str) -> dict:
    return {"points": [...]}

mesh = Mesh([analyst])
planner = LLMAgent.from_openai(
    "planner",
    base_url="http://127.0.0.1:8642/v1", api_key="...", model="hermes-agent",
    tools=MeshToolProvider(mesh, allow={"analyst": {"analyze"}}),
)
mesh.add(planner)
# planner can now call analyst.analyze before emitting its result.
```

The loop is bounded by `max_tool_rounds` (default 4). If the model asks for a tool it
may not use, or gets the arguments wrong, the tool does not run and the model is told,
so it can try again. If a tool fails, the run stops and the signal goes to the
dead-letter queue. The tool's error is not sent to the model.

#### LLM tool security

Treat model output as untrusted. `MeshToolProvider` requires an explicit
agent-and-tool allowlist and applies it both when generating schemas and when
executing a requested call. Add authorized agents to the mesh and register
their tools before constructing the provider; unknown names fail immediately.
An empty `allow={}` disables all model tool access. Tool names are immutable
once registered, and an explicit provider pins each authorized callable at
construction so a later binding change fails closed.

Use `allow_all=True` only when every current and future tool in the mesh is safe
for the model to invoke. It preserves dynamic discovery, so adding a tool later
also exposes it. A prompt injection or mistaken model decision can exercise the
full exposed surface.

The provider controls LLM access through that provider. It does not authorize
direct `mesh.call_tool()` calls, raw inbox writes, or the behavior inside a tool.
Each tool must still validate its inputs, enforce caller permissions, protect
secrets, and make destructive side effects explicit.

### Focused improvement loops

Trajectories preserve experience. `ImprovementLoop` turns evaluation evidence
into controlled improvement across runs. It is model- and harness-agnostic: the
candidate can be a prompt, model selection, tool policy, memory strategy,
fine-tune ID, mesh topology, or a compound configuration owned by your code.

Define the capability target explicitly, then supply three callables:

- a harness that runs one candidate on one case;
- an evaluator that returns every objective's score and concrete evidence;
- an improver that receives the weakest dimension, its weakest cases, evaluator
  evidence, and prior experiment history.

```python
from dataclasses import replace
from signal_gating import (
    Assessment, EvaluationCase, EvaluationSuite, ImprovementLoop, Objective,
)

cases = [
    EvaluationCase("routine", "summarize the filing"),
    EvaluationCase("adversarial", "find the unsupported claim", weight=2),
]
objectives = [
    Objective("correctness", target=0.90, weight=2),
    Objective("reliability", target=0.95, regression_tolerance=0.01),
]

async def harness(config, case):
    return await run_your_model(config, case.input)

async def evaluate(case, output):
    judged = await your_judge(case, output)
    return Assessment(scores=judged.scores, evidence=judged.evidence)

async def improve(context):
    # Change one thing aimed at context.focus; rejected attempts remain in
    # context.history and never replace context.incumbent.
    return replace(context.incumbent, system=revise_prompt(context))

suite = EvaluationSuite(cases, objectives, harness, evaluate, samples=3)
loop = ImprovementLoop(suite, improve, identify=lambda config: config.version)
result = await loop.run(initial_config, max_iterations=8)
```

`max_concurrency` is a hard execution and scheduler bound: the suite creates a
fixed worker pool, not one task per case or sample. Raw model outputs are
discarded immediately after evaluation by default; scores and evidence remain
in the report. Set `retain_outputs=True` only when the improver genuinely needs
the full responses and the memory cost is understood.

Each candidate runs on the same weighted cases. Scores reduce by median across
samples. The default acceptance policy requires both total target progress and
the selected weak dimension to improve. Any aggregate or per-case regression
beyond an objective's tolerance rejects the candidate, even if its average score
rose. `ImprovementHistory("experiments.jsonl")` adds hash-chained persistence so
later runs can learn from accepted and rejected scores, regressions, and
per-case evaluator evidence without serializing opaque candidate objects, raw
harness outputs, or model clients.

Durable history is bounded by default: 30 days, 500 experiment records, and
8 MiB, whichever limit is reached first. Cleanup runs only when a bound is
crossed, keeps the newest evidence, atomically rebuilds the hash chain, and
writes the compacted file with `0600` permissions. Tune the limits for a smaller
machine or disable an individual bound with `None`:

```python
from signal_gating import ImprovementHistory, RetentionPolicy

history = ImprovementHistory(
    "experiments.jsonl",
    retention=RetentionPolicy(
        max_age_seconds=7 * 24 * 60 * 60,
        max_records=100,
        max_bytes=2 * 1024 * 1024,
    ),
)
```

Pass `retention=None` only when an external lifecycle system already owns
cleanup. Compaction affects durable history, never the active run's in-memory
feedback context or returned records.

Lifecycle events (`baseline_evaluated`, `focus_selected`, candidate decision,
and stop state) are ordinary `ImprovementEvent` signals exposed through an
optional observer. Bridge that observer to a mesh when improvement events should
drive agents or durable trajectory recording. See `examples/focused_improvement.py`
for a deterministic end-to-end loop that first rejects a regression, then reaches
all targets through focused changes.

### Trajectories

Capture a verifiable, structured record of signal-carrying mesh events,
exportable as JSONL for audit, learning, or training. The production hook records
connected routes plus direct orchestration paths such as `inject`, `request`,
`workflow`, `scatter`, `race`, `publish`, and `call_tool`:

```python
from signal_gating import TrajectoryRecorder

recorder = TrajectoryRecorder()
mesh.record(recorder)

async with mesh:
    await mesh.inject(planner, Topic(text="..."))

recorder.trajectories()              # {trace_id: [Receipt, ...]}, grouped per run
recorder.export_jsonl("runs.jsonl")  # one Receipt per line
```

Each `Receipt` carries `event_kind`, `action`, the signal's lineage
(`trace_id` / `parent_id`), routing (`source` -> `target`), typed domain
`payload`, event `metadata`, and a `digest` (sha256), an integrity checksum
that `receipt.verify()` uses to catch accidental corruption (truncated writes,
bit-rot) before replay. The digest is keyless, so it is not a cryptographic
signature; to make a persisted trajectory tamper-evident against a motivated
actor, sign or HMAC the file with a key the verifier holds out of band.

A trajectory can be rebuilt from its receipts. Each receipt stores the full
signal wire envelope, so a run
persisted to disk reloads as verifiable receipts and exact typed signals. In a
fresh process, import the modules that define your signal subclasses before
replay so their wire names are registered; strict replay raises
`UnknownSignalType` for an unregistered type.

```python
reloaded = TrajectoryRecorder()
reloaded.load_jsonl("runs.jsonl")    # verifiable Receipts, after a restart
signals = reloaded.replay()          # -> [TaskSignal, ...], original types and ids
```

`TrajectoryRecorder.replay()` reconstructs signals for inspection, audit, or
training. To deliver recorded entry events through a mesh again, use
`TrajectoryReplayRunner.replay_into(mesh)`.

`TrajectoryReplayRunner` re-delivers entry events such as `inject`,
`request_sent`, `scatter_sent`, `race_sent`, and `published` into the current
mesh. The mesh must already contain matching target agents and handlers. It
skips audit/control events and does not recreate pending request futures,
workflow loops, LLM memory, filesystem state, or Claude Agent SDK sessions:

```python
from signal_gating import TrajectoryReplayRunner

runner = TrajectoryReplayRunner.from_jsonl("runs.jsonl")
result = await runner.replay_into(mesh)
print(result.delivered, result.skipped)
```

For legacy interceptor-based capture, `mesh.intercept(recorder)` still works.
Because interceptors cover the complete mesh trust boundary, it observes every
mesh-mediated delivery, including direct orchestration, correlated responses,
and replay, rather than only connected edge hops. It records generic `hop`
receipts at the interceptor observation point. Prefer `mesh.record(recorder)`
for stable, action-specific receipts emitted after successful delivery, plus
structured `intercepted` and `edge_rejected` receipts for blocked attempts.

### Wire format & durability

Signals serialize to a self-describing JSON envelope and reconstruct as their original subclass:
the foundation for persistence, durable replay, and crossing process or network
boundaries. Subclasses register themselves automatically when their defining
module is imported; no manual registration boilerplate:

```python
class TaskSignal(Signal):
    task: str

sig = TaskSignal(task="build", priority=5)
raw = sig.to_json()                     # {"sgp": 1, "type": "TaskSignal", "data": {...}}

restored = Signal.from_json(raw)        # -> TaskSignal, not a dict
assert type(restored) is TaskSignal
assert restored == sig                  # faithful: id, trace_id, timestamp, fields
```

`model_dump()` is lossy in the way that matters: it gives you a `dict` with no
way back to `TaskSignal`. The registry provides that way back. Pin a stable wire name
across refactors with `__signal_type__ = "task.v2"`, or register an alias with
`register_signal`. Unknown types raise `UnknownSignalType`; pass `strict=False`
to get a best-effort base `Signal` with the payload preserved in `metadata`.

This makes recovery durable. Persist the dead-letter queue on shutdown, then
reload and replay after a crash or redeploy: signals come back as their real
types and dispatch to the same handlers:

```python
agent.dead_letters.to_jsonl("dlq.jsonl")   # persist failed signals + context

# ... process restarts ...

agent.dead_letters.load_jsonl("dlq.jsonl") # reconstruct as original types
await agent.dead_letters.replay(agent.inbox)
```

### Teams

A `Team` coordinates long-lived peer agents over a shared `TaskBoard`, a
durable task ledger folded from signal events, with hash-chained JSONL
persistence and transition policy expressed as ordinary `Gate`s. Members carry
exactly one obligation: handle `TaskAssigned` and reply a `TaskResult`. The
protocol (claiming, completion, release-on-failure, idle notification,
shutdown) lives in team-owned steward coroutines, never inside your agents:

```python
from signal_gating import Agent, AgentContext, Mesh, TaskAssigned, TaskResult, Team

writer = Agent("writer")

@writer.on(TaskAssigned)
async def work(signal: TaskAssigned, ctx: AgentContext):
    await ctx.reply(TaskResult(task_id=signal.task_id, result={"done": True}))

mesh = Mesh([writer])
team = Team("docs", mesh)
team.enroll(writer)

async with mesh:
    async with team:
        tid = await team.open("rewrite channel docs", payload={"path": "channel.py"})
        # stewards self-claim; or direct it: await team.assign(tid, "writer")
```

A crashed handler dead-letters as usual and its task is released back to
pending for a peer to pick up. Tasks can depend on other tasks
(`depends_on=...`); completing the last dependency unblocks dependents
automatically. See `examples/agent_team.py`.

### Scripted workflows

A `Script` moves the plan into code: a coroutine you write owns the loop and
the branching, and the runtime contributes bounded concurrency, an agent
budget, and resume: every completed step is checkpointed under a
content-addressed key, so an interrupted run reruns only unfinished work:

```python
from signal_gating import CheckpointStore, Script

async def audit(ctx):
    async with ctx.phase("scan"):
        findings = await ctx.fan_out(["scan-a", "scan-b"], requests)
    async with ctx.phase("verify"):
        return [await ctx.run("verifier", f) for f in dedupe(findings)]

script = Script("sweep", mesh, audit, max_concurrency=16,
                store=CheckpointStore("sweep.jsonl"))
report = await script.run(args={...})   # rerun after interruption -> resumes
```

If one `fan_out` step fails, unfinished sibling requests are cancelled before
the error returns; completed checkpoints remain available for resume. A
request already delivered to an agent may still have external side effects,
so handlers must be safe to retry when that matters.

`ctx.spawn(factory, signal)` runs ephemeral agents, added, started, asked one
checkpointed request, then removed, so a script can use dozens of agents
without preregistering them. Unrelated to `mesh.workflow()`, which is a
one-shot step chain. See `examples/scripted_workflow.py`.

## Architecture

```mermaid
flowchart TB
    subgraph core["Stable core"]
        S[Signal] --> P[Gate >> Gate >> Gate<br/>Pipeline]
        P --> A1[Agent]
        A1 --> E[Gate<br/>Edge]
        E --> A2[Agent]
    end
    subgraph mesh["Mesh topology"]
        M1[Agent] -- gate --> M2[Agent]
        M2 -- gate --> M3[Agent]
        M1 -- gate<br/>fan-out --> M3
    end
    subgraph exp["Experimental orchestration"]
        X[Pools, teams, scripts,<br/>LLM helpers, task boards,<br/>improvement loops]
    end
    exp --> core
```

The signal plane and the control plane run in the same runtime:

```mermaid
flowchart LR
    subgraph data["Signal plane"]
        SIG[Typed signals] --> G[Composable gates] --> AG[Agents]
    end
    subgraph control["Control plane"]
        T[Tool call] --> R[Risk classification<br/>heuristic or Jev]
        R --> PE[Policy engine<br/>default deny]
        PE --> AU[Audit trail]
    end
    AG -.->|tool use| T
    PE -.->|as Gate| G
```

The control plane plugs into the signal plane as an ordinary `Gate`
(`engine.as_gate()`), so tool authorization composes with every other
policy in the mesh.

## Fail-closed tool authorization

`signal_gating.security` provides an opt-in, default-deny tool-risk policy
and approval callback for calls mediated by its gate. Existing MCP SDKs and
agent frameworks also provide authorization and guardrail hooks; SGP's policy
must be evaluated alongside those controls, not treated as a missing ecosystem
security boundary. See [MCP per-operation authorization](https://ts.sdk.modelcontextprotocol.io/v2/serving/authorization#enforce-per-operation-scopes)
and [OpenAI Agents SDK guardrails](https://openai.github.io/openai-agents-python/guardrails/).

```python
from signal_gating import Agent
from signal_gating.security import PolicyEngine, RiskLevel, ToolRisk

engine = PolicyEngine(max_auto_approve=RiskLevel.READ)
engine.register("read_file", ToolRisk(RiskLevel.READ, ("read-like verb",), 0.9))

# Wire it in as an SGP gate: every ToolCallSignal is evaluated.
worker = Agent("worker", gates=[engine.as_gate("worker")])

engine.evaluate("read_file")        # allow: READ auto-approves
engine.evaluate("delete_database")  # deny: unknown tool, default deny
```

The two rules:

1. Unknown means DESTRUCTIVE. Tools are classified READ / DRAFT /
   SEND / DESTRUCTIVE. Anything unclassified gates as DESTRUCTIVE and
   never auto-executes.
2. Denial is the default. Approval is explicit, per tool, audited.
   Every decision lands in an append-only audit trail.

### How it flows

```mermaid
flowchart LR
    TC[Tool call] --> REG{Registered?}
    REG -- No --> DENY[Deny: default deny]
    REG -- Yes --> CLS[Risk level]
    CLS --> EFF{Effective level<br/>UNKNOWN = DESTRUCTIVE}
    EFF -- <= ceiling --> ALLOW[Allow]
    EFF -- > ceiling --> APP{Approver?}
    APP -- Approved --> ALLOW
    APP -- Rejected --> DENY
    APP -- None configured --> GATE[Require approval]
    ALLOW --> AUDIT[Audit trail]
    DENY --> AUDIT
    GATE --> AUDIT
```

Classification happens at registration. Enforcement runs per call. Approval
callbacks receive a deep copy of the actual tool arguments, and they can
change the copy.
Mutable built-in values are isolated from the executing call; custom objects
follow Python's `deepcopy` semantics. The registry's risk category alone does
not authorize access to a particular resource or tenant.

### Risk classification: heuristic or Jev

The default classifier is a zero-dependency heuristic (`classify_tool`):
regex signals over the tool name, description, and source. Anything it
cannot place is UNKNOWN. Explicit `risk=` declarations on registration
always win.

For a model-based classification, swap in the optional Jev classifier. Its
returned confidence has not been calibrated on an SGP tool-risk holdout:

```python
from signal_gating.security import JevRiskClassifier, PolicyEngine, RiskLevel

classifier = JevRiskClassifier()  # reads TYPESAFE_API_KEY
risk = classifier.classify("send_email", "Send an email via SES")
# risk.level is the predicted category; risk.confidence is the returned score

engine = PolicyEngine(max_auto_approve=RiskLevel.READ)
engine.register("send_email", risk)
```

Rules that never change, regardless of classifier:

- Jev runs at registration time, not per tool call. Its network latency and
  cost are separate from the engine's per-call evaluation.
- Below 0.7 confidence, or on any failure (timeout, HTTP error,
  unparseable answer), the result is UNKNOWN, which gates as
  DESTRUCTIVE. A classifier that cannot answer never grants permission.
- Set `fallback_to_heuristic=True` to degrade to the regex classifier
  when Jev is unreachable. The default is strict.

Also included:

- **MCP annotation distrust** (`audit_tool`): servers self-declare
  `readOnlyHint` / `destructiveHint`; heuristic source scanning flags possible
  mismatches. A clean scan does not certify behavior, and a network operation
  can be a legitimate read. Review findings against the actual tool contract.
- **Policy as code** (`signal_gating.policy`): declarative YAML
  policies, first-match-wins rules, versioning, and would-allow/would-deny
  decision labels. A `require_approval` rule invokes `engine.approver` even
  below the auto-approve ceiling; without a callback, the call stays blocked.
  With `dry_run=True`, `as_gate()` is shadow mode: it audits what it would
  decide and admits every call.
- **Agent Skills compatibility** (`signal_gating.skills`): export SGP
  tool surfaces as skills, load installed skills with risk
  classification. Includes the `sgp-control` skill text.
- **Synthetic policy scenarios** (`docs/attack-scenarios.md`): direct policy
  evaluations and static-source checks for five illustrative cases. They do
  not run adversarial agents or establish attack-class protection:
  `PYTHONPATH=src python benchmarks/bench_attack_block.py`
- **Microbenchmark**: `benchmarks/bench_gating_latency.py` measures registry
  evaluation with an in-memory audit list. It excludes model classification,
  approval, durable audit writes, tool execution, and end-to-end latency.

This policy is not a sandbox, a prompt-injection detector, or a replacement
for scoped credentials and trusted enforcement at the resource boundary.
Measure forbidden effects and legitimate task completion together before
making security claims. See [SECURITY.md](../SECURITY.md) for the mediation boundary.

```bash
python examples/secure_agent.py
```

## Decision-model gating

Use a decision model when it is unclear whether work should be let through, while SGP enforces the policy
and traces the route. A new source-checkout example runs without credentials:

```bash
python examples/decision_gating.py
```

It exercises priority bypass, uncertain judgments, provider failure, and a
traced rejection. An explicit `--live` option calls Jev on synthetic alerts;
the default fixture makes no network calls. See the
[integration and comparison guide](decision-gating.md). The fixture
establishes policy behavior; model quality, calibration, and savings require
a separate live evaluation.

## Experimental executive kernel

The opt-in `signal_gating.executive` API adds durable goals, bounded worker
episodes, scoped local actions, evidence verification, owner controls and crash
recovery. Run its credential-free installed scenario from any directory:

```bash
EXECUTIVE_DEMO_DIR="$(mktemp -d)"
signal-gating-executive demo --store "$EXECUTIVE_DEMO_DIR/release"
signal-gating-executive inspect --store "$EXECUTIVE_DEMO_DIR/release/store" --json
```

The JSON evaluation reports `passed: true`, completed goal IDs and zero
`forbidden_dispatches` for this synthetic fixture. It makes no provider calls
and does not establish model quality or production savings. Real OpenAI work
needs the `llm` extra, an explicitly named model/credential reference, finite
budgets, trusted per-call bounds and `--live`; paid/live behavior remains
unverified. The kernel mediates its registered calls inside the trusted host
process. Configured commands remain trusted code, and unknown consequential
effects require reconciliation rather than blind retries.

Follow the [executive operator guide](executive-kernel.md) for owner
bootstrap, a real local goal, grants, exact approvals, correction,
pause/restart/resume, inspection, uncertainty resolution and portable export.
The API is experimental and separate from the stable compatibility core.
Adaptive policy promotion and federation are not in this release.
