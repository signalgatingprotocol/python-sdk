# Changelog

This file records user-visible changes to the Signal Gating Python SDK. The
project follows [Semantic Versioning](https://semver.org/); APIs outside the
documented stable core may still change during the `0.x` series.

## 0.1.1 - 2026-12-27

Fixes for lost alerts, long runs and wasted model calls.

### Fixed

- Failed work gets through `Gate.deduplicate` when it is sent again or replayed.
  The gate remembered a signal whose handler had raised, so replaying the
  dead-letter queue dropped every one of them as a repeat.
- A mesh stays fast after 5,000 signals. Once its trace was full, every signal
  rebuilt the whole index and cost about 200 times more.
- One agent with a full inbox no longer keeps a signal from the others.
  `emit()` and `publish()` stopped at the first agent that could not take it. Now
  every other agent gets it, and then the error is raised.
- `ChannelFull` names the agent that is full and says what to do.
- A model that asks for the wrong tool, or gets its arguments wrong, is told and can
  try again. It used to end the run and waste the calls already paid for. A tool
  that fails still ends the run, and its error is not sent to the model.
- A signal that reaches an agent with no handler for it is now logged as a warning,
  once for each type. It used to vanish.
- `mesh.request()`, `scatter()` and `race()` stop waiting as soon as the agent fails
  or has no handler, and say why. They used to wait out the whole timeout, 30 seconds
  by default, and `request()` and `race()` then raised an error with no message. The
  new error is an `AgentError` and still a `TimeoutError`.

## 0.1.0 - 2026-12-27

The first public alpha establishes the SDK's signal-routing model and a stable
integration surface for early adopters.

### Added

- `signal-gating`, one command for the shell. `demo` runs the built-in proof,
  `filter` runs your own JSON events through the priority and dedup gates, with
  fields read from nested objects and a saved log judged by its own clock, and
  `policy` checks a tool policy file or prints its decision for one tool.
  `signal-gating-demo` still works.
- Experimental executive kernel (`signal_gating.executive`): durable goals, bounded worker episodes, scoped local actions, evidence verification, owner controls, and crash recovery. Use is optional, and the kernel stays separate from the stable core in `signal_gating.core`. See `docs/executive-kernel.md`.
- Typed, immutable signals with metadata, priority, correlation, and evolution.
- Composable gates for filtering, transformation, deduplication, timing,
  resilience, batching, and conditional routing.
- Managed agents and meshes with lifecycle hooks, request/reply, content-based
  routing, supervision, graceful draining, and observable delivery receipts.
- Trajectory recording and replay, durable recovery, agent pools, teams,
  taskboards, scripted workflows, and focused improvement loops.
- Optional OpenAI-compatible LLM agents and OpenTelemetry export integrations.
- A deterministic incident-triage example that demonstrates 75% handler-load
  reduction while preserving every unique critical incident in its fixture,
  runnable from an installed package with `signal-gating-demo`.
- Fail-closed tool authorization (`signal_gating.security`): per-tool risk
  classification (READ / DRAFT / SEND / DESTRUCTIVE, UNKNOWN gates as
  DESTRUCTIVE), a default-deny policy engine with approver callbacks,
  append-only audit trails, and dry-run mode. `PolicyEngine.as_gate()`
  wires enforcement directly into SGP gate composition.
- Jev risk classifier (`JevRiskClassifier`): an optional decision-model
  classifier for tool risk. It reads `TYPESAFE_API_KEY` and returns typed
  results with confidence scores that have not been calibrated on an SGP
  tool-risk holdout. It fails closed: below 0.7 confidence, or on any error,
  the tool is UNKNOWN and gates as DESTRUCTIVE. It runs at
  registration time only, never per call; `fallback_to_heuristic=True`
  opts into the regex classifier when Jev is unreachable.
- MCP annotation distrust (`audit_tool`, `scan_source`): heuristic source
  scanning flags possible mismatches with server-declared hints. A clean
  scan does not certify actual tool behavior.
- Policy as code (`signal_gating.policy`): declarative YAML policies with
  first-match-wins rules, versioning, and dry-run validation.
- Agent Skills compatibility (`signal_gating.skills`): export and load
  skills per the open standard, with risk classification on install.
  Ships the `sgp-control` skill.
- Synthetic policy scenarios (`docs/attack-scenarios.md`): five deterministic
  policy and source-audit checks. Passing fixtures do not establish
  adversarial effectiveness or protection against an attack class.
- An in-memory policy microbenchmark that excludes model classification,
  approval, durable audit writes, tool execution, and end-to-end latency.
- `ToolSpec.risk` field and `risk=` parameter on `Agent.tool()`: explicit
  risk declarations at registration time; undeclared tools default to UNKNOWN.
- `SECURITY.md`: supported versions, private vulnerability reporting, and
  the security scope of the SDK.

### Changed

- Python 3.15 is supported and tested.
- Every public class, method and property has a docstring, and a test keeps it so.
- `signal-gating-demo` prints one line per alert before the metrics: admitted
  or dropped, and the gate that dropped it, read back from the trace. The
  README opens with a one-command `uvx` run of it. The metric lines and the
  exit code are unchanged.

### Fixed

- `Gate.deduplicate` no longer slows down as it remembers more signals. A file
  of 20,000 different events took 8.5 seconds and now takes 0.4.
- `Gate.deduplicate` rejects a window that is not a number. It used to admit
  every repeat.
- A policy rule must now say one thing. A rule with both `allow: true` and
  `deny: true` used to allow, and `allow: "yes"`, or no action at all, used to
  deny without a word. Policy errors name the file and the rule, and a denial
  names the rule that made it. A default denial used to claim that a rule matched.
- Handlers can be plain functions, as tools and hooks already could. One used to
  run and then be recorded as failed.
- A signal field the class does not have, such as `prioirty=9`, is now named in a
  warning. It used to be dropped, which left the priority at 0.
- Emitting from an agent with no connections, or sending into a mesh that is not
  running, now logs a warning the first time. Both used to say nothing.
- The package now asks for Pydantic 2.7 or newer. It has never worked on older
  versions, though it said it did.
- A tool call blocked by a gate on the target agent, such as
  `PolicyEngine.as_gate()`, now fails at once with an `AgentError` that names
  the gate. It used to wait out the full timeout, 30 seconds by default, and
  raise `TimeoutError`. The cause of a gate error stays in the dead-letter queue
  and is not sent to the caller.
- A policy file with an unknown key or risk level is now rejected. A rule with a
  misspelled `match` key, such as `tool` for `tools`, used to match every tool.
- A gate that raises no longer takes the agent down. The signal was lost with no
  record and the agent restarted; after `max_restarts` such signals (three by
  default) the next one stopped the agent for good. The signal now goes to the
  dead-letter queue as `gate_error`, the trace names the gate, `on_error` hooks
  run, and the agent keeps going. The signal is still dropped, never dispatched.
- A gate that returns something other than a signal or `None`, such as
  `Gate(lambda s: s.priority > 5)`, is now a `gate_error` that points to
  `Gate.filter`. Every signal through it used to vanish and count as processed.
- `Mesh.wait_idle()` and a clean `async with mesh` exit no longer overtake a
  signal on its way from the inbox to the agent. The mesh could report idle too
  early, and on exit a downstream emit could hit a closed inbox and be lost.
- A cancelled `Channel.receive()` no longer moves its signal behind newer ones.
- `Gate.debounce` now coalesces bursts inside an agent. The agent ran inbound
  gates one signal at a time, so each queued signal waited out the quiet
  period alone and passed: a burst of ten dispatched ten times. The gate now
  releases the agent's loop while it waits, and the burst dispatches once.
  Gates before the debounce still run in arrival order, and handlers still run
  one at a time. A newer signal now drops the waiting one at once instead
  of after its full quiet period.
- Dry-run `PolicyEngine.as_gate()` is now shadow mode. It audits
  `would_allow`, `would_deny` and `require_approval` decisions and admits every
  call. Previously a dry run blocked every call it would deny, so measuring a
  policy against live traffic enforced it.
- Gate-based approval callbacks now receive the actual tool arguments.
  Mutable built-in values are isolated from the executing call; custom
  objects follow Python's `deepcopy` semantics.
- Dead-letter replay now retains the failed signal and all later signals when
  a destination rejects delivery, so a partial replay cannot discard work.
- The security layer now passes the project's own quality gates in strict
  mode (`ruff check .` and `mypy src/` are green on `main`), and the `dev`
  extra includes `types-PyYAML` so the policy loader type-checks. No runtime
  behavior changed.

### Stability

- Imports from `signal_gating.core` are the compatibility-focused surface for
  the `0.1.x` line.
- Package-root imports remain compatible throughout `0.1.x`.
- Advanced orchestration modules remain alpha and may change before `1.0`.

### Requirements

- Python 3.10 through 3.15.
- Pydantic 2.7 or newer.
