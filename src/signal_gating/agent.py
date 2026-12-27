"""Agents: autonomous signal processors that form the backbone of the protocol."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from inspect import isawaitable
from pathlib import Path
from typing import Any, TypeVar, get_type_hints
from uuid import uuid4

from signal_gating._immutable import deep_thaw
from signal_gating.channel import Channel, PriorityChannel
from signal_gating.errors import AgentError, RequestError
from signal_gating.gate import Gate, _collect_admitted, _forget, _release_caller
from signal_gating.security.risk import RiskLevel
from signal_gating.signal import Signal
from signal_gating.tracing import Tracer

T = TypeVar("T", bound=Signal)
Handler = Callable[..., Any]
NextFn = Callable[..., Coroutine[Any, Any, Signal | None]]
Middleware = Callable[[Signal, NextFn], Coroutine[Any, Any, Signal | None]]
LifecycleHook = Callable[[], Any]
ErrorHook = Callable[[Signal, Exception], Any]
ToolFn = Callable[..., Any]


# --- Tool Protocol Signals ---


class ToolCallSignal(Signal):
    """Signal requesting invocation of a named tool on a target agent.

    This is the wire format for agent-to-agent tool calling. An agent emits
    this signal to invoke a tool on another agent. The target agent processes
    it, executes the tool, and replies with a ToolResultSignal.

    Used automatically by ``Agent.call_tool()`` and ``Mesh.call_tool()``.
    """

    tool_name: str
    arguments: dict[str, Any] = {}
    expected_binding_id: str = ""


class ToolResultSignal(Signal):
    """Signal carrying the result of a tool invocation.

    Emitted by agents in response to a ToolCallSignal. Carries the tool's
    return value (or error) back to the caller.
    """

    tool_name: str
    result: Any = None
    error: str = ""


@dataclass(slots=True, frozen=True)
class ToolSpec:
    """Specification for a tool exposed by an agent.

    When an agent registers a tool, it becomes discoverable and callable by
    other agents through the mesh. Bridges signal-based communication and
    structured function calling for LLM-based agents.

    The ``risk`` field classifies the tool for the fail-closed authorization
    layer (see ``signal_gating.security``). Tools registered without an
    explicit risk default to ``RiskLevel.UNKNOWN``, which gates as
    DESTRUCTIVE: unclassified tools never auto-execute.
    """

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)
    fn: ToolFn | None = field(default=None, repr=False)
    risk: RiskLevel = RiskLevel.UNKNOWN
    binding_id: str = field(
        default_factory=lambda: uuid4().hex,
        init=False,
        repr=False,
        compare=False,
    )


def _matches_tool_type(value: Any, type_name: str) -> bool:
    if type_name in ("str", "string"):
        return isinstance(value, str)
    if type_name in ("int", "integer"):
        return isinstance(value, int) and not isinstance(value, bool)
    if type_name in ("float", "number"):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if type_name in ("bool", "boolean"):
        return isinstance(value, bool)
    if type_name in ("dict", "object"):
        return isinstance(value, dict)
    if type_name in ("list", "array"):
        return isinstance(value, list)
    return True


def _validate_tool_arguments(spec: ToolSpec, arguments: dict[str, Any]) -> str:
    for name in arguments:
        if name not in spec.parameters:
            return f"unexpected argument {name!r}"

    for name, meta in spec.parameters.items():
        if meta.get("required") and name not in arguments:
            return f"missing required argument {name!r}"
        if name not in arguments:
            continue
        raw_type = meta.get("type")
        if not isinstance(raw_type, str):
            continue
        if not _matches_tool_type(arguments[name], raw_type):
            got = type(arguments[name]).__name__
            return f"argument {name!r} expected {raw_type}, got {got}"

    return ""


logger = logging.getLogger("signal_gating.agent")


class AgentContext:
    """Context passed to signal handlers, providing agent capabilities without closures.

    Instead of closing over the agent variable:

        @worker.on(TaskSignal)
        async def handle(signal: TaskSignal):
            await worker.emit(ResultSignal(...))  # requires closure

    Use the context pattern:

        @worker.on(TaskSignal)
        async def handle(signal: TaskSignal, ctx: AgentContext):
            await ctx.emit(ResultSignal(...))     # no closure needed
            ctx.state["count"] = ctx.state.get("count", 0) + 1
    """

    __slots__ = ("_agent", "signal")

    def __init__(self, agent: Agent, signal: Signal) -> None:
        self._agent = agent
        self.signal = signal

    @property
    def agent_name(self) -> str:
        """Name of the agent handling the signal."""
        return self._agent.name

    @property
    def state(self) -> dict[str, Any]:
        """The agent's own dictionary. It keeps its contents from one signal to the next."""
        return self._agent.state

    async def emit(self, signal: Signal) -> None:
        """Emit a signal to all connected downstream agents."""
        await self._agent.emit(signal)

    async def reply(self, response: Signal) -> None:
        """Reply to the current signal with a correlated response."""
        await self._agent.reply(self.signal, response)

    async def request(self, signal: Signal, timeout: float = 30.0) -> Signal:
        """Emit a signal and wait for a correlated response."""
        return await self._agent.request(signal, timeout=timeout)


class DeadLetterQueue:
    """Collects signals that failed processing or were rejected by gates.

    Every production agent system needs to know what went wrong and where.
    The DLQ captures failed signals with context for debugging, replay, or alerting.
    """

    def __init__(self, max_size: int = 10000):
        self._entries: list[dict[str, Any]] = []
        self._signals: list[Signal] = []
        self._max_size = max_size

    def add(
        self,
        signal: Signal,
        reason: str,
        agent: str = "",
        error: Exception | None = None,
    ) -> None:
        """Record a signal that was not handled, with the reason. Drops the oldest when full."""
        entry: dict[str, Any] = {
            "signal_id": signal.id,
            "signal_type": signal.wire_type(),
            "trace_id": signal.trace_id,
            "agent": agent,
            "reason": reason,
            "timestamp": time.time(),
        }
        if error is not None:
            entry["error"] = f"{type(error).__name__}: {error}"
        self._entries.append(entry)
        self._signals.append(signal)
        if len(self._entries) > self._max_size:
            del self._entries[: -self._max_size]
            del self._signals[: -self._max_size]

    @property
    def entries(self) -> list[dict[str, Any]]:
        """The records, oldest first. Each says which signal, which agent, why and when."""
        return list(self._entries)

    @property
    def signals(self) -> list[Signal]:
        """Access the original signal objects for replay or inspection."""
        return list(self._signals)

    @property
    def count(self) -> int:
        """How many signals are recorded."""
        return len(self._entries)

    def drain(self) -> list[Signal]:
        """Remove and return all signals for replay. Clears the DLQ."""
        signals = list(self._signals)
        self._entries.clear()
        self._signals.clear()
        return signals

    async def replay(self, channel: Channel[Signal] | PriorityChannel[Signal]) -> int:
        """Replay all dead-lettered signals back into a channel.

        This is the agent-native recovery pattern: when signals fail,
        fix the issue, then replay them without losing any work.

        A signal is removed only after the destination accepts it. If replay
        is interrupted by backpressure, closure, or cancellation, the failed
        signal and everything after it remain available for another attempt.

        Returns the number of signals replayed.
        """
        signals = tuple(self._signals)
        replayed = 0
        try:
            for signal in signals:
                await channel.send(signal)
                replayed += 1
        finally:
            # Keep entries and signals aligned, including when send() raises.
            if replayed:
                del self._entries[:replayed]
                del self._signals[:replayed]
        return replayed

    def to_jsonl(self, path: str | Path) -> int:
        """Persist the dead-lettered signals, with failure context, as JSON Lines.

        Each line is ``{"entry": <context>, "signal": <wire envelope>}``. Because
        signals are written in their wire form, ``load_jsonl`` reconstructs them
        as their original types. This is the durability half of recovery: persist
        on shutdown (or on a schedule), survive a crash or redeploy, then reload
        and ``replay``. Returns the number of records written.
        """
        out = Path(path)
        with out.open("w", encoding="utf-8") as f:
            for entry, signal in zip(self._entries, self._signals):
                record = {"entry": entry, "signal": signal.to_wire()}
                f.write(json.dumps(record, default=str) + "\n")
        return len(self._signals)

    def load_jsonl(self, path: str | Path, *, strict: bool = True) -> int:
        """Load dead-lettered signals from a JSONL file, appending to this queue.

        Reconstructs each signal as its original type via the registry, so the
        reloaded signals dispatch to the same handlers on ``replay``. Import the
        modules that define your signal types before loading so they are
        registered; with ``strict=True`` (default) an unknown type raises
        ``UnknownSignalType`` rather than silently degrading to a base ``Signal``.
        Honors ``max_size``, keeping the most recent entries. Returns the count
        loaded.
        """
        src = Path(path)
        loaded = 0
        with src.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                signal = Signal.from_wire(record["signal"], strict=strict)
                self._entries.append(record.get("entry", {}))
                self._signals.append(signal)
                loaded += 1
        if len(self._entries) > self._max_size:
            del self._entries[: -self._max_size]
            del self._signals[: -self._max_size]
        return loaded

    def clear(self) -> None:
        """Forget every recorded signal."""
        self._entries.clear()
        self._signals.clear()


class _Waiter:
    """A mesh call waiting for one agent's reply, and why the reply may not come."""

    __slots__ = ("fail", "note")

    def __init__(self, fail: Callable[[Exception], None]) -> None:
        self.fail = fail
        self.note = ""


class Agent:
    """An autonomous entity that processes signals through gates.

    Agents are the primary actors in the Signal Gating Protocol. They:
    - Receive signals through an inbox channel
    - Apply gates to filter/transform incoming signals
    - Run middleware pipeline on each signal
    - Dispatch signals to registered handlers
    - Emit new signals to connected agents
    - Track state across processing cycles
    - Auto-restart on failure (supervision)
    - Route failed signals to dead letter queue

    Usage:
        agent = Agent("worker")

        @agent.on(TaskSignal)
        async def handle_task(signal: TaskSignal) -> None:
            result = await do_work(signal.task)
            await agent.emit(ResultSignal(result=result))

        async with mesh:
            await agent.emit(TaskSignal(task="build"))
    """

    def __init__(
        self,
        name: str,
        gates: list[Gate] | None = None,
        buffer_size: int = 1000,
        max_restarts: int = 3,
        restart_delay: float = 1.0,
        priority_inbox: bool = False,
    ):
        self.name = name
        self.gates = gates or []
        self._buffer_size = buffer_size
        self._priority_inbox = priority_inbox
        self.inbox: Channel[Signal] | PriorityChannel[Signal] = self._make_inbox()
        self._handlers: dict[type[Signal], list[Handler]] = {}
        self._middleware: list[Middleware] = []
        self._outbox: list[Callable[[Signal], Coroutine[Any, Any, None]]] = []
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._starting = False
        self._processing = False
        # Signals whose gates released the loop and are still settling
        # (see Gate.debounce). Handlers still run one at a time.
        self._released: set[asyncio.Task[None]] = set()
        self._dispatch_lock = asyncio.Lock()
        self._processed_count = 0
        self._rejected_count = 0
        self._error_count = 0
        self._gate_error_count = 0
        self._restart_count = 0
        self._warned_unconnected = False
        self._warned_unhandled: set[type[Signal]] = set()

        # Agent state: persistent memory across signal processing cycles
        self.state: dict[str, Any] = {}

        # Supervision
        self._max_restarts = max_restarts
        self._restart_delay = restart_delay

        # Dead letter queue
        self.dead_letters = DeadLetterQueue()

        # Tracer (set by mesh or manually)
        self._tracer: Tracer | None = None

        # Lifecycle hooks
        self._on_start_hooks: list[LifecycleHook] = []
        self._on_stop_hooks: list[LifecycleHook] = []
        self._on_error_hooks: list[ErrorHook] = []

        # Request/response pending futures
        self._pending_requests: dict[str, asyncio.Future[Signal]] = {}
        # Mesh calls waiting for this agent to reply, by correlation ID.
        self._waiting: dict[str, _Waiter] = {}

        # Tool registry: agent-native function calling
        self._tools: dict[str, ToolSpec] = {}

        # Per-handler cache of "does this handler want an AgentContext?".
        # Computed once at registration; avoids per-signal inspect calls.
        self._handler_wants_ctx: dict[Handler, bool] = {}

    def _make_inbox(self) -> Channel[Signal] | PriorityChannel[Signal]:
        """Create a fresh inbox channel."""
        if self._priority_inbox:
            return PriorityChannel(Signal, buffer_size=self._buffer_size)
        return Channel(Signal, buffer_size=self._buffer_size)

    def set_tracer(self, tracer: Tracer) -> None:
        """Attach a tracer for observability. Called by Mesh or manually."""
        self._tracer = tracer

    @property
    def running(self) -> bool:
        """Whether the agent has been started and not stopped."""
        return self._running

    @property
    def busy(self) -> bool:
        """True while a signal is mid-processing (popped from the inbox but
        not yet fully handled). Used by drain logic: an empty inbox does not
        mean the agent is idle."""
        return self._processing or bool(self._released)

    @property
    def healthy(self) -> bool:
        """Quick health check: is the agent running and not over-erroring?"""
        if not self._running:
            return False
        if self._restart_count > self._max_restarts:
            return False
        return True

    def health(self) -> dict[str, Any]:
        """Detailed health status for monitoring and readiness probes.

        ``error_rate`` is the share of admitted or unreadable signals whose gate
        or handler raised. A gate that always raises reports 1.0.
        """
        attempts = self._processed_count + self._gate_error_count
        return {
            "name": self.name,
            "healthy": self.healthy,
            "running": self._running,
            "restarts": self._restart_count,
            "max_restarts": self._max_restarts,
            "error_count": self._error_count,
            "dead_letters": self.dead_letters.count,
            "inbox_depth": self.inbox.pending,
            "error_rate": self._error_count / attempts if attempts else 0.0,
        }

    @property
    def stats(self) -> dict[str, Any]:
        """Counts since the agent was created, such as processed, rejected, errors and pending."""
        return {
            "name": self.name,
            "running": self._running,
            "processed": self._processed_count,
            "rejected": self._rejected_count,
            "errors": self._error_count,
            "restarts": self._restart_count,
            "pending": self.inbox.pending,
            "dead_letters": self.dead_letters.count,
            "handlers": {t.__name__: len(h) for t, h in self._handlers.items()},
        }

    def on(self, signal_type: type[T]) -> Callable[[Handler], Handler]:
        """Register a handler for a signal type.

            @agent.on(TaskSignal)
            async def handle(signal: TaskSignal) -> None:
                ...

        It also receives subclasses of ``signal_type``. Add a second parameter
        annotated ``AgentContext`` to reply or emit from the handler. A plain
        ``def`` works too, but holds up every other agent while it runs.
        """

        def decorator(fn: Handler) -> Handler:
            self._register_handler(signal_type, fn)
            return fn

        return decorator

    def on_any(self, fn: Handler) -> Handler:
        """Register a handler for all signal types."""
        self._register_handler(Signal, fn)
        return fn

    def once(self, signal_type: type[T]) -> Callable[[Handler], Handler]:
        """Register a handler that fires only once, then auto-removes itself.

            @agent.once(StartupSignal)
            async def handle(signal: StartupSignal):
                print("First signal received. Won't fire again.")
        """

        def decorator(fn: Handler) -> Handler:
            wants_ctx = self._detect_wants_context(fn)

            async def wrapper(*args: Any, **kwargs: Any) -> Any:
                # Remove before invoking: "once" means at most once, even if
                # the handler raises and the signal is dead-lettered.
                handlers = self._handlers.get(signal_type, [])
                if wrapper in handlers:
                    handlers.remove(wrapper)
                self._handler_wants_ctx.pop(wrapper, None)
                result = fn(*args, **kwargs)
                return await result if inspect.isawaitable(result) else result

            wrapper.__wrapped__ = fn  # type: ignore[attr-defined]
            self._handlers.setdefault(signal_type, []).append(wrapper)
            # Wrapper inherits the wrapped handler's context preference.
            self._handler_wants_ctx[wrapper] = wants_ctx
            return fn

        return decorator

    def _register_handler(self, signal_type: type[Signal], fn: Handler) -> None:
        """Internal: register a handler and cache its context preference."""
        self._handlers.setdefault(signal_type, []).append(fn)
        self._handler_wants_ctx[fn] = self._detect_wants_context(fn)

    def on_start(self, fn: LifecycleHook) -> LifecycleHook:
        """Register a hook called when the agent starts.

            @agent.on_start
            async def setup():
                agent.state["db"] = await connect_db()
        """
        self._on_start_hooks.append(fn)
        return fn

    def on_stop(self, fn: LifecycleHook) -> LifecycleHook:
        """Register a hook called when the agent stops.

            @agent.on_stop
            async def cleanup():
                await agent.state["db"].close()
        """
        self._on_stop_hooks.append(fn)
        return fn

    def on_error(self, fn: ErrorHook) -> ErrorHook:
        """Register a hook called when a gate or handler raises.

        Error hooks receive the signal and exception, enabling custom error
        handling like alerting, retry logic, or signal rerouting. Hooks run
        AFTER the signal is added to the dead letter queue.

        Supports both sync and async hooks.

            @agent.on_error
            async def handle_error(signal: Signal, error: Exception):
                await alert_service.notify(f"Failed: {error}")
        """
        self._on_error_hooks.append(fn)
        return fn

    async def request(self, signal: Signal, timeout: float = 30.0) -> Signal:
        """Emit a signal and wait for a correlated response.

        This is the agent request/response pattern. The signal is tagged with a
        correlation ID. When a response with a matching correlation ID arrives
        in this agent's inbox, the future resolves.

        Requires a return path in the mesh (bidirectional connection).

            response = await planner.request(
                TaskSignal(task="analyze data"), timeout=5.0
            )
        """
        cid = uuid4().hex
        request_signal = signal.evolve(correlation_id=cid)
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Signal] = loop.create_future()
        self._pending_requests[cid] = future

        async def operation() -> Signal:
            await self.emit(request_signal)
            return await future

        try:
            return await asyncio.wait_for(operation(), timeout=timeout)
        except asyncio.TimeoutError as error:
            raise asyncio.TimeoutError(
                f"Agent {self.name!r} got no reply within {timeout:g}s. The other agent must "
                "call reply() and be connected back to this one."
            ) from error
        finally:
            self._pending_requests.pop(cid, None)

    async def reply(self, original: Signal, response: Signal) -> None:
        """Reply to a request signal with a correlated response.

        The response signal inherits the correlation ID from the original,
        enabling the requesting agent to match it. Correlated replies also keep
        the original trace lineage and record the request as their parent.

            @worker.on(TaskSignal)
            async def handle(signal: TaskSignal):
                result = await process(signal.task)
                await worker.reply(signal, ResultSignal(result=result))
        """
        if original.correlation_id:
            reply_signal = response.evolve(
                correlation_id=original.correlation_id,
                trace_id=original.trace_id,
                parent_id=original.id,
            )
            await self.emit(reply_signal)
        else:
            await self.emit(response)

    def use(self, middleware: Middleware) -> None:
        """Add middleware to the processing pipeline.

        Middleware wraps signal dispatch, enabling cross-cutting concerns:

            async def logging_middleware(signal, next_fn):
                print(f"Processing: {signal}")
                result = await next_fn(signal)
                print(f"Done: {signal}")
                return result

            agent.use(logging_middleware)
        """
        self._middleware.append(middleware)

    async def emit(self, signal: Signal) -> None:
        """Emit a signal to all connected downstream agents.

        With no connections the signal goes nowhere, and the first time that
        happens is logged as a warning. If one agent cannot take the signal, the
        others still get it, and then the first error is raised.

        Raises:
            ChannelFull: If a downstream agent's inbox is full.
        """
        if not self._outbox and not self._warned_unconnected:
            self._warned_unconnected = True
            logger.warning(
                "Agent '%s' emitted %s but has no connections, so nothing received it. "
                "Connect it with mesh.connect().",
                self.name,
                type(signal).__name__,
            )
        tagged = signal.with_source(self.name) if not signal.source else signal
        # Snapshot the outbox: connect/disconnect can mutate it concurrently
        # (e.g. while we're awaiting a slow downstream send). Iterating the
        # live list would skip or double-deliver entries.
        failure: Exception | None = None
        for send_fn in tuple(self._outbox):
            try:
                await send_fn(tagged)
            except Exception as error:
                if failure is None:
                    failure = error
                else:
                    logger.error("Agent '%s' could not deliver a signal: %s", self.name, error)
        if failure is not None:
            raise failure

    async def emit_many(self, signals: list[Signal]) -> None:
        """Emit multiple signals concurrently.

        Uses asyncio.gather for true parallel emission. All signals are sent
        to all downstream agents simultaneously instead of sequentially.
        Essential for high-throughput agent patterns like fan-out and map operations.
        """
        if signals:
            await asyncio.gather(*(self.emit(signal) for signal in signals))

    async def _apply_gates(
        self, signal: Signal, admitted: list[Callable[[], None]]
    ) -> Signal | None:
        """Apply all gates in order. Record a signal one of them stops and return None."""
        current = signal
        for gate in self.gates:
            start = time.monotonic()
            try:
                result = await gate.process(current)
            except Exception as e:
                # Fail closed: the signal is dropped and recorded, never dispatched.
                self._gate_error_count += 1
                self._trace(signal, gate.name, "error", start)
                _forget(admitted)
                await self._record_failure(signal, "gate_error", e)
                # The cause stays in the dead-letter queue. It may hold what a gate looked up.
                if not isinstance(signal, ToolCallSignal):
                    self._fail_request(signal, f"its gate {gate.name!r} failed")
            else:
                self._trace(signal, gate.name, "rejected" if result is None else "passed", start)
                if result is not None:
                    current = result
                    continue
                self._rejected_count += 1
                self.dead_letters.add(signal, "gate_rejected", self.name)
                self._note(signal, f"its gate {gate.name!r} stopped the request")
            await self._refuse_tool_call(signal, gate.name)
            return None
        return current

    def _note(self, signal: Signal, note: str) -> None:
        """Keep the reason a request may time out."""
        waiter = self._waiting.get(signal.correlation_id)
        if waiter is not None:
            waiter.note = note

    def _fail_request(self, signal: Signal, reason: str, cause: Exception | None = None) -> None:
        """End the wait for a reply that will not come."""
        waiter = self._waiting.get(signal.correlation_id)
        if waiter is not None:
            error = RequestError(self.name, reason)
            error.__cause__ = cause
            waiter.fail(error)

    async def _refuse_tool_call(self, signal: Signal, gate: str) -> None:
        """Answer a tool call no handler will see, so its caller does not wait in vain."""
        if not isinstance(signal, ToolCallSignal) or not signal.correlation_id:
            return
        try:
            await self.reply(
                signal,
                ToolResultSignal(tool_name=signal.tool_name, error=f"blocked by gate {gate!r}"),
            )
        except Exception as e:
            logger.error("Agent '%s' could not answer a blocked call: %s", self.name, e)

    def _trace(self, signal: Signal, gate: str, action: str, start: float) -> None:
        if self._tracer is not None:
            self._tracer.record(
                trace_id=signal.trace_id,
                signal_id=signal.id,
                agent=self.name,
                gate=gate,
                action=action,
                duration_ms=(time.monotonic() - start) * 1000,
            )

    async def _dispatch(self, signal: Signal) -> None:
        """Dispatch a signal to matching handlers, with middleware."""
        dispatched = False
        # Snapshot: a `once` handler removes itself mid-dispatch, and handlers
        # may (un)register handlers. Iterating live structures would skip a
        # handler or raise on mutation.
        for signal_type, handlers in list(self._handlers.items()):
            if isinstance(signal, signal_type):
                for handler in tuple(handlers):
                    await self._run_handler_with_middleware(handler, signal)
                dispatched = True

        kind = type(signal)
        if dispatched:
            self._note(signal, "its handler finished without a reply")
        else:
            self._fail_request(signal, f"no handler for {kind.__name__}")
        if not dispatched and not kind._handler_optional and kind not in self._warned_unhandled:
            self._warned_unhandled.add(kind)
            logger.warning(
                "Agent '%s' has no handler for %s, so it was ignored. "
                "Add one with @agent.on(%s), or drop it with a gate.",
                self.name,
                kind.__name__,
                kind.__name__,
            )

    @staticmethod
    def _detect_wants_context(handler: Handler) -> bool:
        """Inspect a handler's signature once to see if it expects AgentContext."""
        try:
            fn = getattr(handler, "__wrapped__", handler)
            sig = inspect.signature(fn)
            params = list(sig.parameters.values())
            if len(params) < 2:
                return False
            try:
                hints = get_type_hints(fn)
            except Exception:
                hints = getattr(fn, "__annotations__", {})
            for param in params[1:]:
                ann = hints.get(param.name)
                if ann is AgentContext:
                    return True
                if isinstance(ann, str) and ann == "AgentContext":
                    return True
            return False
        except (ValueError, TypeError):
            return False

    async def _run_handler_with_middleware(
        self, handler: Handler, signal: Signal
    ) -> None:
        """Execute a single handler wrapped in the middleware chain."""

        wants_ctx = self._handler_wants_ctx.get(handler)
        if wants_ctx is None:
            # Defensive: handler registered through an internal path. Compute once.
            wants_ctx = self._detect_wants_context(handler)
            self._handler_wants_ctx[handler] = wants_ctx

        async def call_handler(sig: Signal) -> Signal | None:
            if wants_ctx:
                ctx = AgentContext(self, sig)
                result = handler(sig, ctx)
            else:
                result = handler(sig)
            if inspect.isawaitable(result):
                await result
            return sig

        chain: NextFn = call_handler
        for mw in reversed(self._middleware):
            outer_chain = chain

            async def make_chain(
                s: Signal, _mw: Middleware = mw, _next: NextFn = outer_chain
            ) -> Signal | None:
                return await _mw(s, _next)

            chain = make_chain

        await chain(signal)

    async def _process(self, signal: Signal) -> None:
        """Gate one signal, then dispatch it if every gate passes it."""
        start = time.monotonic()
        admitted: list[Callable[[], None]] = []
        with _collect_admitted(admitted):
            gated = await self._apply_gates(signal, admitted)
        if gated is None:
            return

        self._processed_count += 1
        # Only gates may release the loop; a handler's own waits must not.
        _release_caller.set(None)
        async with self._dispatch_lock:
            try:
                await self._dispatch(gated)
            except BaseException as e:
                _forget(admitted)
                if not isinstance(e, Exception):
                    raise
                await self._record_failure(gated, "handler_error", e)
                self._fail_request(gated, f"request failed: {type(e).__name__}: {e}", e)
                return

        self._trace(signal, "dispatch", "processed", start)

    async def _record_failure(self, signal: Signal, reason: str, error: Exception) -> None:
        """Dead-letter a signal whose gate or handler raised, then run error hooks."""
        self._error_count += 1
        self.dead_letters.add(signal, reason, self.name, error)
        logger.error("Agent '%s' %s: %s", self.name, reason, error, exc_info=error)
        for hook in self._on_error_hooks:
            try:
                result = hook(signal, error)
                if isawaitable(result):
                    await result
            except Exception as hook_err:
                logger.error(
                    "Agent '%s' on_error hook failed: %s",
                    self.name, hook_err, exc_info=True,
                )

    async def _admit(self, signal: Signal) -> None:
        """Process a signal, but move on early if a gate releases the loop.

        A gate that waits for later signals (``Gate.debounce``) releases the
        loop first, so the rest of a queued burst can reach it. Everything
        before the release still runs one signal at a time, in arrival order.
        """
        released = asyncio.get_running_loop().create_future()

        def release() -> None:
            if not released.done():
                released.set_result(None)

        token = _release_caller.set(release)
        try:
            task = asyncio.create_task(self._process(signal))
        finally:
            _release_caller.reset(token)
        task.add_done_callback(lambda _: release())

        try:
            await released
        except asyncio.CancelledError:
            task.cancel()
            raise
        if task.done():
            task.result()
            return
        self._released.add(task)
        task.add_done_callback(self._released.discard)

    async def _run_loop(self) -> None:
        """Main processing loop."""
        self._running = True
        try:
            async for signal in self.inbox:
                # The signal is out of the inbox but not yet handled; flag it
                # so drain logic doesn't mistake an empty inbox for idleness.
                self._processing = True
                try:
                    # Request/response: a reply we are actively awaiting resolves
                    # its pending future directly, BEFORE gates. A reply you
                    # explicitly requested must not be subject to inbox-admission
                    # gates (e.g. a by_priority gate would otherwise silently
                    # dead-letter the reply and hang request() until timeout).
                    if signal.correlation_id:
                        future = self._pending_requests.pop(signal.correlation_id, None)
                        if future is not None and not future.done():
                            future.set_result(signal)
                            self._processed_count += 1
                            continue

                    if self.gates:
                        await self._admit(signal)
                    else:
                        await self._process(signal)
                finally:
                    self._processing = False
            # Inbox closed: let released signals finish before the loop exits.
            # wait(), not gather(): cancelling a gather cancels its children, which
            # recurses when a released handler is itself awaiting stop().
            if self._released:
                await asyncio.wait(self._released)
        except asyncio.CancelledError:
            for task in tuple(self._released):
                task.cancel()
            raise
        except Exception as e:
            if self._running:
                logger.error("Agent '%s' loop error: %s", self.name, e, exc_info=True)
                raise  # Propagate to _supervised_loop for restart
        finally:
            self._running = False

    async def start(self) -> None:
        """Start the agent's processing loop with supervision.

        Idempotent: returns immediately if the agent is already running.
        Restartable: if a previous run exited (cleanly or via max restarts),
        the task slot is cleared, the restart counter is reset, and a fresh
        inbox is created if the prior one was closed.
        """
        # Already running, or another start() is mid-flight (async on_start
        # hooks yield control; without the guard, concurrent starts would
        # each spawn a loop task and double-consume the inbox).
        if self._task is not None and not self._task.done():
            return
        if self._starting:
            return
        # Previous run finished. Collect it before starting fresh so that
        # exceptions don't get silently buried in the task object.
        if self._task is not None and self._task.done():
            self._task = None
        self._restart_count = 0
        if self.inbox.closed:
            self.inbox = self._make_inbox()
        self._starting = True
        try:
            for hook in self._on_start_hooks:
                try:
                    result = hook()
                    if isawaitable(result):
                        await result
                except Exception as e:
                    logger.error(
                        "Agent '%s' on_start hook failed: %s", self.name, e, exc_info=True
                    )
                    raise AgentError(self.name, f"on_start hook failed: {e}") from e
            self._task = asyncio.create_task(
                self._supervised_loop(), name=f"agent:{self.name}"
            )
        finally:
            self._starting = False

    async def _supervised_loop(self) -> None:
        """Run the processing loop with automatic restart on failure.

        Uses exponential backoff: each restart waits longer than the last,
        preventing thundering-herd restarts in production systems.
        """
        current_delay = self._restart_delay
        while self._restart_count <= self._max_restarts:
            try:
                await self._run_loop()
                return  # Clean exit (channel closed)
            except Exception as e:
                self._restart_count += 1
                if self._restart_count > self._max_restarts:
                    logger.error(
                        "Agent '%s' exceeded max restarts (%d). Shutting down.",
                        self.name,
                        self._max_restarts,
                    )
                    return
                logger.warning(
                    "Agent '%s' crashed (%s), restarting (%d/%d) in %.1fs...",
                    self.name,
                    e,
                    self._restart_count,
                    self._max_restarts,
                    current_delay,
                )
                await asyncio.sleep(current_delay)
                current_delay *= 2  # Exponential backoff

    async def stop(self, timeout: float = 5.0) -> None:
        """Stop the agent gracefully.

        Closes the inbox so the run loop drains and exits. If the loop does
        not exit within ``timeout`` seconds, it is cancelled and we wait for
        cancellation to fully propagate before returning. The agent is left
        in a clean restartable state.
        """
        self._running = False
        self.inbox.close()
        task = self._task
        if task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
            except asyncio.TimeoutError:
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
            except asyncio.CancelledError:
                # Outer caller cancelled us. Propagate after best-effort cleanup.
                if not task.done():
                    task.cancel()
                raise
            except Exception:
                # Loop raised; we still consider the agent stopped.
                pass
            self._task = None
        for hook in self._on_stop_hooks:
            try:
                result = hook()
                if isawaitable(result):
                    await result
            except Exception as e:
                logger.error(
                    "Agent '%s' on_stop hook failed: %s", self.name, e, exc_info=True
                )

    # --- Tool Registry ---

    def tool(
        self,
        name: str | None = None,
        description: str = "",
        risk: RiskLevel | None = None,
    ) -> Callable[[ToolFn], ToolFn]:
        """Register a function as a tool that other agents can discover and call.

        Tools let agents expose structured capabilities that other agents
        (or LLMs) can discover and invoke. When a tool is registered, the agent
        automatically handles ToolCallSignal for that tool name, executes the
        function, and replies with a ToolResultSignal.

        Supports both sync and async tool functions. Async tools execute on the
        event loop; sync tools execute in a worker thread so blocking work does
        not stall the rest of the mesh. As with ``asyncio.to_thread``, cancelling
        a call cannot stop synchronous work that has already started.

            @worker.tool(description="Analyze data and return insights")
            async def analyze(data: str, depth: int = 1) -> dict:
                return {"insights": await run_analysis(data, depth)}

            # Other agents can discover and call this tool:
            tools = worker.list_tools()
            result = await mesh.call_tool(worker, "analyze", data="revenue Q4")

        Args:
            name: Tool name (defaults to function name).
            description: Human-readable description of what the tool does.
            risk: Explicit risk classification. When omitted, the tool is
                classified as RiskLevel.UNKNOWN, which gates as DESTRUCTIVE
                under fail-closed policy. Declare it.

        Returns:
            Decorator that registers the function as a tool.

        Raises:
            ValueError: If the agent already has a tool with the same name.
        """
        agent = self

        def decorator(fn: ToolFn) -> ToolFn:
            tool_name = name or fn.__name__
            if tool_name in agent._tools:
                raise ValueError(
                    f"Tool {tool_name!r} is already registered on agent {agent.name!r}; "
                    "tool names cannot be rebound"
                )
            # Extract parameter schema from function signature
            sig = inspect.signature(fn)
            params: dict[str, Any] = {}
            try:
                hints = get_type_hints(fn)
            except Exception:
                hints = getattr(fn, "__annotations__", {})
            for pname, param in sig.parameters.items():
                param_info: dict[str, Any] = {}
                if pname in hints:
                    ann = hints[pname]
                    param_info["type"] = getattr(ann, "__name__", str(ann))
                if param.default is not inspect.Parameter.empty:
                    param_info["default"] = param.default
                param_info["required"] = param.default is inspect.Parameter.empty
                params[pname] = param_info

            spec = ToolSpec(
                name=tool_name,
                description=description or (fn.__doc__ or "").strip(),
                parameters=params,
                fn=fn,
                risk=risk if risk is not None else RiskLevel.UNKNOWN,
            )
            agent._tools[tool_name] = spec

            # Auto-register handler for ToolCallSignal if not already present
            if ToolCallSignal not in agent._handlers:
                @agent.on(ToolCallSignal)
                async def _handle_tool_call(
                    signal: ToolCallSignal, ctx: AgentContext,
                ) -> None:
                    tool = agent._tools.get(signal.tool_name)
                    if tool is None:
                        await ctx.reply(ToolResultSignal(
                            tool_name=signal.tool_name,
                            error=f"Unknown tool: {signal.tool_name}",
                        ))
                        return
                    if (
                        signal.expected_binding_id
                        and tool.binding_id != signal.expected_binding_id
                    ):
                        await ctx.reply(ToolResultSignal(
                            tool_name=signal.tool_name,
                            error=f"Tool binding changed: {signal.tool_name}",
                        ))
                        return
                    if tool.fn is None:
                        await ctx.reply(ToolResultSignal(
                            tool_name=signal.tool_name,
                            error=f"Unknown tool: {signal.tool_name}",
                        ))
                        return
                    arguments: dict[str, Any] = deep_thaw(signal.arguments)
                    validation_error = _validate_tool_arguments(tool, arguments)
                    if validation_error:
                        await ctx.reply(ToolResultSignal(
                            tool_name=signal.tool_name,
                            error=f"Invalid arguments: {validation_error}",
                        ))
                        return
                    try:
                        if inspect.iscoroutinefunction(tool.fn):
                            result = await tool.fn(**arguments)
                        else:
                            result = await asyncio.to_thread(
                                tool.fn, **arguments
                            )
                            # Async callable objects are not always recognized by
                            # iscoroutinefunction; preserve support for those.
                            if isawaitable(result):
                                result = await result
                        await ctx.reply(ToolResultSignal(
                            tool_name=signal.tool_name,
                            result=result,
                        ))
                    except Exception as e:
                        await ctx.reply(ToolResultSignal(
                            tool_name=signal.tool_name,
                            error=f"{type(e).__name__}: {e}",
                        ))

            return fn

        return decorator

    def list_tools(self) -> list[ToolSpec]:
        """List all tools exposed by this agent.

        Returns tool specifications that can be used by LLMs for tool selection,
        by other agents for capability discovery, or by orchestrators for
        building dynamic workflows.

            tools = agent.list_tools()
            for tool in tools:
                print(f"{tool.name}: {tool.description}")
                print(f"  params: {tool.parameters}")
        """
        return list(self._tools.values())

    def get_tool(self, name: str) -> ToolSpec | None:
        """Get a specific tool spec by name."""
        return self._tools.get(name)

    def tools_schema(self) -> list[dict[str, Any]]:
        """Export all tools as an SGP-native JSON-serializable schema.

        Each tool's parameter types and descriptions are extracted from the
        function signature and docstring. For OpenAI-compatible function-tool
        schemas, construct a ``MeshToolProvider`` with an explicit allowlist.

            # Inspect tools exposed by this agent
            schema = agent.tools_schema()
        """
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
            }
            for spec in self._tools.values()
        ]

    def _add_output(self, send_fn: Callable[[Signal], Coroutine[Any, Any, None]]) -> None:
        """Internal: register an output destination."""
        self._outbox.append(send_fn)

    def _remove_outputs(
        self, *, target: str | None = None, tag: str | None = None
    ) -> int:
        """Internal: remove output destinations by target name or tag.

        Only RouteFn-wrapped outputs carry metadata; plain callables are kept.
        Returns the number of removed entries.
        """
        from signal_gating.mesh import RouteFn

        def should_remove(fn: Any) -> bool:
            if not isinstance(fn, RouteFn):
                return False
            if target is not None and fn.target == target:
                return True
            if tag is not None and fn.tag == tag:
                return True
            return False

        before = len(self._outbox)
        self._outbox = [fn for fn in self._outbox if not should_remove(fn)]
        return before - len(self._outbox)

    def __repr__(self) -> str:
        n_handlers = sum(len(h) for h in self._handlers.values())
        return (
            f"Agent({self.name!r}, gates={len(self.gates)}, handlers={n_handlers})"
        )
