"""A gate that raises loses one signal to the dead-letter queue, not the agent."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from signal_gating import Agent, Gate, Mesh, Signal


class Alert(Signal):
    region: str | None = None


async def until(condition: Callable[[], object]) -> None:
    async def poll() -> None:
        while not condition():
            await asyncio.sleep(0.001)

    await asyncio.wait_for(poll(), timeout=2)


def regional_agent(*gates: Gate) -> tuple[Agent, list[int]]:
    """An agent whose gate cannot read an alert that has no region."""
    agent = Agent(
        "on-call",
        gates=[*gates, Gate.filter(lambda s: s.region.startswith("us"), name="us_only")],
        max_restarts=1,
        restart_delay=0.01,
    )
    seen: list[int] = []

    @agent.on(Alert)
    async def handle(alert: Alert) -> None:
        seen.append(alert.priority)

    return agent, seen


async def test_unreadable_signals_never_stop_the_agent() -> None:
    agent, seen = regional_agent()
    async with Mesh([agent]) as mesh:
        for _ in range(20):
            await mesh.inject(agent, Alert())
        await mesh.inject(agent, Alert(region="us-east", priority=9))
        await until(lambda: seen)
        assert agent.health()["healthy"]
        assert agent.stats["restarts"] == 0

    assert seen == [9]
    assert agent.stats["errors"] == 20


async def test_a_gate_error_is_recorded_with_its_gate_and_cause() -> None:
    agent, seen = regional_agent()
    alert = Alert()
    async with Mesh([agent]) as mesh:
        await mesh.inject(agent, alert)

    assert seen == []
    (entry,) = agent.dead_letters.entries
    assert entry["reason"] == "gate_error"
    assert entry["signal_id"] == alert.id
    assert entry["error"].startswith("AttributeError")
    (span,) = mesh.tracer.get_agent_spans("on-call")
    assert (span.gate, span.action) == ("us_only", "error")


async def test_a_gate_error_reaches_on_error_hooks() -> None:
    agent, _ = regional_agent()
    caught: list[tuple[str, str]] = []

    @agent.on_error
    async def report(signal: Signal, error: Exception) -> None:
        caught.append((signal.id, type(error).__name__))

    alert = Alert()
    async with Mesh([agent]) as mesh:
        await mesh.inject(agent, alert)

    assert caught == [(alert.id, "AttributeError")]


async def test_dead_lettered_signals_replay_once_the_gate_is_fixed() -> None:
    agent, seen = regional_agent()
    async with Mesh([agent]) as mesh:
        await mesh.inject(agent, Alert(priority=8))
        await until(lambda: agent.dead_letters.count)
        agent.gates = []
        assert await agent.dead_letters.replay(agent.inbox) == 1

    assert seen == [8]


async def test_a_gate_error_behind_a_debounce_leaves_the_agent_running() -> None:
    agent, seen = regional_agent(Gate.debounce(0.01))
    async with Mesh([agent]) as mesh:
        for priority in range(1, 6):
            await mesh.inject(agent, Alert(region="us-east" if priority == 5 else None))
            await asyncio.sleep(0.03)
        assert agent.healthy
        assert agent.stats["restarts"] == 0

    assert seen == [0]
    assert [e["reason"] for e in agent.dead_letters.entries] == ["gate_error"] * 4


async def test_a_gate_that_always_fails_shows_in_the_error_rate() -> None:
    agent, _ = regional_agent()
    async with Mesh([agent]) as mesh:
        for _ in range(3):
            await mesh.inject(agent, Alert())
        await until(lambda: agent.stats["errors"] == 3)
        assert agent.health()["error_rate"] == 1.0
        await mesh.inject(agent, Alert(region="us-east"))
        await until(lambda: agent.stats["processed"] == 1)
        assert agent.health()["error_rate"] == 0.75


async def test_a_gate_that_answers_yes_or_no_is_an_error_not_a_lost_signal() -> None:
    agent = Agent("on-call", gates=[Gate(lambda s: s.priority > 5, name="urgent")])
    async with Mesh([agent]) as mesh:
        await mesh.inject(agent, Alert(priority=9))

    (entry,) = agent.dead_letters.entries
    assert entry["reason"] == "gate_error"
    assert "Gate 'urgent' returned bool" in entry["error"]
    assert "Gate.filter" in entry["error"]
