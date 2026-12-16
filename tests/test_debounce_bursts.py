"""An agent's debounce gate coalesces bursts that are already queued."""

from __future__ import annotations

import asyncio
import time

import pytest

from signal_gating import Agent, Gate, Signal


def debounced_agent(seconds: float) -> tuple[Agent, list[int]]:
    agent = Agent("debounced", gates=[Gate.debounce(seconds)])
    seen: list[int] = []

    @agent.on(Signal)
    async def handle(signal: Signal) -> None:
        seen.append(signal.priority)

    return agent, seen


async def test_queued_burst_dispatches_only_the_last_signal() -> None:
    agent, seen = debounced_agent(0.05)
    for priority in range(1, 11):
        await agent.inbox.send(Signal(priority=priority))

    started = time.monotonic()
    await agent.start()
    while not seen:
        await asyncio.sleep(0.005)
    elapsed = time.monotonic() - started
    await agent.stop()

    assert seen == [10]
    assert elapsed < 0.25
    assert agent.stats["rejected"] == 9
    assert agent.dead_letters.count == 9


async def test_bursts_separated_by_quiet_each_dispatch_once() -> None:
    agent, seen = debounced_agent(0.03)
    await agent.start()
    for burst in (range(1, 6), range(6, 11)):
        for priority in burst:
            await agent.inbox.send(Signal(priority=priority))
        await asyncio.sleep(0.15)
    await agent.stop()

    assert seen == [5, 10]


async def test_agent_is_busy_while_a_debounced_signal_waits() -> None:
    agent, seen = debounced_agent(0.1)
    await agent.start()
    await agent.inbox.send(Signal(priority=1))
    await asyncio.sleep(0.02)

    assert agent.busy
    assert seen == []

    await asyncio.sleep(0.15)
    assert not agent.busy
    assert seen == [1]
    await agent.stop()


async def test_stop_delivers_the_waiting_signal() -> None:
    agent, seen = debounced_agent(0.05)
    await agent.start()
    for priority in range(1, 4):
        await agent.inbox.send(Signal(priority=priority))
    await asyncio.sleep(0)
    await agent.stop()

    assert seen == [3]


async def test_gates_before_debounce_still_run_in_arrival_order() -> None:
    order: list[int] = []
    agent = Agent(
        "ordered",
        gates=[Gate.tap(lambda s: order.append(s.priority)), Gate.debounce(0.03)],
    )
    await agent.start()
    for priority in range(1, 6):
        await agent.inbox.send(Signal(priority=priority))
    await asyncio.sleep(0.1)
    await agent.stop()

    assert order == [1, 2, 3, 4, 5]


async def test_a_handler_waiting_on_a_debounce_does_not_release_the_loop() -> None:
    downstream = Gate.debounce(0.05)
    agent = Agent("upstream", gates=[Gate(lambda s: s)])
    seen: list[int] = []

    @agent.on(Signal)
    async def handle(signal: Signal) -> None:
        await downstream.process(signal)
        seen.append(signal.priority)

    await agent.start()
    await agent.inbox.send(Signal(priority=1))
    await agent.inbox.send(Signal(priority=2))
    await asyncio.sleep(0.02)

    assert not agent._released
    await asyncio.sleep(0.2)
    await agent.stop()
    assert seen == [1, 2]


async def test_a_debounced_handler_can_stop_its_own_agent() -> None:
    agent = Agent("self-stopping", gates=[Gate.debounce(0.02)])
    stopped = asyncio.Event()

    @agent.on(Signal)
    async def handle(signal: Signal) -> None:
        await agent.stop(timeout=0.05)
        stopped.set()

    await agent.start()
    await agent.inbox.send(Signal())

    await asyncio.wait_for(stopped.wait(), timeout=2)
    await asyncio.sleep(0.05)
    assert not agent.busy


async def test_a_newer_signal_drops_the_waiting_one_at_once() -> None:
    agent, seen = debounced_agent(0.2)
    await agent.start()
    for priority in range(1, 101):
        await agent.inbox.send(Signal(priority=priority % 10))
    await asyncio.sleep(0.05)

    assert agent.stats["rejected"] == 99
    assert len(agent._released) == 1
    await agent.stop()
    assert len(seen) == 1


async def test_a_gate_failure_after_debounce_restarts_the_agent() -> None:
    calls = 0

    def fail_once(signal: Signal) -> Signal:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("gate failed")
        return signal

    agent = Agent("flaky", gates=[Gate.debounce(0.01), Gate(fail_once)], restart_delay=0.01)
    seen: list[int] = []

    @agent.on(Signal)
    async def handle(signal: Signal) -> None:
        seen.append(signal.priority)

    await agent.start()
    await agent.inbox.send(Signal(priority=1))
    await asyncio.sleep(0.1)
    assert agent.health()["restarts"] == 1  # With no further signal to wake it.

    await agent.inbox.send(Signal(priority=2))
    await asyncio.sleep(0.1)
    assert seen == [2]
    await agent.stop()


async def test_a_gate_that_always_fails_after_debounce_makes_the_agent_unhealthy() -> None:
    def fail(signal: Signal) -> Signal:
        raise RuntimeError("gate failed")

    agent = Agent(
        "broken", gates=[Gate.debounce(0.01), Gate(fail)], max_restarts=1, restart_delay=0.01
    )
    await agent.start()
    for _ in range(2):
        await agent.inbox.send(Signal())
        await asyncio.sleep(0.1)

    assert not agent.healthy
    await agent.stop()


@pytest.mark.parametrize("ticks", range(6))
async def test_the_newest_signal_wins_when_a_burst_arrives_as_a_gate_fails(ticks: int) -> None:
    bursts: list[asyncio.Task[None]] = []

    async def burst() -> None:
        for _ in range(ticks):  # Land the burst at each step of the restart.
            await asyncio.sleep(0)
        for priority in (2, 3, 4):
            await agent.inbox.send(Signal(priority=priority))

    def fail_once(signal: Signal) -> Signal:
        if not bursts:
            bursts.append(asyncio.create_task(burst()))
            raise RuntimeError("gate failed")
        return signal

    agent = Agent("flaky", gates=[Gate.debounce(0.02), Gate(fail_once)], restart_delay=0.01)
    seen: list[int] = []

    @agent.on(Signal)
    async def handle(signal: Signal) -> None:
        seen.append(signal.priority)

    await agent.start()
    await agent.inbox.send(Signal(priority=1))
    await asyncio.sleep(0.15)
    await agent.stop()

    assert seen == [4]
    assert agent.stats["rejected"] == 2
