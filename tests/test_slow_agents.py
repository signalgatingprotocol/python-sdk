"""One agent falling behind must not cost the others a signal."""

from __future__ import annotations

import asyncio

import pytest

from signal_gating import Agent, ChannelFull, Gate, Mesh, Signal


class Alert(Signal):
    name: str


class Busy(Agent):
    """Holds its first signal until released, so its inbox fills up."""

    def __init__(self, name: str, buffer_size: int, *gates: Gate) -> None:
        super().__init__(name, gates=list(gates), buffer_size=buffer_size)
        self.release = asyncio.Event()
        self.got: list[str] = []

        @self.on(Alert)
        async def handle(alert: Alert) -> None:
            await self.release.wait()
            self.got.append(alert.name)


def _collector(name: str) -> tuple[Agent, list[str]]:
    agent, got = Agent(name), []

    @agent.on(Alert)
    async def handle(alert: Alert) -> None:
        got.append(alert.name)

    return agent, got


async def _fill(mesh: Mesh, busy: Busy) -> None:
    await mesh.inject(busy, Alert(name="held"))
    while busy.inbox.pending:
        await asyncio.sleep(0)
    await mesh.inject(busy, Alert(name="queued"))


async def test_a_full_agent_does_not_keep_a_signal_from_the_others() -> None:
    source, busy, (pager, paged) = Agent("source"), Busy("archiver", 1), _collector("pager")
    mesh = Mesh([source, busy, pager])
    mesh.connect(source, busy)
    mesh.connect(source, pager)
    async with mesh:
        await _fill(mesh, busy)
        with pytest.raises(ChannelFull, match="'archiver' is full"):
            await source.emit(Alert(name="payments down"))
        busy.release.set()
        await asyncio.wait_for(mesh.wait_idle(), 5)
    assert paged == ["payments down"]
    assert busy.got == ["held", "queued"]


async def test_a_full_subscriber_does_not_keep_a_signal_from_the_others() -> None:
    busy, (pager, paged) = Busy("archiver", 1), _collector("pager")
    mesh = Mesh([busy, pager])
    mesh.create_topic("alerts")
    mesh.subscribe(busy, "alerts")
    mesh.subscribe(pager, "alerts")
    async with mesh:
        await _fill(mesh, busy)
        with pytest.raises(ChannelFull, match="'archiver' is full"):
            await mesh.publish("alerts", Alert(name="payments down"))
        busy.release.set()
        await asyncio.wait_for(mesh.wait_idle(), 5)
    assert paged == ["payments down"]


async def test_a_gate_on_the_connection_keeps_noise_out_of_the_inbox() -> None:
    """The advice the error gives has to work."""
    source, busy = Agent("source"), Busy("on-call", 2)
    mesh = Mesh([source, busy])
    mesh.connect(source, busy, gate=Gate.by_priority(7))
    async with mesh:
        await source.emit(Alert(name="login errors", priority=9))
        for number in range(50):
            await source.emit(Alert(name=f"noise-{number}", priority=1))
        await source.emit(Alert(name="payments down", priority=9))
        busy.release.set()
        await asyncio.wait_for(mesh.wait_idle(), 5)
    assert busy.got == ["login errors", "payments down"]


async def test_the_first_error_is_the_one_raised() -> None:
    source, (pager, paged) = Agent("source"), _collector("pager")

    async def broken(error: str) -> None:
        raise RuntimeError(error)

    mesh = Mesh([source, pager])
    source._outbox.append(lambda _: broken("first"))
    mesh.connect(source, pager)
    source._outbox.append(lambda _: broken("second"))
    async with mesh:
        with pytest.raises(RuntimeError, match="first"):
            await source.emit(Alert(name="payments down"))
        await asyncio.wait_for(mesh.wait_idle(), 5)
    assert paged == ["payments down"]
