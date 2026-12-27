"""Waiting for a mesh to go idle, or leaving it, never overtakes a signal."""

from __future__ import annotations

import asyncio

import pytest

from signal_gating import Agent, Channel, Mesh, Signal


@pytest.mark.parametrize("ticks", range(5))
async def test_wait_idle_covers_a_signal_on_its_way_to_the_agent(ticks: int) -> None:
    source, worker = Agent("source"), Agent("worker")
    handled: list[str] = []

    @worker.on(Signal)
    async def handle(signal: Signal) -> None:
        handled.append(signal.id)

    mesh = Mesh([source, worker])
    mesh.connect(source, worker)
    async with mesh:
        await asyncio.sleep(0.01)  # The worker is now blocked on an empty inbox.
        await source.emit(Signal())
        for _ in range(ticks):
            await asyncio.sleep(0)
        await mesh.wait_idle()
        assert len(handled) == 1


@pytest.mark.parametrize("ticks", range(5))
async def test_exit_delivers_what_a_handler_emits_downstream(ticks: int) -> None:
    source, relay, sink = Agent("source"), Agent("relay"), Agent("sink")
    handled: list[str] = []

    @relay.on(Signal)
    async def forward(signal: Signal) -> None:
        await relay.emit(Signal())

    @sink.on(Signal)
    async def handle(signal: Signal) -> None:
        handled.append(signal.id)

    mesh = Mesh([source, relay, sink])
    mesh.connect(source, relay)
    mesh.connect(relay, sink)
    async with mesh:
        await asyncio.sleep(0.01)
        await source.emit(Signal())
        for _ in range(ticks):
            await asyncio.sleep(0)

    assert len(handled) == 1
    assert relay.dead_letters.count == 0


async def test_a_cancelled_receive_keeps_arrival_order() -> None:
    channel: Channel[Signal] = Channel(Signal)
    receiving = asyncio.create_task(channel.receive())
    await asyncio.sleep(0)
    for priority in (1, 2, 3):
        await channel.send(Signal(priority=priority))
    receiving.cancel()
    await asyncio.gather(receiving, return_exceptions=True)

    assert [(await channel.receive()).priority for _ in range(3)] == [1, 2, 3]


async def test_send_wait_wakes_a_receiver_after_waiting_for_space() -> None:
    channel: Channel[Signal] = Channel(Signal, buffer_size=1)
    await channel.send(Signal(priority=1))
    sending = asyncio.create_task(channel.send_wait(Signal(priority=2)))
    await asyncio.sleep(0)

    assert (await channel.receive()).priority == 1
    assert (await asyncio.wait_for(channel.receive(), timeout=1)).priority == 2
    await sending
