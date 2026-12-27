"""A repeat is dropped only once the first one has been handled."""

from __future__ import annotations

import asyncio

import pytest

from signal_gating import Agent, ChannelFull, Gate, Mesh, Signal


class Alert(Signal):
    service: str


ALERTS = [Alert(service=name, priority=9) for name in ("payments", "login", "queue")]


class Worker(Agent):
    """Fails every alert until ``up`` is set."""

    def __init__(self, *gates: Gate) -> None:
        super().__init__("worker", gates=list(gates))
        self.up = False
        self.tried: list[str] = []
        self.handled: list[str] = []

        @self.on(Alert)
        async def handle(alert: Alert) -> None:
            self.tried.append(alert.service)
            if not self.up:
                raise RuntimeError("database is down")
            self.handled.append(alert.service)


async def _send(mesh: Mesh, worker: Agent, alerts: list[Alert]) -> None:
    for alert in alerts:
        await mesh.inject(worker, alert)
    await asyncio.wait_for(mesh.wait_idle(), 5)


@pytest.mark.parametrize(
    "gates",
    [
        [Gate.deduplicate(60)],
        [Gate.by_priority(7) >> Gate.deduplicate(60)],
        [Gate.deduplicate(60) >> Gate.by_priority(7)],
        [Gate.deduplicate(60) & Gate.by_priority(7)],
        [Gate.timeout(Gate.deduplicate(60), 5)],
    ],
    ids=["alone", "last", "first", "and", "nested"],
)
async def test_replaying_failed_work_gets_it_done(gates: list[Gate]) -> None:
    worker = Worker(*gates)
    async with Mesh([worker]) as mesh:
        for alert in ALERTS:
            await _send(mesh, worker, [alert])
        assert worker.dead_letters.count == 3
        worker.up = True
        assert await worker.dead_letters.replay(worker.inbox) == 3
        await asyncio.wait_for(mesh.wait_idle(), 5)
    assert sorted(worker.handled) == ["login", "payments", "queue"]
    assert worker.dead_letters.count == 0


async def test_an_alert_sent_again_after_a_failure_is_handled_once() -> None:
    worker = Worker(Gate.deduplicate(60))
    async with Mesh([worker]) as mesh:
        await _send(mesh, worker, [Alert(service="payments")])
        worker.up = True
        await _send(mesh, worker, [Alert(service="payments") for _ in range(5)])
    assert worker.handled == ["payments"]


async def test_a_signal_a_later_gate_stops_is_not_remembered() -> None:
    open_ = False
    worker = Worker(Gate.deduplicate(60), Gate.filter(lambda _: open_, name="switch"))
    worker.up = True
    async with Mesh([worker]) as mesh:
        await _send(mesh, worker, [Alert(service="payments")])
        open_ = True
        await _send(mesh, worker, [Alert(service="payments"), Alert(service="payments")])
    assert worker.handled == ["payments"]


async def test_a_handled_signal_is_still_dropped_when_it_repeats() -> None:
    worker = Worker(Gate.deduplicate(60))
    worker.up = True
    async with Mesh([worker]) as mesh:
        await _send(mesh, worker, [Alert(service="payments") for _ in range(3)])
        worker.up = False
        await _send(mesh, worker, [Alert(service="payments")])
    assert worker.tried == ["payments"]


async def test_one_failure_does_not_forget_other_signals() -> None:
    worker = Worker(Gate.deduplicate(60))
    async with Mesh([worker]) as mesh:
        worker.up = True
        await _send(mesh, worker, [Alert(service="login")])
        worker.up = False
        await _send(mesh, worker, [Alert(service="payments")])
        worker.up = True
        await _send(mesh, worker, [Alert(service="login"), Alert(service="payments")])
    assert worker.handled == ["login", "payments"]


async def test_a_signal_a_connection_could_not_deliver_is_not_remembered() -> None:
    sender, worker = Agent("sender"), Worker()
    worker.up = True
    mesh = Mesh([sender, worker])
    mesh.connect(sender, worker, gate=Gate.deduplicate(60))
    accept = worker.inbox.send
    worker.inbox.send = _full  # type: ignore[method-assign]
    async with mesh:
        with pytest.raises(ChannelFull):
            await sender.emit(Alert(service="payments"))
        worker.inbox.send = accept  # type: ignore[method-assign]
        for _ in range(2):
            await sender.emit(Alert(service="payments"))
        await asyncio.wait_for(mesh.wait_idle(), 5)
    assert worker.handled == ["payments"]


async def _full(_: Signal) -> None:
    raise ChannelFull("full")
