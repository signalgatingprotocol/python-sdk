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


async def test_a_signal_a_later_gate_failed_on_is_not_remembered() -> None:
    broken = True

    def lookup(signal: Signal) -> Signal:
        if broken:
            raise RuntimeError("lookup is down")
        return signal

    worker = Worker(Gate.deduplicate(60), Gate.transform(lookup, name="lookup"))
    worker.up = True
    async with Mesh([worker]) as mesh:
        await _send(mesh, worker, [Alert(service="payments")])
        broken = False
        await _send(mesh, worker, [Alert(service="payments"), Alert(service="payments")])
    assert worker.handled == ["payments"]


@pytest.mark.parametrize("chain", [True, False], ids=["one-gate", "two-gates"])
async def test_repeats_stay_out_of_a_batch(chain: bool) -> None:
    """A batch returns None while it collects. That is not a failure."""
    dedup, batch = Gate.deduplicate(60), Gate.batch(3)
    agent = Agent("worker", gates=[dedup >> batch] if chain else [dedup, batch])
    sizes: list[int] = []

    @agent.on(Signal)
    async def handle(signal: Signal) -> None:
        sizes.append(len(signal.metadata["batch"]))

    async with Mesh([agent]) as mesh:
        names = ["payments", "payments", "payments", "login", "login", "queue"]
        await _send(mesh, agent, [Alert(service=name) for name in names])
        rejected = [entry["reason"] for entry in agent.dead_letters.entries]
    assert sizes == [3]
    assert len(rejected) == 5  # Two collected and three repeats.


async def test_a_signal_a_connection_gate_failed_on_is_not_remembered() -> None:
    sender, worker = Agent("sender"), Worker()
    worker.up = broken = True

    def lookup(signal: Signal) -> Signal:
        if broken:
            raise RuntimeError("lookup is down")
        return signal

    mesh = Mesh([sender, worker])
    mesh.connect(sender, worker, gate=Gate.deduplicate(60) >> Gate.transform(lookup))
    async with mesh:
        with pytest.raises(RuntimeError, match="lookup is down"):
            await sender.emit(Alert(service="payments"))
        broken = False
        for _ in range(2):
            await sender.emit(Alert(service="payments"))
        await asyncio.wait_for(mesh.wait_idle(), 5)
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
