"""Mistakes a newcomer makes in the first hour are answered, not swallowed."""

from __future__ import annotations

import logging
import warnings

import pytest
from pydantic import AliasChoices, Field

from signal_gating import Agent, AgentContext, AgentPool, MemberIdle, Mesh, Signal


class Task(Signal):
    text: str = ""


@pytest.mark.parametrize("register", ["on", "once", "on_any"])
async def test_a_plain_function_can_handle_signals(register: str) -> None:
    agent = Agent("worker")
    seen: list[str] = []

    def handle(signal: Task) -> None:
        seen.append(signal.text)

    if register == "on_any":
        agent.on_any(handle)
    else:
        getattr(agent, register)(Task)(handle)

    async with Mesh([agent]) as mesh:
        await mesh.inject(agent, Task(text="a"))
        await mesh.wait_idle(timeout=2)

    assert seen == ["a"]
    assert agent.dead_letters.entries == []
    assert agent.stats["errors"] == 0


async def test_a_plain_function_can_ask_for_the_context() -> None:
    agent = Agent("worker")
    names: list[str] = []

    @agent.on(Task)
    def handle(signal: Task, ctx: AgentContext) -> None:
        names.append(ctx.agent_name)

    async with Mesh([agent]) as mesh:
        await mesh.inject(agent, Task())
        await mesh.wait_idle(timeout=2)

    assert names == ["worker"]


async def test_a_plain_function_can_handle_signals_in_a_pool() -> None:
    pool = AgentPool("workers", size=2)
    seen: list[str] = []
    pool.on(Task)(lambda signal: seen.append(signal.text))
    source = Agent("source")
    mesh = Mesh([source])
    mesh.add_pool(pool)
    mesh.connect(source, pool)

    async with mesh:
        await source.emit(Task(text="a"))
        await mesh.wait_idle(timeout=2)

    assert seen == ["a"]


async def test_emitting_to_nobody_is_said_once(caplog: pytest.LogCaptureFixture) -> None:
    agent = Agent("lonely")
    with caplog.at_level(logging.WARNING, logger="signal_gating"):
        await agent.emit(Task())
        await agent.emit(Task())

    assert [r.getMessage() for r in caplog.records] == [
        "Agent 'lonely' emitted Task but has no connections, so nothing received it. "
        "Connect it with mesh.connect()."
    ]


async def test_sending_into_a_stopped_mesh_is_said_once(caplog: pytest.LogCaptureFixture) -> None:
    agent, other = Agent("a"), Agent("b")
    seen: list[str] = []
    other.on(Task)(lambda signal: seen.append(signal.text))
    mesh = Mesh([agent, other])
    mesh.connect(agent, other)
    with caplog.at_level(logging.WARNING, logger="signal_gating"):
        await mesh.inject(other, Task(text="early"))
        await agent.emit(Task(text="also early"))

    assert [r.getMessage() for r in caplog.records] == [
        "The mesh is not running, so signals wait unread until it starts. "
        "Start it with 'async with mesh:'."
    ]
    async with mesh:
        await mesh.wait_idle(timeout=2)
    assert seen == ["early", "also early"]


async def test_a_signal_without_a_handler_is_said_once(caplog: pytest.LogCaptureFixture) -> None:
    class Reminder(Signal):
        pass

    worker = Agent("worker")

    @worker.once(Reminder)
    async def remind(signal: Reminder) -> None:
        pass

    with caplog.at_level(logging.WARNING, logger="signal_gating"):
        async with Mesh([worker]) as mesh:
            for signal in (Task(), Task(), Reminder(), Reminder(), MemberIdle(member="a")):
                await mesh.inject(worker, signal)
            await mesh.wait_idle()
    # `once` is done after the first Reminder, and a team lead may ignore MemberIdle.
    assert [r.getMessage() for r in caplog.records] == [
        "Agent 'worker' has no handler for Task, so it was ignored. "
        "Add one with @agent.on(Task), or drop it with a gate."
    ]


async def test_a_running_mesh_says_nothing(caplog: pytest.LogCaptureFixture) -> None:
    agent, other = Agent("a"), Agent("b")
    mesh = Mesh([agent, other])
    mesh.connect(agent, other)
    other.on(Task)(lambda signal: None)
    with caplog.at_level(logging.WARNING, logger="signal_gating"):
        async with mesh:
            await agent.emit(Task())
    assert caplog.records == []


def test_a_misspelled_field_is_named() -> None:
    with pytest.warns(UserWarning) as caught:
        assert Task(text="x", prioirty=9).priority == 0
        Task(zzz=1)
        Task().evolve(txt="x")

    assert [str(w.message) for w in caught] == [
        "Task has no field 'prioirty', so it was ignored. Did you mean 'priority'?",
        "Task has no field 'zzz', so it was ignored.",
        "Task has no field 'txt', so it was ignored. Did you mean 'text'?",
    ]
    assert caught[0].filename == __file__


def test_unknown_fields_from_outside_cannot_pile_up(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("signal_gating.signal._warnings_left", iter(range(5)))
    with pytest.warns(UserWarning) as caught:
        for batch in range(4):
            Task(**{f"field_{batch}_{n}": n for n in range(50)})  # type: ignore[arg-type]
    assert len(caught) == 5


def test_a_field_with_another_name_is_known() -> None:
    class Renamed(Signal):
        kind: str = Field(default="", alias="type")
        level: int = Field(default=0, validation_alias=AliasChoices("level", "severity"))

    class OnlyAlias(Signal):
        kind: str = Field(default="", alias="type")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert Renamed(type="a", severity=3).level == 3
        assert OnlyAlias(type="a").kind == "a"


def test_a_signal_from_a_newer_version_loads_quietly() -> None:
    wire = Task(text="x").to_wire()
    wire["data"]["added_later"] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert Signal.from_wire(wire).text == "x"  # type: ignore[attr-defined]


def test_a_class_that_chooses_its_own_rule_keeps_it() -> None:
    class Open(Signal):
        model_config = {"extra": "allow"}

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert Open(anything=1).model_extra == {"anything": 1}
