"""A request that will never be answered says so, and says why."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Coroutine
from typing import Any

import pytest

from signal_gating import Agent, AgentError, Gate, Mesh, Signal


class Question(Signal):
    text: str = ""


class Answer(Signal):
    text: str = ""


def _broken(name: str = "worker") -> Agent:
    agent = Agent(name)

    @agent.on(Question)
    async def handle(question: Question) -> None:
        raise ValueError("no such account")

    return agent


def _working(name: str = "helper", delay: float = 0) -> Agent:
    agent = Agent(name)

    @agent.on(Question)
    async def handle(question: Question) -> None:
        await asyncio.sleep(delay)
        await agent.reply(question, Answer(text=name))

    return agent


Call = Callable[[Mesh, list[Agent]], Coroutine[Any, Any, Any]]
CALLS: dict[str, Call] = {
    "request": lambda mesh, agents: mesh.request(agents[0], Question(), timeout=20),
    "scatter": lambda mesh, agents: mesh.scatter(Question(), agents, timeout=20),
    "race": lambda mesh, agents: mesh.race(Question(), agents, timeout=20),
}


@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS)
async def test_a_handler_that_raises_ends_the_wait(call: Call) -> None:
    worker = _broken()
    start = time.monotonic()
    async with Mesh([worker]) as mesh:
        with pytest.raises(AgentError, match="'worker'.*ValueError: no such account") as caught:
            await call(mesh, [worker])
    assert time.monotonic() - start < 5
    assert isinstance(caught.value.__cause__, ValueError)
    assert isinstance(caught.value, asyncio.TimeoutError)  # As it was when callers had to wait.
    assert worker.dead_letters.count == 1
    assert worker._waiting == {}


@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS)
async def test_an_agent_without_a_handler_ends_the_wait(call: Call) -> None:
    async with Mesh([worker := Agent("worker")]) as mesh:
        with pytest.raises(AgentError, match="'worker'.*no handler for Question"):
            await call(mesh, [worker])


async def test_a_gate_that_raises_ends_the_wait() -> None:
    def broken(signal: Signal) -> Signal:
        raise RuntimeError("lookup is down")

    worker = _working("worker")
    worker.gates = [Gate.transform(broken)]
    async with Mesh([worker]) as mesh:
        with pytest.raises(AgentError, match="'worker': its gate 'transform' failed$") as caught:
            await mesh.request(worker, Question(), timeout=20)
    assert caught.value.__cause__ is None  # It may hold what the gate looked up.


async def test_a_race_goes_on_when_one_agent_fails() -> None:
    agents = [_broken(), _working(delay=0.02)]
    async with Mesh(agents) as mesh:
        answer = await mesh.race(Question(), agents, timeout=5)
    assert answer.text == "helper"


async def test_an_error_hook_can_still_answer() -> None:
    worker = _broken()

    @worker.on_error
    async def fall_back(signal: Signal, error: Exception) -> None:
        await worker.reply(signal, Answer(text="try later"))

    async with Mesh([worker]) as mesh:
        answer = await mesh.request(worker, Question(), timeout=5)
    assert answer.text == "try later"


async def test_a_timeout_says_which_gate_stopped_the_request() -> None:
    worker = _working("worker")
    worker.gates = [Gate.by_priority(7)]
    async with Mesh([worker]) as mesh:
        with pytest.raises(asyncio.TimeoutError, match="'worker' did not reply within 0.05s: "
                           "its gate 'priority_filter' stopped the request"):
            await mesh.request(worker, Question(), timeout=0.05)


async def test_a_timeout_says_when_the_handler_never_replied() -> None:
    worker = Agent("worker")

    @worker.on(Question)
    async def handle(question: Question) -> None:
        pass

    async with Mesh([worker]) as mesh:
        with pytest.raises(asyncio.TimeoutError, match="its handler finished without a reply"):
            await mesh.request(worker, Question(), timeout=0.05)


async def test_a_slow_answer_is_still_only_a_timeout() -> None:
    worker = _working("worker", delay=0.2)
    async with Mesh([worker]) as mesh:
        with pytest.raises(asyncio.TimeoutError, match="'worker' did not reply within 0.05s$"):
            await mesh.request(worker, Question(), timeout=0.05)
        with pytest.raises(asyncio.TimeoutError, match="No agent replied within 0.05s: 'worker'"):
            await mesh.race(Question(), [worker], timeout=0.05)


async def test_an_agent_that_asks_and_hears_nothing_is_told_what_to_check() -> None:
    planner, worker = Agent("planner"), _broken()
    mesh = Mesh([planner, worker])
    mesh.connect(planner, worker)
    async with mesh:
        with pytest.raises(asyncio.TimeoutError, match="'planner' got no reply within 0.05s"):
            await planner.request(Question(), timeout=0.05)
