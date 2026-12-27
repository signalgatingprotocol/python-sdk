"""A tool call that a gate stops is answered at once, not left to time out."""

from __future__ import annotations

import asyncio

import pytest

from signal_gating import Agent, AgentError, Gate, Mesh, Signal, ToolCallSignal, ToolResultSignal


def worker_behind(gate: Gate) -> tuple[Agent, list[str]]:
    worker = Agent("worker", gates=[gate])
    ran: list[str] = []

    @worker.tool()
    async def delete_account(name: str) -> str:
        ran.append(name)
        return "deleted"

    return worker, ran


async def test_a_blocked_call_fails_at_once_and_names_the_gate() -> None:
    worker, ran = worker_behind(Gate.filter(lambda s: False, name="policy"))
    async with Mesh([worker]) as mesh:
        with pytest.raises(AgentError, match="'delete_account' failed: blocked by gate 'policy'"):
            await asyncio.wait_for(mesh.call_tool(worker, "delete_account", name="p"), timeout=1)

    assert ran == []
    assert [e["reason"] for e in worker.dead_letters.entries] == ["gate_rejected"]


async def test_a_call_behind_a_failing_gate_does_not_leak_the_cause() -> None:
    def broken(signal: Signal) -> bool:
        raise RuntimeError("secret detail")

    worker, ran = worker_behind(Gate.filter(broken, name="policy"))
    async with Mesh([worker]) as mesh:
        with pytest.raises(AgentError, match="blocked by gate 'policy'") as caught:
            await asyncio.wait_for(mesh.call_tool(worker, "delete_account", name="p"), timeout=1)

    assert ran == []
    assert "secret detail" not in str(caught.value)
    assert "secret detail" in worker.dead_letters.entries[0]["error"]


async def test_an_agent_asking_across_an_edge_hears_the_refusal() -> None:
    worker, _ = worker_behind(Gate.filter(lambda s: False, name="policy"))
    planner = Agent("planner")
    mesh = Mesh([planner, worker])
    mesh.connect(planner, worker)
    mesh.connect(worker, planner)
    async with mesh:
        answer = await planner.request(
            ToolCallSignal(tool_name="delete_account", arguments={"name": "p"}), timeout=1
        )

    assert isinstance(answer, ToolResultSignal)
    assert answer.error == "blocked by gate 'policy'"


async def test_a_refusal_that_cannot_be_delivered_leaves_the_agent_running() -> None:
    worker, _ = worker_behind(Gate.filter(lambda s: False, name="policy"))

    async def full(signal: Signal) -> None:
        raise RuntimeError("inbox full")

    worker._add_output(full)
    async with Mesh([worker]):
        await worker.inbox.send(ToolCallSignal(tool_name="delete_account", correlation_id="c"))
        await asyncio.sleep(0.02)
        assert worker.healthy
        assert worker.stats["restarts"] == 0


async def test_only_tool_calls_that_expect_an_answer_get_one() -> None:
    worker, _ = worker_behind(Gate.filter(lambda s: False, name="policy"))
    sent: list[Signal] = []

    async def record(signal: Signal) -> None:
        sent.append(signal)

    worker._add_output(record)
    async with Mesh([worker]):
        await worker.inbox.send(Signal(correlation_id="c"))
        await worker.inbox.send(ToolCallSignal(tool_name="delete_account"))

    assert sent == []
