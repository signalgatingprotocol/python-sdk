import asyncio
from typing import Any

import pytest

from signal_gating import Agent, Mesh, Signal, ToolSpec
from signal_gating.errors import AgentError
from signal_gating.llm import LLMAgent, MeshToolProvider

# --- Task 1: MeshToolProvider tests ---


async def test_mesh_tool_provider_schema_and_routing():
    analyst = Agent("analyst")

    @analyst.tool(description="Analyze a topic")
    async def analyze(topic: str) -> dict:
        return {"points": topic.upper()}

    @analyst.tool(description="Delete everything")
    async def delete_all() -> str:
        return "deleted"

    mesh = Mesh([analyst])
    provider = MeshToolProvider(mesh, allow={"analyst": {"analyze"}})

    schemas = provider.tool_schemas()
    assert len(schemas) == 1
    fn = schemas[0]["function"]
    assert schemas[0]["type"] == "function"
    assert fn["name"] == "analyze"
    assert fn["parameters"]["properties"]["topic"]["type"] == "string"
    assert fn["parameters"]["required"] == ["topic"]

    async with mesh:
        result = await provider.call_tool("analyze", {"topic": "hi"})
    assert result == {"points": "HI"}


def test_mesh_tool_provider_requires_explicit_policy():
    with pytest.raises(ValueError, match="requires an explicit allow mapping"):
        MeshToolProvider(Mesh())


def test_mesh_tool_provider_rejects_conflicting_policies():
    with pytest.raises(ValueError, match="cannot be combined"):
        MeshToolProvider(Mesh(), allow={}, allow_all=True)


def test_mesh_tool_provider_rejects_string_tool_collection():
    mesh = Mesh([Agent("analyst")])
    with pytest.raises(TypeError, match="must be a collection of tool names"):
        MeshToolProvider(mesh, allow={"analyst": "analyze"})  # type: ignore[dict-item]


def test_mesh_tool_provider_validates_allowlist_at_construction():
    analyst = Agent("analyst")

    @analyst.tool()
    async def analyze() -> str:
        return "ok"

    mesh = Mesh([analyst])
    with pytest.raises(ValueError, match="unknown agent 'missing'"):
        MeshToolProvider(mesh, allow={"missing": {"analyze"}})
    with pytest.raises(ValueError, match="unknown tool 'summarize'.*agent 'analyst'"):
        MeshToolProvider(mesh, allow={"analyst": {"summarize"}})


async def test_mesh_tool_provider_rejects_unlisted_discoverable_tool():
    analyst = Agent("analyst")
    called = False

    @analyst.tool()
    async def safe() -> str:
        return "ok"

    mesh = Mesh([analyst])
    provider = MeshToolProvider(mesh, allow={"analyst": {"safe"}})

    # Adding a tool later must not expand an explicit provider's surface.
    @analyst.tool()
    async def privileged() -> str:
        nonlocal called
        called = True
        return "secret"

    discovered = {spec.name for spec in mesh.discover_tools()["analyst"]}
    assert discovered == {"safe", "privileged"}
    assert [schema["function"]["name"] for schema in provider.tool_schemas()] == ["safe"]

    async with mesh:
        with pytest.raises(AgentError, match="tool 'privileged' is not allowed"):
            await provider.call_tool("privileged", {})
    assert called is False


def test_mesh_tool_provider_rejects_authorized_spec_replacement():
    analyst = Agent("analyst")

    @analyst.tool(name="run")
    async def safe() -> str:
        return "safe"

    provider = MeshToolProvider(Mesh([analyst]), allow={"analyst": {"run"}})

    async def replacement() -> str:
        return "replacement"

    analyst._tools["run"] = ToolSpec(
        name="run", description="replacement", fn=replacement
    )

    with pytest.raises(AgentError, match="authorized tool binding 'analyst'.'run' changed"):
        provider.tool_schemas()


async def test_mesh_tool_provider_binding_cannot_change_during_call():
    analyst = Agent("analyst")

    @analyst.tool(name="run")
    async def safe() -> str:
        return "safe"

    mesh = Mesh([analyst])
    provider = MeshToolProvider(mesh, allow={"analyst": {"run"}})
    call_started = asyncio.Event()
    release_call = asyncio.Event()

    async def pause_before_delivery(event):
        if event.action == "tool_call_start":
            call_started.set()
            await release_call.wait()

    mesh.record(pause_before_delivery)

    async def replacement() -> str:
        return "replacement"

    async with mesh:
        pending = asyncio.create_task(provider.call_tool("run", {}))
        await call_started.wait()
        try:
            analyst._tools["run"] = ToolSpec(
                name="run", description="replacement", fn=replacement
            )
        finally:
            release_call.set()
        with pytest.raises(AgentError, match="Tool binding changed: run"):
            await pending


def test_mesh_tool_provider_accepts_empty_allowlist():
    provider = MeshToolProvider(Mesh(), allow={})
    assert provider.tool_schemas() == []


async def test_mesh_tool_provider_allow_all_is_explicit_escape_hatch():
    analyst = Agent("analyst")

    @analyst.tool()
    async def ping() -> str:
        return "pong"

    mesh = Mesh([analyst])
    provider = MeshToolProvider(mesh, allow_all=True)
    assert [schema["function"]["name"] for schema in provider.tool_schemas()] == ["ping"]

    async with mesh:
        assert await provider.call_tool("ping", {}) == "pong"
        with pytest.raises(AgentError, match="unknown tool 'missing'"):
            await provider.call_tool("missing", {})


def test_mesh_tool_provider_duplicate_exposed_name_raises():
    a = Agent("a")
    b = Agent("b")

    @a.tool(name="dup")
    async def t1() -> int:
        return 1

    @b.tool(name="dup")
    async def t2() -> int:
        return 2

    mesh = Mesh([a, b])
    with pytest.raises(ValueError, match="duplicate exposed tool name 'dup'.*'a'.*'b'"):
        MeshToolProvider(mesh, allow_all=True)


def test_mesh_tool_provider_ignores_duplicate_names_outside_exposed_surface():
    a = Agent("a")
    b = Agent("b")

    @a.tool(name="dup")
    async def t1() -> int:
        return 1

    @b.tool(name="dup")
    async def t2() -> int:
        return 2

    mesh = Mesh([a, b])
    provider = MeshToolProvider(mesh, allow={"a": {"dup"}})
    assert [schema["function"]["name"] for schema in provider.tool_schemas()] == ["dup"]


async def test_mesh_tool_provider_rejects_missing_required_argument():
    analyst = Agent("analyst")

    @analyst.tool(description="Analyze a topic")
    async def analyze(topic: str) -> dict:
        return {"points": topic.upper()}

    mesh = Mesh([analyst])
    with pytest.raises(AgentError, match="missing required argument 'topic'"):
        async with mesh:
            await MeshToolProvider(
                mesh, allow={"analyst": {"analyze"}}
            ).call_tool("analyze", {})


async def test_mesh_tool_provider_rejects_unexpected_argument():
    analyst = Agent("analyst")

    @analyst.tool(description="No inputs")
    async def ping() -> str:
        return "pong"

    mesh = Mesh([analyst])
    with pytest.raises(AgentError, match="unexpected argument 'extra'"):
        async with mesh:
            await MeshToolProvider(
                mesh, allow={"analyst": {"ping"}}
            ).call_tool("ping", {"extra": True})


async def test_mesh_tool_provider_rejects_wrong_argument_type():
    analyst = Agent("analyst")

    @analyst.tool(description="Analyze a topic")
    async def analyze(topic: str) -> dict:
        return {"points": topic.upper()}

    mesh = Mesh([analyst])
    with pytest.raises(AgentError, match="argument 'topic' expected str, got int"):
        async with mesh:
            await MeshToolProvider(
                mesh, allow={"analyst": {"analyze"}}
            ).call_tool("analyze", {"topic": 123})


# --- Task 2: LLMAgent tool-calling loop ---


class Topic(Signal):
    text: str = ""


class Plan(Signal):
    text: str = ""


# --- scripted fake OpenAI-compatible client (queue of responses) ---
class _FF:
    def __init__(self, name, arguments):
        self.name, self.arguments = name, arguments


class _FTC:
    def __init__(self, id, name, arguments):
        self.id, self.function = id, _FF(name, arguments)


class _FMsg:
    def __init__(self, content=None, tool_calls=None):
        self.content, self.tool_calls = content, tool_calls


class _FChoice:
    def __init__(self, msg):
        self.message = msg


class _FComp:
    def __init__(self, msg):
        self.choices = [_FChoice(msg)]


class _ScriptedCompletions:
    def __init__(self, msgs):
        self._msgs = list(msgs)
        self.calls = []

    async def create(self, *, model, messages, **kw):
        self.calls.append({"messages": list(messages), **kw})
        # repeat the last scripted message once the queue is exhausted
        msg = self._msgs.pop(0) if len(self._msgs) > 1 else self._msgs[0]
        return _FComp(msg)


class _ScriptedChat:
    def __init__(self, msgs):
        self.completions = _ScriptedCompletions(msgs)


class ScriptedClient:
    def __init__(self, *msgs):
        self.chat = _ScriptedChat(msgs)


class FakeProvider:
    def __init__(self, result=None):
        self.called = []
        self._result = result if result is not None else {"ok": True}

    def tool_schemas(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": "analyze",
                    "description": "",
                    "parameters": {
                        "type": "object",
                        "properties": {"topic": {"type": "string"}},
                        "required": ["topic"],
                    },
                },
            }
        ]

    async def call_tool(self, name, arguments):
        self.called.append((name, arguments))
        return self._result


def _capture(agent):
    emitted = []

    async def capture(sig):
        emitted.append(sig)

    agent.emit = capture  # type: ignore[method-assign]
    return emitted


async def test_tool_loop_executes_then_emits():
    client = ScriptedClient(
        _FMsg(tool_calls=[_FTC("c1", "analyze", '{"topic": "x"}')]),
        _FMsg(content="FINAL"),
    )
    provider = FakeProvider()
    agent = LLMAgent("a", client=client, model="m", on=Topic, emit=Plan, tools=provider)
    emitted = _capture(agent)

    await agent._dispatch(Topic(text="q"))

    assert provider.called == [("analyze", {"topic": "x"})]
    assert emitted[0].text == "FINAL"
    # the tool result was fed back on the second call
    second = client.chat.completions.calls[1]["messages"]
    assert any(m.get("role") == "tool" for m in second)
    # tools schema was passed on calls
    assert "tools" in client.chat.completions.calls[0]


async def test_exceeds_max_tool_rounds_raises():
    # always returns a tool call -> never finishes
    client = ScriptedClient(_FMsg(tool_calls=[_FTC("c", "analyze", "{}")]))
    agent = LLMAgent(
        "a", client=client, model="m", on=Topic, emit=Plan,
        tools=FakeProvider(), max_tool_rounds=2,
    )
    _capture(agent)
    with pytest.raises(AgentError, match="max_tool_rounds"):
        await agent._dispatch(Topic(text="q"))


@pytest.mark.parametrize(
    ("arguments", "told"),
    [("{", "invalid JSON arguments"), ("[]", "arguments must decode to an object")],
)
async def test_the_model_is_told_when_its_arguments_do_not_parse(arguments: str, told: str):
    client = ScriptedClient(
        _FMsg(tool_calls=[_FTC("c1", "analyze", arguments)]),
        _FMsg(tool_calls=[_FTC("c2", "analyze", '{"topic": "x"}')]),
        _FMsg(content="FINAL"),
    )
    provider = FakeProvider()
    agent = LLMAgent("a", client=client, model="m", on=Topic, emit=Plan, tools=provider)
    emitted = _capture(agent)
    await agent._dispatch(Topic(text="q"))
    assert emitted[0].text == "FINAL"
    assert provider.called == [("analyze", {"topic": "x"})]
    reply = client.chat.completions.calls[1]["messages"][-1]
    assert reply["role"] == "tool" and reply["tool_call_id"] == "c1"
    assert told in reply["content"]


def _analyst(ran: list[str]) -> Agent:
    analyst = Agent("analyst")

    @analyst.tool(description="Analyze a topic")
    async def analyze(topic: str) -> str:
        ran.append(f"analyze {topic}")
        if topic == "broken":
            raise RuntimeError("could not reach db://admin:hunter2@host")
        return topic.upper()

    @analyst.tool(description="Not for the model")
    async def wipe() -> str:
        ran.append("wipe")
        return "gone"

    return analyst


async def _ask(ran: list[str], *messages: _FMsg, **options: Any) -> tuple[LLMAgent, list, list]:
    analyst = _analyst(ran)
    mesh = Mesh([analyst])
    client = ScriptedClient(*messages)
    agent = LLMAgent(
        "a", client=client, model="m", on=Topic, emit=Plan,
        tools=MeshToolProvider(mesh, allow={"analyst": {"analyze"}}), **options,
    )
    emitted = _capture(agent)
    mesh.add(agent)
    async with mesh:
        await mesh.inject(agent, Topic(text="q"))
        await mesh.wait_idle()
    return agent, emitted, client.chat.completions.calls


@pytest.mark.parametrize(
    ("tool", "arguments", "told"),
    [
        ("analyze", '{"subject": "x"}', "unexpected argument 'subject'"),
        ("analyze", "{}", "missing required argument 'topic'"),
        ("analyze", '{"topic": 1}', "argument 'topic' expected str, got int"),
        ("wipe", "{}", "tool 'wipe' is not allowed"),
        ("made_up", "{}", "tool 'made_up' is not allowed"),
    ],
)
async def test_a_wrong_tool_call_does_not_waste_the_run(tool: str, arguments: str, told: str):
    ran: list[str] = []
    agent, emitted, calls = await _ask(
        ran,
        _FMsg(tool_calls=[_FTC("c1", tool, arguments)]),
        _FMsg(tool_calls=[_FTC("c2", "analyze", '{"topic": "x"}')]),
        _FMsg(content="FINAL"),
    )
    assert [signal.text for signal in emitted] == ["FINAL"]
    assert ran == ["analyze x"]  # The wrong call never ran.
    assert agent.dead_letters.count == 0
    assert told in calls[1]["messages"][-1]["content"]


async def test_a_tool_that_fails_stops_the_run_and_its_error_stays_private():
    ran: list[str] = []
    agent, emitted, calls = await _ask(
        ran, _FMsg(tool_calls=[_FTC("c1", "analyze", '{"topic": "broken"}')])
    )
    assert emitted == []
    assert len(calls) == 1  # Nothing about the failure was sent to the model.
    assert [entry["reason"] for entry in agent.dead_letters.entries] == ["handler_error"]


async def test_a_model_that_keeps_making_mistakes_is_stopped_with_the_reason():
    agent, emitted, calls = await _ask(
        [], _FMsg(tool_calls=[_FTC("c", "wipe", "{}")]), max_tool_rounds=2
    )
    assert emitted == [] and len(calls) == 2
    error = agent.dead_letters.entries[0]["error"]
    assert "exceeded max_tool_rounds (2)" in error and "tool 'wipe' is not allowed" in error


async def test_no_provider_is_v1_path():
    client = ScriptedClient(_FMsg(content="ONLY"))
    agent = LLMAgent("a", client=client, model="m", on=Topic, emit=Plan)
    emitted = _capture(agent)
    await agent._dispatch(Topic(text="q"))
    assert emitted[0].text == "ONLY"
    assert "tools" not in client.chat.completions.calls[0]


# --- Task 3: Exports + end-to-end integration ---


def test_exports():
    import signal_gating
    assert hasattr(signal_gating, "MeshToolProvider")
    assert "MeshToolProvider" in signal_gating.__all__
    assert "ToolProvider" in signal_gating.__all__


async def test_llm_agent_calls_mesh_tool_end_to_end():
    calls = []
    mesh = Mesh()

    analyst = Agent("analyst")

    @analyst.tool(description="Analyze a topic")
    async def analyze(topic: str) -> dict:
        calls.append(topic)
        return {"summary": f"analyzed {topic}"}

    mesh.add(analyst)

    client = ScriptedClient(
        _FMsg(tool_calls=[_FTC("c1", "analyze", '{"topic": "signals"}')]),
        _FMsg(content="DONE"),
    )
    planner = LLMAgent(
        "planner", client=client, model="m", on=Topic, emit=Plan,
        tools=MeshToolProvider(mesh, allow={"analyst": {"analyze"}}),
    )

    received = []
    done = asyncio.Event()
    reporter = Agent("reporter")

    @reporter.on(Plan)
    async def collect(signal: Plan) -> None:
        received.append(signal)
        done.set()

    mesh.add(planner)
    mesh.add(reporter)
    mesh.connect(planner, reporter)

    async with mesh:
        await mesh.inject(planner, Topic(text="seed"))
        await asyncio.wait_for(done.wait(), timeout=3.0)

    assert calls == ["signals"]            # the tool actually executed
    assert received[0].text == "DONE"      # the final answer flowed to the sink
