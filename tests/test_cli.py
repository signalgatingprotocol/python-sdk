"""The installed ``signal-gating`` command, run the way a shell runs it."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path

import pytest

from signal_gating.policy import load_policy_from_dict
from tests.test_installed_demo import EXPECTED_OUTPUT

ALERTS = [
    {"service": "checkout", "fingerprint": "payments-down", "priority": 9, "attempt": 1},
    {"service": "checkout", "fingerprint": "cpu-ok", "priority": 2},
    {"service": "checkout", "fingerprint": "payments-down", "priority": 9, "attempt": 2},
    {"service": "orders", "fingerprint": "queue-stalled", "priority": 8},
]
POLICY = """
name: support
default: deny
max_auto_approve: SEND
rules:
  - match: {tools: ["read_*"]}
    allow: true
  - match: {tools: ["refund_*"], agents: [billing]}
    require_approval: true
"""


def run(*args: object, stdin: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "signal_gating.cli", *map(str, args)],
        input=stdin,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )


def lines(*events: object) -> str:
    return "".join(json.dumps(event) + "\n" for event in events)


@pytest.fixture
def policy(tmp_path: Path) -> Path:
    path = tmp_path / "policy.yaml"
    path.write_text(POLICY)
    return path


def test_the_distribution_installs_the_command() -> None:
    commands = {e.name: e.value for e in distribution("signal-gating").entry_points}
    assert commands["signal-gating"] == "signal_gating.cli:main"
    assert run("--version").stdout.strip() == distribution("signal-gating").version


def test_demo_prints_the_proof() -> None:
    completed = run("demo")
    assert (completed.returncode, completed.stdout) == (0, EXPECTED_OUTPUT)


def test_filter_prints_admitted_lines_unchanged_and_counts_the_rest(tmp_path: Path) -> None:
    source = tmp_path / "alerts.jsonl"
    odd_spacing = '{ "service":"orders",  "fingerprint":"café", "priority":8 }'
    source.write_text(lines(*ALERTS) + odd_spacing, encoding="utf-8")

    completed = run(
        "filter", "--min-priority", 7, "--dedup", 60, "--key", "service,fingerprint", source
    )

    assert completed.returncode == 0
    assert completed.stdout == lines(ALERTS[0], ALERTS[3]) + odd_spacing + "\n"
    assert completed.stderr == (
        "5 in, 3 admitted, 1 dropped by priority_filter, 1 dropped by dedup\n"
    )


def test_filter_without_a_key_compares_what_the_sdk_compares() -> None:
    event = {"service": "checkout", "id": "a", "timestamp": 1, "trace_id": "x"}
    same = {"service": "checkout", "id": "b", "timestamp": 2, "trace_id": "y"}
    other = {**event, "attempt": 2}

    completed = run("filter", "--dedup", 60, stdin=lines(event, same, other))

    assert completed.stdout == lines(event, other)


def test_filter_reports_lines_it_cannot_read_and_carries_on() -> None:
    bad = '{"priority": 9\n' + lines([1], {"level": 9}, {"priority": "high"})

    completed = run("filter", "--min-priority", 7, stdin=bad + lines(ALERTS[0]))

    assert completed.returncode == 1
    assert completed.stdout == lines(ALERTS[0])
    assert completed.stderr.splitlines() == [
        "line 1: not valid JSON",
        "line 2: not a JSON object",
        "line 3: no field 'priority'; found level",
        "line 4: 'priority' is not a whole number: 'high'",
        "5 in, 1 admitted, 4 unreadable",
    ]


@pytest.mark.parametrize(
    "bad",
    [
        '{"service": "\\ud800"}',
        '{"\\ud800": 1}',
        '{"service": ' + "[" * 900 + "]" * 900 + "}",
        '{"service": ' + "[" * 200_000 + "]" * 200_000 + "}",
    ],
    ids=["broken text", "broken name", "deep", "very deep"],
)
def test_filter_survives_an_event_it_cannot_compare(bad: str) -> None:
    completed = run("filter", "--dedup", 60, stdin=bad + "\n" + lines(ALERTS[0]))

    assert completed.returncode in (0, 1)  # Python versions differ on how deep is too deep.
    assert completed.stdout.endswith(lines(ALERTS[0]))
    assert completed.stderr.splitlines()[-1].startswith("2 in, ")
    assert "Traceback" not in completed.stderr


@pytest.mark.parametrize("flags", ["", "-u"], ids=["buffered", "unbuffered"])
def test_an_unread_denial_never_looks_like_success(policy: Path, flags: str) -> None:
    command = f"{sys.executable} {flags} -m signal_gating.cli policy {policy} x --risk read | true"
    completed = subprocess.run(
        ["bash", "-c", f"set -o pipefail; {command}"], check=False, capture_output=True, text=True
    )
    assert completed.returncode in (1, 141)  # 1 if the denial was written before the reader left.
    assert completed.stderr == ""


def test_filter_reaches_nested_fields() -> None:
    first = {"labels": {"severity": 9, "service": "checkout"}, "attempt": 1}
    again = {"labels": {"severity": 9, "service": "checkout"}, "attempt": 2}
    quiet = {"labels": {"severity": 1, "service": "checkout"}}
    dotted = {"labels.severity": 8, "labels": {"service": "orders", "severity": 1}}

    completed = run(
        "filter",
        *("--min-priority", 7, "--priority-field", "labels.severity"),
        *("--dedup", 60, "--key", "labels.service"),
        stdin=lines(first, again, quiet, dotted),
    )

    assert completed.stdout == lines(first, dotted)  # An exact name wins over a path.


def test_filter_judges_a_saved_log_by_its_own_clock() -> None:
    at = "2026-12-27T07:{}Z".format
    events = [
        {"alert": "down", "at": at("00:00")},
        {"alert": "down", "at": at("00:30")},
        {"alert": "down", "at": at("02:00")},
        {"alert": "down", "at": 1798355100000},  # 07:05:00 in milliseconds.
        {"alert": "down", "at": "yesterday"},
    ]
    command = ("filter", "--dedup", 60, "--key", "alert", "--time-field", "at")

    completed = run(*command, stdin=lines(*events))
    assert completed.stdout == lines(events[0], events[2], events[3])
    assert "line 5: 'at' is not a time: 'yesterday'" in completed.stderr

    newest_first = run(*command, stdin=lines(*reversed(events[:4])))
    assert newest_first.stdout == lines(events[3], events[2], events[1])


def test_text_from_a_file_cannot_drive_the_terminal(policy: Path) -> None:
    completed = run("filter", "--min-priority", 7, stdin=lines({"\x1b[2J": 1, "a" * 99: 1}))
    assert "\x1b" not in completed.stderr
    assert completed.stderr.splitlines()[0].endswith(f"found \\x1b[2J, {'a' * 37}...")

    policy.write_text(POLICY.replace("name: support", 'name: "\\e[2J"'))
    assert "\x1b" not in run("policy", policy).stdout


def test_filter_says_a_repeated_problem_once() -> None:
    completed = run("filter", "--min-priority", 7, stdin=lines(*[{"level": 9}] * 500))
    assert completed.returncode == 1
    assert completed.stderr.splitlines() == [
        "line 1: no field 'priority'; found level",
        "500 in, 0 admitted, 500 unreadable (--explain lists each one)",
    ]


@pytest.mark.parametrize(
    ("document", "fix"),
    [
        (json.dumps(ALERTS), "jq -c '.[]'"),
        (json.dumps(ALERTS, indent=2), "jq -c '.[]'"),
        (json.dumps(ALERTS[0], indent=2), "jq -c ."),
    ],
    ids=["array", "indented array", "indented object"],
)
def test_filter_says_how_to_split_a_json_document(document: str, fix: str) -> None:
    completed = run("filter", "--dedup", 60, stdin=document)
    assert completed.returncode == 1
    assert completed.stdout == ""
    assert completed.stderr.splitlines()[0].endswith(f"split it with: {fix}")
    assert len(completed.stderr.splitlines()) <= 4


def test_filter_reads_priority_from_any_field() -> None:
    events = [{"severity": 9}, {"severity": 1}]
    completed = run(
        "filter", "--min-priority", 7, "--priority-field", "severity", stdin=lines(*events)
    )
    assert completed.stdout == lines(events[0])


def test_filter_explains_every_line() -> None:
    completed = run(
        "filter", "--min-priority", 7, "--explain", stdin=lines(*ALERTS[:2]) + "nope\n"
    )
    assert [json.loads(line) for line in completed.stdout.splitlines()] == [
        {"line": 1, "verdict": "admit"},
        {"line": 2, "verdict": "drop", "gate": "priority_filter"},
        {"line": 3, "verdict": "error", "error": "not valid JSON"},
    ]


def test_filter_answers_each_line_of_a_live_stream() -> None:
    with subprocess.Popen(
        [sys.executable, "-m", "signal_gating.cli", "filter", "--min-priority", "7"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    ) as process:
        assert process.stdin and process.stdout
        for event in (ALERTS[0], ALERTS[3]):
            process.stdin.write(lines(event))
            process.stdin.flush()
            assert process.stdout.readline() == lines(event)  # Before the stream ends.
        process.stdin.close()
        assert process.wait(timeout=30) == 0


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["filter"], "choose a gate"),
        (["filter", "--min-priority", "1", "--key", "service"], "--key needs --dedup"),
        (["filter", "--dedup", "-1"], "window must be >= 0"),
        (["filter", "--dedup", "nan"], "window must be >= 0"),
        (["filter", "--dedup", "5m"], "'5m' is not a number of seconds"),
        (["filter", "--dedup", "60", "--key", "service,"], "'service,' is not a list of fields"),
        (["filter", "--min-priority", "1", "--time-field", "at"], "--time-field needs --dedup"),
        (["filter", "--min-prio", "1"], "unrecognized arguments: --min-prio"),
        (["--verison"], "unrecognized arguments: --verison"),
        ([], "run your own events through gates"),
        (
            ["filter", "--dedup", "60", "missing.jsonl"],
            "signal-gating: missing.jsonl: No such file or directory\n",
        ),
        (["filter", "--dedup", "60", "."], "signal-gating: .: Is a directory\n"),
        (["policy", "missing.yaml"], "signal-gating: missing.yaml: No such file or directory\n"),
    ],
)
def test_mistakes_exit_2_and_say_why(args: list[str], message: str) -> None:
    completed = run(*args)
    assert completed.returncode == 2
    assert message in completed.stderr
    assert "Traceback" not in completed.stderr


def test_policy_describes_a_valid_file(policy: Path) -> None:
    completed = run("policy", policy)
    assert completed.returncode == 0
    assert completed.stdout == "ok  support v1, 2 rules, default deny, auto-approve up to SEND\n"


@pytest.mark.parametrize(
    ("args", "code", "decision"),
    [
        (["read_file", "--risk", "read"], 0, "allow"),
        (["read_file"], 1, "deny"),  # Matches a rule, but the tool is not registered.
        (["refund_order", "--risk", "send", "--agent", "billing"], 1, "require_approval"),
        (["refund_order", "--risk", "send", "--agent", "support"], 1, "deny"),
    ],
)
def test_policy_prints_what_the_engine_decides(
    policy: Path, args: list[str], code: int, decision: str
) -> None:
    completed = run("policy", policy, *args)
    assert completed.returncode == code
    assert completed.stdout.split()[:2] == [decision, args[0]]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (("tools: [\"read_*\"]", "tool: [\"read_*\"]"), "rule 1 match has unknown keys: tool"),
        (("allow: true", "alow: true"), "rule 1 has unknown keys: alow"),
        (("default: deny", "defualt: deny"), "policy has unknown keys: defualt"),
        (("SEND", "SEDN"), "unknown risk level 'SEDN'"),
        (("allow: true", 'allow: "yes"'), "rule 1 allow must be true or false, got 'yes'"),
        (("allow: true", "allow: true\n    deny: true"), "rule 1 sets both allow and deny"),
        (("    allow: true\n", ""), "rule 1 needs one of allow, deny or require_approval"),
        (('["read_*"]', "[on]"), "rule 1 tools must be names, got True"),
        (('["read_*"]', "no"), "rule 1 tools must be names, got False"),
        (('["read_*"]', ""), "rule 1 tools must be names, got None"),
        (('["read_*"]', "[]"), "rule 1 tools is empty; leave it out to match everything"),
        (("{tools: [\"read_*\"]}", "{risk: []}"), "rule 1 risk is empty"),
        (("{tools: [\"read_*\"]}", ""), "rule 1 match must be a mapping"),
        (("name: support", '"\\e[2J": x'), "policy has unknown keys: \\x1b[2J"),
        (("default: deny", "version: []"), "policy version must be a whole number, got []"),
        (("default: deny", "default: [deny"), "line 4, column 17: "),
    ],
)
def test_policy_names_a_typo(policy: Path, change: tuple[str, str], message: str) -> None:
    policy.write_text(POLICY.replace(*change))
    completed = run("policy", policy)
    assert completed.returncode == 2
    assert completed.stderr.startswith(f"signal-gating: {policy}: ")
    assert message in completed.stderr
    assert len(completed.stderr.splitlines()) == 1


@pytest.mark.parametrize("rules", ["5", "{match: {}}"])
def test_policy_rules_must_be_a_list(policy: Path, rules: str) -> None:
    policy.write_text(f"rules: {rules}\n")
    completed = run("policy", policy)
    assert completed.returncode == 2
    assert completed.stderr == f"signal-gating: {policy}: policy rules must be a list\n"


@pytest.mark.parametrize(
    ("args", "reason"),
    [
        (["refund_order", "--risk", "send", "--agent", "billing"], "requires approval (rule 2)"),
        (["delete_account", "--risk", "read"], "denies it (no rule matched)"),
        (["drop_table", "--risk", "read"], "denies it (rule 3)"),
    ],
)
def test_policy_names_the_rule_that_decided(policy: Path, args: list[str], reason: str) -> None:
    policy.write_text(POLICY + '  - match: {tools: ["drop_*"]}\n    deny: true\n')
    assert reason in run("policy", policy, *args).stdout


def test_policy_says_how_to_register_an_unknown_tool(policy: Path) -> None:
    completed = run("policy", policy, "read_file")
    assert completed.returncode == 1
    assert completed.stderr == "read_file is not registered here; pass --risk to register it\n"
    assert run("policy", policy, "read_file", "--risk", "read").stderr == ""


def test_a_misspelled_match_no_longer_matches_every_tool() -> None:
    with pytest.raises(ValueError, match="unknown keys: tool"):
        load_policy_from_dict({"rules": [{"match": {"tool": ["read_*"]}, "allow": True}]})


def test_the_readme_transcript_is_real(tmp_path: Path) -> None:
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Try it on your own events", 1)[1].split("\n## ", 1)[0]
    events, command, shown = re.findall(r"```\w+\n(.*?)```", section, re.DOTALL)
    (tmp_path / "alerts.jsonl").write_text(events)

    completed = subprocess.run(
        [sys.executable, "-m", "signal_gating.cli", *command.split()[1:]],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.stdout + completed.stderr == shown
