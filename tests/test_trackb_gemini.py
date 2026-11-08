import json
import os
from pathlib import Path

from csbench import trackb_gemini
from csbench.trackb_gemini import AUTH_FILES, parse_stream, prepare_gemini_home


def _stream(*events):
    return [json.dumps(e) for e in events]


def test_parse_stream_counts_tools_and_maps_tokens():
    lines = _stream(
        {
            "event": "init",
            "conversation_id": "conv-123",
            "init": {
                "model": "gemini-3.8-flash-medium",
                "cwd": "/home/user/repo",
                "permission_mode": "always-proceed",
            },
        },
        {
            "event": "step_update",
            "step_update": {
                "step_index": 1,
                "state": "ACTIVE",
                "step_type": "tool",
                "tool_name": "run_command",
                "tool_info": {
                    "name": "run_command",
                    "parameters": {"CommandLine": "semble search 'find_target' ."},
                },
            },
        },
        {
            "event": "step_update",
            "step_update": {
                "step_index": 1,
                "state": "DONE",
                "step_type": "tool",
                "tool_name": "run_command",
                "tool_info": {
                    "name": "run_command",
                    "parameters": {"CommandLine": "semble search 'find_target' ."},
                    "output": "match found",
                },
            },
        },
        {
            "event": "step_update",
            "step_update": {
                "step_index": 2,
                "state": "ACTIVE",
                "step_type": "tool",
                "tool_name": "run_command",
                "tool_info": {
                    "name": "run_command",
                    "parameters": {"CommandLine": "curl -s https://example.com"},
                },
            },
        },
        {
            "event": "step_update",
            "step_update": {
                "step_index": 3,
                "state": "ACTIVE",
                "step_type": "tool",
                "tool_name": "invoke_subagent",
                "tool_info": {
                    "name": "invoke_subagent",
                    "parameters": {"Prompt": "explore"},
                },
            },
        },
        {
            "event": "step_update",
            "step_update": {
                "step_index": 4,
                "state": "ACTIVE",
                "step_type": "tool",
                "tool_name": "search_web",
                "tool_info": {
                    "name": "search_web",
                    "parameters": {"query": "python"},
                },
            },
        },
        {
            "event": "step_update",
            "step_update": {
                "step_index": 5,
                "state": "DONE",
                "step_type": "tool",
                "tool_name": "run_command",
                "tool_info": {
                    "name": "run_command",
                    "parameters": {"CommandLine": "cat /root/secret"},
                    "output": "Permission denied by system",
                },
            },
        },
        {
            "event": "step_update",
            "step_update": {
                "step_index": 6,
                "state": "DONE",
                "step_type": "agent_response",
            },
        },
        {
            "event": "step_update",
            "step_update": {
                "step_index": 7,
                "state": "DONE",
                "step_type": "agent_response",
            },
        },
        {
            "event": "result",
            "result": {
                "conversation_id": "conv-123",
                "status": "SUCCESS",
                "response": "Here is the code location:\n```json\n{\"locations\": []}\n```",
                "duration_seconds": 14.25,
                "num_turns": 1,
                "usage": {
                    "input_tokens": 12000,
                    "output_tokens": 450,
                    "thinking_tokens": 300,
                    "cache_read_tokens": 5000,
                    "total_tokens": 12450,
                },
            },
        },
    )

    rec = parse_stream(lines + ["garbage not json"], "semble")
    assert rec["status"] == "ok"
    assert rec["model"] == "gemini-3.8-flash-medium"
    assert rec["session_id"] == "conv-123"
    assert rec["duration_s"] == 14.25
    assert rec["num_turns"] == 2
    assert rec["input_tokens"] == 12000
    assert rec["output_tokens"] == 450
    assert rec["cache_read_tokens"] == 5000
    assert rec["cache_creation_tokens"] is None
    assert rec["cost_usd"] is None
    assert rec["tool_calls"] == 1
    assert rec["network_commands"] == 1
    assert rec["subagent_calls"] == 1
    assert rec["web_requests"] == 1
    assert rec["permission_denials"] == 1
    assert rec["harness"] == "local-agy"

    rec_base = parse_stream(lines, "baseline")
    assert rec_base["tool_calls"] is None


def test_parse_stream_graphify_tool_call():
    lines = _stream(
        {
            "event": "step_update",
            "step_update": {
                "step_index": 1,
                "state": "ACTIVE",
                "step_type": "tool",
                "tool_name": "run_command",
                "tool_info": {
                    "name": "run_command",
                    "parameters": {
                        "CommandLine": "python3 -m graphify.query find_node target"
                    },
                },
            },
        },
        {
            "event": "result",
            "result": {
                "status": "SUCCESS",
                "response": "Done",
                "duration_seconds": 3.0,
                "num_turns": 1,
            },
        },
    )
    rec = parse_stream(lines, "graphify")
    assert rec["tool_calls"] == 1


def test_parse_stream_errors_and_limits():
    assert parse_stream([], "baseline")["status"] == "error"

    no_result = _stream({"event": "init", "init": {"model": "m"}})
    assert parse_stream(no_result, "baseline")["status"] == "error"

    err = _stream({"event": "result", "result": {"status": "ERROR", "response": "failure"}})
    assert parse_stream(err, "baseline")["status"] == "error"

    hit_resource = _stream(
        {
            "event": "result",
            "result": {
                "status": "ERROR",
                "response": "Google API error: RESOURCE_EXHAUSTED: quota exceeded",
            },
        }
    )
    assert parse_stream(hit_resource, "baseline")["status"] == "limit"

    hit_429 = _stream(
        {
            "event": "result",
            "result": {
                "status": "ERROR",
                "response": "HTTP 429 Too Many Requests",
            },
        }
    )
    assert parse_stream(hit_429, "baseline")["status"] == "limit"

    hit_err_field = _stream(
        {
            "event": "result",
            "result": {
                "status": "ERROR",
                "error": "rate limit: 429 quota reached",
            },
        }
    )
    assert parse_stream(hit_err_field, "baseline")["status"] == "limit"

    hit_event_error = _stream(
        {
            "event": "error",
            "error": "RESOURCE_EXHAUSTED: daily limit hit",
        }
    )
    assert parse_stream(hit_event_error, "baseline")["status"] == "limit"


def test_session_home_gets_only_the_sandbox_sign_in(tmp_path, monkeypatch):
    auth = tmp_path / "agy-auth"
    for rel in (*AUTH_FILES, ".gemini/settings.json", ".gemini/antigravity-cli/history.jsonl"):
        (auth / rel).parent.mkdir(parents=True, exist_ok=True)
        (auth / rel).write_text(rel)
    real = tmp_path / "real-home"  # the user's own ~/.gemini must never be read
    (real / ".gemini").mkdir(parents=True)
    (real / ".gemini" / "installation_id").write_text("host")
    monkeypatch.setattr(trackb_gemini, "AUTH_HOME", auth)
    monkeypatch.setattr(Path, "home", lambda: real)

    home = tmp_path / "session-home"
    prepare_gemini_home(home)
    copied = sorted(str(f.relative_to(home)) for f in home.rglob("*") if f.is_file())
    assert copied == sorted(AUTH_FILES)
    assert all((home / rel).read_text() == rel for rel in AUTH_FILES)


def test_session_runs_without_a_session_bus(tmp_path, monkeypatch):
    from csbench.dataset import Task

    calls = []

    class Done:
        stdout, stderr = "", ""

    def fake_run(argv, **kw):
        fd = kw["pass_fds"][0]  # bwrap reads its options from this descriptor
        os.lseek(fd, 0, os.SEEK_SET)
        opts = [o.decode() for o in os.read(fd, 1 << 20).split(b"\0")[:-1]]
        calls.append((argv[:1] + opts + argv[3:], kw["env"]))
        return Done()

    monkeypatch.setattr(trackb_gemini, "WORK", tmp_path / "work")
    monkeypatch.setattr(trackb_gemini, "AUTH_HOME", tmp_path / "auth")
    monkeypatch.setattr(trackb_gemini.subprocess, "run", fake_run)
    monkeypatch.setattr(trackb_gemini, "session_request",
                        lambda *a: {"prompt": "p", "model": "m"})  # fmt: skip
    task = Task("x__abcd1234", "org/proj", "u", "python", "c", "issue", "Verified", {})
    rec = trackb_gemini.run_session({"run": "r"}, tmp_path, task, "baseline", tmp_path / "t")
    argv, env = calls[0]
    assert not any(k.startswith("DBUS") or k == "XDG_RUNTIME_DIR" for k in env)
    assert not any("bus" in str(a) for a in argv if str(a).startswith("/run"))
    tmpfs = [argv[i + 1] for i, a in enumerate(argv) if a == "--tmpfs"]
    assert "/run" in tmpfs
    assert rec["status"] == "error"


def test_gemini_work_directory_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv("CSBENCH_WORK", str(tmp_path / "work-gemini"))
    assert str(trackb_gemini.WORK).endswith("work-gemini") or ".cache/local-gemini" in str(
        trackb_gemini.WORK
    )


def test_quota_on_stderr_is_a_limit_with_its_reset_time(tmp_path, monkeypatch):
    from csbench.dataset import Task

    err = ("error: Individual quota reached. Resets in 2h27m13s.\nAGY_ERROR: "
           '{"status":"RESOURCE_EXHAUSTED","error_code":429}')

    class Done:
        stdout, stderr = "", err

    monkeypatch.setattr(trackb_gemini, "WORK", tmp_path / "work")
    monkeypatch.setattr(trackb_gemini, "AUTH_HOME", tmp_path / "auth")
    monkeypatch.setattr(trackb_gemini.subprocess, "run", lambda *a, **k: Done())
    monkeypatch.setattr(trackb_gemini, "session_request",
                        lambda *a: {"prompt": "p", "model": "m"})  # fmt: skip
    task = Task("x__abcd1234", "org/proj", "u", "python", "c", "issue", "Verified", {})
    rec = trackb_gemini.run_session({"run": "r"}, tmp_path, task, "semble", tmp_path / "t")
    assert rec["status"] == "limit"
    assert trackb_gemini.reset_seconds(rec["error"]) == 2 * 3600 + 27 * 60 + 13
    assert trackb_gemini.reset_seconds("Resets in 45m") == 45 * 60
    assert trackb_gemini.reset_seconds("no reset here") is None
    assert trackb_gemini.reset_seconds("Resets in 2d4h") == 2 * 86400 + 4 * 3600
    assert trackb_gemini.reset_seconds("Resets in 3d 5h 10m") == 3 * 86400 + 5 * 3600 + 600


def test_weekly_cap_stops_instead_of_waiting_days(monkeypatch):
    waits = []
    monkeypatch.setattr(trackb_gemini, "load_config", lambda *a: ({"run": "r"}, None))
    monkeypatch.setattr(trackb_gemini, "tasks", lambda *a: [])
    monkeypatch.setattr(trackb_gemini, "run", lambda *a: (False, 3 * 86400.0))
    monkeypatch.setattr(trackb_gemini.time, "sleep", waits.append)
    assert trackb_gemini.main(["--wait-on-limit"]) == 4
    assert waits == []


def test_rate_limit_in_the_result_keeps_its_message():
    lines = _stream({"event": "result", "result": {
        "status": "ERROR", "response": "partial", "finished_reason": "error",
        "error": "API error (attempt 2): RESOURCE_EXHAUSTED (code 429): You have exhausted "
                 "your capacity on this model. Resets in 0s."}})  # fmt: skip
    rec = parse_stream(lines, "semble")
    assert rec["status"] == "limit" and "Resets in 0s" in rec["error"]
    assert trackb_gemini.reset_seconds(rec["error"]) == 0
    assert "error" not in parse_stream(_stream({"event": "result", "result": {
        "status": "SUCCESS", "response": "ok"}}), "semble")  # fmt: skip
