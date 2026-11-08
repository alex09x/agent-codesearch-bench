import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from csbench import trackb_local
from csbench.trackb_local import USER, parse_stream, run_sandboxed, sandbox, sandbox_env


def _stream(*events):
    return [json.dumps(e) for e in events]


def test_parse_stream_counts_tool_use_and_reads_the_result():
    lines = _stream(
        {"type": "system", "subtype": "init", "model": "m", "session_id": "s",
         "claude_code_version": "2.1"},
        {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "name": "Bash", "input": {"command": "semble search 'x' ."}},
            {"type": "tool_use", "name": "Bash", "input": {"command": "curl -s example.com"}},
            {"type": "tool_use", "name": "Task", "input": {}},
        ]}},
        {"type": "result", "subtype": "success", "is_error": False, "result": "done",
         "num_turns": 3, "duration_ms": 12500, "total_cost_usd": 0.01,
         "usage": {"input_tokens": 5, "output_tokens": 7, "cache_read_input_tokens": 100,
                   "cache_creation_input_tokens": 20,
                   "server_tool_use": {"web_search_requests": 0, "web_fetch_requests": 1}},
         "permission_denials": [{"tool_name": "Read"}]},
    )  # fmt: skip
    rec = parse_stream(lines + ["not json"], "semble")
    assert rec["status"] == "ok" and rec["model"] == "m" and rec["duration_s"] == 12.5
    assert rec["tool_calls"] == 1 and rec["network_commands"] == 1 and rec["subagent_calls"] == 1
    assert rec["cache_read_tokens"] == 100 and rec["web_requests"] == 1
    assert rec["permission_denials"] == 1
    assert parse_stream(lines, "baseline")["tool_calls"] is None


def test_parse_stream_without_result_is_an_error_and_limit_is_detected():
    assert parse_stream([], "baseline")["status"] == "error"
    hit = _stream({"type": "result", "subtype": "success", "is_error": True,
                   "result": "Claude AI usage limit reached"})  # fmt: skip
    assert parse_stream(hit, "baseline")["status"] == "limit"
    hit = _stream({"type": "result", "subtype": "success", "is_error": True,
                   "result": "You've hit your 5-hour limit · resets 11pm"})  # fmt: skip
    assert parse_stream(hit, "baseline")["status"] == "limit"
    hit = _stream({"type": "result", "subtype": "success", "is_error": True, "result": "",
                   "api_error_status": 429})  # fmt: skip
    assert parse_stream(hit, "baseline")["status"] == "limit"


def test_sandbox_hides_home_and_tmp_and_mounts_in_order(tmp_path, monkeypatch):
    monkeypatch.setattr(trackb_local, "WORK", tmp_path / "work")
    repo = Path("/home/user/proj")
    mounts = [("bind", tmp_path / "home", Path("/home/user")), ("bind", tmp_path / "r", repo)]
    argv = sandbox(repo, mounts)
    tmpfs = [argv[i + 1] for i, a in enumerate(argv) if a == "--tmpfs"]
    assert {"/home", "/tmp", "/run", "/var", "/opt", "/media", "/mnt", "/srv"} <= set(tmpfs)
    keep = argv.index(trackb_local.RUN_KEEP)  # DNS only, after /run is emptied
    assert argv[keep - 1] == "--ro-bind" and keep > argv.index("/run")
    assert str(tmp_path / "work") in tmpfs or (tmp_path / "work").is_relative_to("/tmp")
    binds = [(argv[i + 1], argv[i + 2]) for i, a in enumerate(argv) if a == "--bind"]
    assert binds == [(str(tmp_path / "home"), "/home/user"), (str(tmp_path / "r"), str(repo))]
    assert max(i for i, a in enumerate(argv) if a == "--tmpfs") < argv.index("--bind")
    assert argv[argv.index("--chdir") + 1] == str(repo)


def test_session_paths_and_env_name_neither_benchmark_nor_arm(tmp_path, monkeypatch):
    from csbench.dataset import Task

    monkeypatch.setattr(trackb_local, "WORK", tmp_path)
    task = Task("SWE-Bench-Verified__python__x__abcd1234", "org/proj", "u", "python", "c",
                "issue", "Verified", {})  # fmt: skip
    for arm in ("baseline", "semble"):
        inside = [str(dst) for _, _, dst in trackb_local.arm_mounts(task, tmp_path / "t", arm)]
        env = " ".join(trackb_local.sandbox_env().values())
        for leak in ("SWE", "Verified", arm, "csbench", "bench"):
            assert not any(leak in p for p in inside) and leak not in env
        assert "/home/user/proj" in inside


def test_run_sandboxed_passes_bwrap_options_out_of_sight(tmp_path, monkeypatch):
    seen = {}

    def fake_run(argv, **kw):
        fd = kw["pass_fds"][0]
        os.lseek(fd, 0, os.SEEK_SET)
        seen["argv"], seen["opts"] = argv, os.read(fd, 1 << 20).split(b"\0")[:-1]
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(trackb_local.subprocess, "run", fake_run)
    argv = sandbox(Path("/home/user/proj"), [("bind", tmp_path / "SWE-x" / "semble", USER)])
    run_sandboxed(argv + ["echo", "hi"], env={})
    assert seen["argv"][:2] == ["bwrap", "--args"] and seen["argv"][3:] == ["echo", "hi"]
    assert [o.decode() for o in seen["opts"]] == argv[1:]
    assert not any("SWE" in a or "semble" in a for a in seen["argv"])


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
def test_sandbox_hides_sockets_logs_and_its_own_options(tmp_path):
    mark = tmp_path / "task-marker"
    mark.mkdir()
    argv = sandbox(Path("/"), [("ro-bind", mark, Path("/srv/x"))])

    def inside(script):
        r = run_sandboxed(argv + ["bash", "-c", script], env=sandbox_env(),
                          capture_output=True, text=True)  # fmt: skip
        assert r.returncode == 0, r.stderr
        return r.stdout

    found = inside("for d in /run /var /opt /media /mnt; do ls -A $d; done;"
                   " cat /etc/resolv.conf | grep -c nameserver")  # fmt: skip
    assert found.split() == ["systemd", "1"]  # /run keeps only DNS; nothing else is there
    pid1 = inside("tr '\\0' ' ' < /proc/1/cmdline")
    assert pid1.startswith("bwrap --args ") and "task-marker" not in pid1
