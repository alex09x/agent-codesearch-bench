"""Track B with the Antigravity CLI (agy, Gemini models), sandboxed per session.

Same tasks, arms, prompts, sandbox and scoring as :mod:`csbench.trackb_local`; only the agent
differs. The sandbox has no D-Bus session bus, so agy keeps its sign-in in a file instead of
the desktop keyring. That sign-in is made once with ``--login``, inside the same sandbox, into
a separate folder (``AUTH_HOME``); each session gets a copy of only those files, so it sees
nothing of the user's own agy setup, keyring or session bus.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Separate work folder from the Claude runner (tools are rebuilt there on first use)
WORK = Path(
    os.environ.get("CSBENCH_WORK")
    or Path(__file__).resolve().parents[2] / ".cache" / "local-gemini"
)
os.environ["CSBENCH_WORK"] = str(WORK)

import csbench.trackb_local as trackb_local  # noqa: E402
from csbench.dataset import Task  # noqa: E402
from csbench.trackb import load_config, session_request, tasks  # noqa: E402
from csbench.trackb_local import (  # noqa: E402
    LIMIT_TEXT,
    NETWORK_CMD,
    SESSION_TIMEOUT_S,
    TOOL_CMD,
    USER,
    arm_mounts,
    checkout,
    prebuild,
    record_path,
    run_sandboxed,
    sandbox,
    sandbox_env,
    setup_tools,
)

trackb_local.WORK = WORK

AGY_IN = Path("/tmp/agy/agy")
# agy prints a quota error on stderr (AGY_ERROR ... RESOURCE_EXHAUSTED ... "Resets in 2h27m13s")
QUOTA = re.compile(r"RESOURCE_EXHAUSTED|quota reached|\b429\b", re.I)
RESET = re.compile(r"Resets in (?:(\d+)d\s*)?(?:(\d+)h\s*)?(?:(\d+)m\s*)?(?:(\d+)s)?")
MAX_WAIT_S = 6 * 3600  # a longer reset is the weekly cap: stop and say so
MIN_WAIT_S = 300.0  # "Resets in 0s" (a rate limit, seen on Plus): still pause a little
# The sign-in made by --login: a HOME of its own, never the user's ~/.gemini
AUTH_HOME = WORK / "agy-auth"
# What a session gets from AUTH_HOME: agy's file-based sign-in and the onboarding state a
# headless run needs; no settings, history, conversations or logs
AUTH_FILES = (
    ".gemini/antigravity-cli/antigravity-oauth-token",
    ".gemini/antigravity-cli/installation_id",
    ".gemini/antigravity-cli/cache/onboarding.json",
    ".gemini/antigravity-cli/cache/default_project_id.txt",
)

# Session-only settings: no web, browser or MCP tools (the prompt forbids the web as well)
SETTINGS = {
    "permissions": {
        "deny": [
            "search_web",
            "open_browser_url",
            "read_url_content",
            "browser_subagent",
            "call_mcp_tool",
            "browser_click_element",
            "browser_drag_pixel_to_pixel",
            "browser_get_dom",
            "browser_get_network_request",
            "browser_input",
            "browser_list_network_requests",
            "browser_mouse_down",
            "browser_mouse_up",
            "browser_move_mouse",
            "browser_press_key",
            "browser_refresh_page",
            "browser_resize_window",
            "browser_scroll",
            "browser_scroll_dom",
            "browser_select_option",
        ]
    }
}


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def agy_host() -> Path:
    return Path(shutil.which("agy") or Path.home() / ".local" / "bin" / "agy").resolve()


def agy_version() -> str:
    r = subprocess.run([str(agy_host()), "--version"], capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


def login() -> int:
    """Interactive agy in the session sandbox, so its sign-in lands in ``AUTH_HOME``."""
    AUTH_HOME.mkdir(parents=True, exist_ok=True)
    AUTH_HOME.chmod(0o700)
    argv = sandbox(USER, [("bind", AUTH_HOME, USER), ("ro-bind", agy_host(), AGY_IN)])
    argv.remove("--new-session")  # the sign-in screen needs the terminal; no agent runs here
    env = sandbox_env(TERM=os.environ.get("TERM", "xterm-256color"))
    print("Sign in with your Google account, then quit agy (/exit or Ctrl+C twice).")
    print("No browser opens from the sandbox: open the link agy shows yourself.\n")
    return run_sandboxed(argv + [str(AGY_IN)], env=env).returncode


def prepare_gemini_home(home: Path) -> None:
    """Copy agy's sign-in, and only that, into a session's empty HOME."""
    for rel in AUTH_FILES:
        src = AUTH_HOME / rel
        if src.exists():
            dest = home / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)


def parse_stream(lines: list[str], arm: str) -> dict:
    """A Track B record from an agy -p --output-format stream-json transcript."""
    init: dict = {}
    result: dict | None = None
    bash: list[str] = []
    tools: list[str] = []
    seen_step_indices: set[int] = set()
    denied_step_indices: set[int] = set()
    completed_agent_responses = 0
    stream_limit, stream_err = False, ""
    web_requests = 0
    denials = 0
    for line in lines:
        try:
            event = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            continue
        kind = event.get("event")
        if kind == "init":
            init = event.get("init") or {}
        elif kind == "step_update":
            step = event.get("step_update") or {}
            step_idx = step.get("step_index")
            step_type = step.get("step_type")
            step_state = step.get("state")
            if step_type == "agent_response" and step_state == "DONE":
                completed_agent_responses += 1
            elif step_type == "tool":
                tool_name = step.get("tool_name", "")
                tool_info = step.get("tool_info") or {}
                if step_idx is not None and step_idx not in seen_step_indices:
                    seen_step_indices.add(step_idx)
                    tools.append(tool_name)
                    params = tool_info.get("parameters") or {}
                    if tool_name == "run_command":
                        cmd_str = str(params.get("CommandLine", ""))
                        bash.append(cmd_str)
                    elif tool_name in (
                        "search_web",
                        "open_browser_url",
                        "read_url_content",
                        "read_browser_page",
                    ):
                        web_requests += 1
                out_str = str(tool_info.get("output", "")).lower()
                is_new_denial = step_idx is None or step_idx not in denied_step_indices
                if "denied" in out_str and is_new_denial:
                    if step_idx is not None:
                        denied_step_indices.add(step_idx)
                    denials += 1
        elif kind == "error":
            err_str = stream_err = str(event.get("error") or "")
            err_limit = (
                bool(LIMIT_TEXT.search(err_str))
                or "RESOURCE_EXHAUSTED" in err_str
                or "429" in err_str
            )
            if err_limit:
                stream_limit = True
        elif kind == "result":
            result = event.get("result") or {}

    res = result or {}
    usage = res.get("usage") or {}
    ok = bool(result) and res.get("status") == "SUCCESS"
    text = res.get("response") or ""
    res_err = str(res.get("error") or "")
    is_limit = (
        stream_limit
        or bool(LIMIT_TEXT.search(text))
        or "RESOURCE_EXHAUSTED" in text
        or "429" in text
        or bool(LIMIT_TEXT.search(res_err))
        or "RESOURCE_EXHAUSTED" in res_err
        or "429" in res_err
    )
    status = "ok" if ok else ("limit" if is_limit else "error")

    dur = res.get("duration_seconds")
    num_turns = completed_agent_responses if completed_agent_responses > 0 else res.get("num_turns")

    return {
        "session_id": res.get("conversation_id") or init.get("conversation_id"),
        "model": init.get("model"),
        "status": status,
        "result_text": text,
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "cache_read_tokens": usage.get("cache_read_tokens"),
        "cache_creation_tokens": usage.get("cache_creation_tokens"),
        "num_turns": num_turns,
        "duration_s": round(dur, 3) if dur is not None else None,
        "cost_usd": res.get("total_cost_usd"),
        "web_requests": web_requests,
        "permission_denials": denials,
        "tool_calls": sum(bool(TOOL_CMD[arm].search(c)) for c in bash) if arm in TOOL_CMD else None,
        "network_commands": sum(bool(NETWORK_CMD.search(c)) for c in bash),
        "subagent_calls": sum(name == "invoke_subagent" for name in tools),
        "harness": "local-agy",
    } | ({} if ok else {"error": res_err or stream_err})


def reset_seconds(text: str) -> float | None:
    """Seconds until the quota resets, from agy's "Resets in 2h27m13s" message."""
    m = RESET.search(text or "")
    if not m or not any(m.groups()):
        return None
    d, h, mi, se = (int(g or 0) for g in m.groups())
    return float(d * 86400 + h * 3600 + mi * 60 + se)


def agy_command(prompt: str, model: str) -> list[str]:
    return [
        str(AGY_IN),
        "-p",
        prompt,
        "--output-format",
        "stream-json",
        "--model",
        model,
        "--dangerously-skip-permissions",
        "--disable-slash-commands",
        "--settings",
        json.dumps(SETTINGS),
    ]


def run_session(cfg: dict, root: Path, task: Task, arm: str, tdir: Path) -> dict:
    req = session_request(cfg, root, task, arm)
    prepare_gemini_home(tdir / arm / "home")
    mounts = arm_mounts(task, tdir, arm) + [("ro-bind", agy_host(), AGY_IN)]
    t0 = time.monotonic()
    try:
        r = run_sandboxed(
            sandbox(USER / task.repo.split("/")[-1], mounts) + agy_command(req["prompt"],
                                                                          req["model"]),
            env=sandbox_env(),  # no DBUS_SESSION_BUS_ADDRESS, and /run is empty
            text=True,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            timeout=SESSION_TIMEOUT_S,
        )
        out, err = r.stdout, r.stderr
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode() if isinstance(exc.stdout, bytes) else exc.stdout or ""
        err = "timeout"
    wall = round(time.monotonic() - t0, 2)
    logs = WORK / "logs" / cfg["run"] / arm
    logs.mkdir(parents=True, exist_ok=True)
    (logs / f"{task.instance_id}.jsonl.gz").write_bytes(gzip.compress(out.encode()))

    rec = parse_stream(out.splitlines(), arm)
    rec |= {"task_id": task.instance_id, "arm": arm, "wall_s": wall}
    if rec["status"] != "ok":
        rec["error"] = "\n".join(e for e in (err, rec.get("error")) if e)[-500:]
        if QUOTA.search(err or ""):
            rec["status"] = "limit"
    return rec


def run(
    cfg: dict,
    root: Path,
    tasks_to_run: list[Task],
    parallel: int = 2,
    budget_s: float | None = None,
) -> tuple[bool, float | None]:
    """Run every missing (task, arm) session: (all done, seconds until a quota reset seen)."""
    if not any((AUTH_HOME / ".gemini").glob("*")):
        raise SystemExit("agy is not signed in for the sandbox: run with --login first")
    setup_tools(root)
    version = agy_version()
    log(f"agy {version}, model {cfg['model']}")
    arms = list(cfg["arms"])
    stop = threading.Event()
    resets: list[float] = []
    start = time.monotonic()

    def pending(task: Task) -> list[str]:
        out = []
        for arm in arms:
            p = record_path(root, cfg["run"], arm, task.instance_id)
            if not (p.exists() and json.loads(p.read_text()).get("status") == "ok"):
                out.append(arm)
        return out

    def one(task: Task) -> None:
        todo = pending(task)
        if not todo or stop.is_set() or (budget_s and time.monotonic() - start > budget_s):
            return
        tdir = WORK / "tasks" / task.instance_id
        try:
            checkout(task, tdir, todo)
            builds = {arm: prebuild(task, tdir, arm) for arm in todo}
            with ThreadPoolExecutor(len(todo)) as pool:
                futures = {a: pool.submit(run_session, cfg, root, task, a, tdir) for a in todo}
                recs = {a: f.result() for a, f in futures.items()}
            for arm, rec in recs.items():
                rec |= builds[arm] | {"agent_version": version}
                p = record_path(root, cfg["run"], arm, task.instance_id)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(rec, indent=1, sort_keys=True))
                if rec["status"] == "limit":
                    stop.set()
                    wait = reset_seconds(rec.get("error", ""))
                    resets.append(3600.0 if wait is None else max(wait, MIN_WAIT_S))
                log(
                    f"{task.instance_id[-8:]} {arm:9s} {rec['status']:5s} "
                    f"{rec.get('duration_s') or 0:5.0f} s tokens {rec.get('output_tokens')} "
                    f"turns {rec.get('num_turns')} tool {rec.get('tool_calls')}"
                )
        except Exception as exc:
            log(f"{task.instance_id[-8:]} failed: {exc}")
        finally:
            shutil.rmtree(tdir, ignore_errors=True)

    with ThreadPoolExecutor(parallel) as pool:
        list(pool.map(one, tasks_to_run))
    return not any(pending(t) for t in tasks_to_run), max(resets, default=None)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Track B with the Antigravity CLI (agy)")
    ap.add_argument("--login", action="store_true", help="sign agy in for the sandbox, once")
    ap.add_argument("--trackb-config", default="configs/trackb.yaml")
    ap.add_argument("--trackb-run", default="trackb-hard-gemini")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--time-budget-min", type=float)
    ap.add_argument("--wait-on-limit", action="store_true",
                    help="at a quota limit, wait for the reset agy reports and continue")
    ap.add_argument("--retries", type=int, default=2, help="reruns for sessions that failed")
    args = ap.parse_args(argv)
    if args.login:
        return login()

    root = Path(__file__).resolve().parents[2]
    cfg, _ = load_config(root / args.trackb_config, args.trackb_run)
    parquet = root / "data" / "raw" / "data" / "contextbench_verified.parquet"
    todo = tasks(cfg, root, parquet)[: args.limit]
    budget = args.time_budget_min * 60 if args.time_budget_min else None
    retries = args.retries
    while True:
        done, reset = run(cfg, root, todo, args.parallel, budget)
        if done:
            return 0
        if reset is not None and args.wait_on_limit and reset > MAX_WAIT_S:
            log(f"quota reached, resets in {reset / 3600:.1f} h (weekly cap?): stopping")
            return 4
        if reset is not None and args.wait_on_limit:
            log(f"quota reached: waiting {reset / 60:.0f} min for the reset")
            time.sleep(reset + 120)
        elif reset is None and retries > 0:
            retries -= 1  # failed sessions (not quota): one more pass
        else:
            return 3


if __name__ == "__main__":
    sys.exit(main())
