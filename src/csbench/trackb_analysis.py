"""Why the agent arms score as they do (local Track B runs).

Reads each session's transcript (``.cache/local/logs`` for Claude Code, ``.cache/local-gemini/
logs`` for agy; kept local, not published) and its saved record (``.cache/trackb``), and reports:

- **calls:** how often the agent ran the arm's tool, and how often it searched or read files
  itself;
- **uptake:** for every needed (gold) file, whether the tool's output showed it, whether the
  agent then opened it, and whether it listed it in its answer, next to the same agent alone on
  the same task. This separates a tool that misses the files from one whose results are ignored;
- **repo size:** each task's gain in files found (arm minus agent alone) against the number of
  tracked files at the task's commit (fetched tree-only, cached in ``.cache/sizes``).

Paths are matched as text: a gold file counts as shown when the tool's output names it (semble's
``file_path`` resolved against the folder it searched, graphify's ``src=``), or as opened when a
later call of the agent names it. A call that reaches a file another way (``cd`` into a folder,
then a relative path) is missed, so "opened" is a lower bound.
"""

from __future__ import annotations

import csv
import gzip
import json
import posixpath
import random
import re
import shlex
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

from csbench import repos, trackb
from csbench.dataset import Task, normalize_path
from csbench.metrics import ResolvedHit, ranked_files

TOOLS = ("semble", "graphify")
# A call runs the tool when it invokes one of its commands; the runners' own count
# (``tool_calls`` in the records) also counts commands that only name it (``ls graphify-out``).
TOOL_RE = {
    "semble": re.compile(r"(?<![\w.-])semble\s+(?:search|find-related)\b"),
    "graphify": re.compile(r"(?<![\w.-])graphify\s+[a-z]"),
}
SEMBLE_CALL = re.compile(r"(?<![\w.-])semble\s+(search|find-related)\s+")
SEMBLE_FILE = re.compile(r'"file_path":\s*"([^"]+)"')
GRAPHIFY_FILE = [  # query: src=; explain: Source:, edges path:L12, ambiguity list; JSON
    re.compile(r"\bsrc=([^\s\]]+)"),
    re.compile(r"\bSource:\s+(\S+)"),
    re.compile(r"(\S+?):L\d+"),
    re.compile(r"^[ \t]+(\S+\.\w+)[ \t]*\r?\n[ \t]+id:", re.M),
    re.compile(r'"source_file":\s*"([^"]+)"'),
]
ASSIGN = re.compile(r"\b([A-Za-z_]\w*)=[\"']?[^;&|\"']*\b(semble|graphify)\b")  # S=semble
SHELL_STOP = re.compile(r"^(\||\|\||&&|;|&|\d?>.*|<.*)$")
LOG_DIRS = (".cache/local/logs", ".cache/local-gemini/logs")
K = 10  # files found = needed files among the first K distinct files listed
N_PERM = 5000


@dataclass
class Call:
    tool: bool  # the arm's own tool, not the agent's own search or file reading
    text: str  # command line, file path read, or the call's input as JSON
    output: str


def expand(command: str) -> str:
    """``S=semble; $S search ...`` read as ``semble search ...``."""
    for var, tool in ASSIGN.findall(command):
        command = re.sub(rf"\$\{{?{var}\}}?(?!\w)", tool, command)
    return command


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(c.get("text", "") for c in content if isinstance(c, dict))
    return "" if content is None else str(content)


def claude_calls(lines, arm: str) -> list[Call]:
    """Calls in order from a ``claude -p`` stream-json transcript."""
    calls: dict[str, Call] = {}
    for line in lines:
        msg = json.loads(line).get("message") or {}
        content = msg.get("content")
        for c in content if isinstance(content, list) else []:
            if c.get("type") == "tool_use":
                inp = c.get("input") or {}
                text = expand(inp.get("command") or inp.get("file_path") or json.dumps(inp))
                tool = c.get("name") == "Bash" and arm in TOOL_RE and bool(
                    TOOL_RE[arm].search(text))
                calls[c["id"]] = Call(tool, text, "")
            elif c.get("type") == "tool_result" and c.get("tool_use_id") in calls:
                calls[c["tool_use_id"]].output = _text(c.get("content"))
    return list(calls.values())


def agy_calls(lines, arm: str) -> list[Call]:
    """Calls in order from an ``agy -p`` stream-json transcript (last update of each step)."""
    steps: dict[int, Call] = {}
    for line in lines:
        try:
            step = json.loads(line).get("step_update") or {}
        except (json.JSONDecodeError, AttributeError):
            continue
        if step.get("step_type") != "tool" or step.get("step_index") is None:
            continue
        info = step.get("tool_info") or {}
        params = info.get("parameters") or {}
        name = step.get("tool_name", "")
        text = expand(str(params.get("CommandLine") or params.get("Path") or json.dumps(params)))
        tool = name == "run_command" and arm in TOOL_RE and bool(TOOL_RE[arm].search(text))
        steps[step["step_index"]] = Call(tool, text, str(info.get("output") or ""))
    return [steps[i] for i in sorted(steps)]


def rel(path: str, repo_name: str) -> str:
    """A path as the agent saw it, made repository-relative ("" if outside the checkout)."""
    p = path.strip().strip("'\"")
    prefix = f"/home/user/{repo_name}/"
    if p.startswith(prefix):
        p = p[len(prefix):]
    p = posixpath.normpath(p) if p else p
    if not p or p == "." or p.startswith(("/", "../")):
        return ""
    return normalize_path(p)


def semble_roots(command: str, repo_name: str) -> list[str]:
    """The folders each ``semble`` call in a command searched (``.`` when none is given)."""
    roots = []
    for m in SEMBLE_CALL.finditer(command):
        rest = command[m.end():]
        try:
            tokens = shlex.split(rest, posix=True)
        except ValueError:
            tokens = rest.split()
        args, skip = [], False
        for tok in tokens:
            if SHELL_STOP.match(tok):
                break
            end = tok.endswith((";", "|", "&", ")"))  # a separator glued to the token
            tok = tok.rstrip(";|&)")
            if skip:
                skip = False
            elif tok.startswith("-"):
                skip = "=" not in tok  # every semble option takes a value
            elif tok:
                args.append(tok)
            if end:
                break
        # search: QUERY [PATH...]; find-related: FILE LINE [PATH...]
        paths = args[1:] if m.group(1) == "search" else args[2:]
        roots += [p for p in paths if not re.match(r"^(https?|git)[:@]", p)] or ["."]
    return [r if r in (".", "./") else (rel(r, repo_name) or ".") for r in roots]


def shown_files(call: Call, arm: str, repo_name: str) -> set[str]:
    """Repository-relative files a tool call's output named."""
    found = set()
    if arm == "semble":
        roots = semble_roots(call.text, repo_name) or ["."]
        for fp in SEMBLE_FILE.findall(call.output):
            for root in roots:
                found.add(rel(posixpath.join(root, fp), repo_name))
    elif arm == "graphify":
        for pattern in GRAPHIFY_FILE:
            found.update(rel(p, repo_name) for p in pattern.findall(call.output))
    found.discard("")
    return found


def names(text: str, path: str) -> bool:
    """Whether a command or file path names ``path`` (repository-relative or absolute)."""
    return re.search(rf"(?:^|[\s'\"=:/]){re.escape(path)}(?![\w/-])", text) is not None


def listed(record: dict, task: Task, limit: int) -> set[str]:
    locs = trackb.parse_locations(record.get("result_text", ""), task.repo, limit)
    return set(ranked_files([ResolvedHit(f, s, e, ()) for f, s, e in locs])[:K])


def session(root: Path, run: str, arm: str, task: Task, logs: Path) -> dict | None:
    rec_path = root / ".cache" / "trackb" / run / arm / f"{task.instance_id}.json"
    log_path = logs / run / arm / f"{task.instance_id}.jsonl.gz"
    if not rec_path.exists() or not log_path.exists():
        return None
    record = json.loads(rec_path.read_text())
    if record.get("status") != "ok":
        return None
    with gzip.open(log_path, "rt") as f:
        lines = f.read().splitlines()
    parse = agy_calls if "local-gemini" in str(logs) else claude_calls
    return {"record": record, "calls": parse(lines, arm)}


def uptake(task: Task, arm: str, s: dict, base: dict, limit: int) -> dict[str, int]:
    """Per needed file of one task: shown by the tool, opened after, listed; and baseline."""
    name = task.repo.split("/")[-1]
    first_shown: dict[str, int] = {}
    for i, call in enumerate(s["calls"]):
        if call.tool:
            for f in shown_files(call, arm, name) & task.gold_files:
                first_shown.setdefault(f, i)
    got = listed(s["record"], task, limit)
    got_base = listed(base["record"], task, limit)
    n = defaultdict(int)
    for g in task.gold_files:
        n["needed"] += 1
        n["listed"] += g in got
        n["listed_alone"] += g in got_base
        if g in first_shown:
            opened = any(not c.tool and names(c.text, g)
                         for c in s["calls"][first_shown[g] + 1:])
            n["shown"] += 1
            n["shown_listed"] += g in got
            n["shown_listed_alone"] += g in got_base
            n["shown_opened_not_listed"] += opened and g not in got
            n["shown_ignored"] += not opened and g not in got
        else:
            n["unshown_listed"] += g in got
    n["tool_calls"] = sum(c.tool for c in s["calls"])
    n["own_calls"] = sum(not c.tool for c in s["calls"])
    return dict(n)


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:.0f}%" if b else "n/a"


def spearman(xs: list[float], ys: list[float]) -> float:
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx, my = mean(rx), mean(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    sx = sum((a - mx) ** 2 for a in rx) ** 0.5
    sy = sum((b - my) ** 2 for b in ry) ** 0.5
    return cov / (sx * sy) if sx and sy else 0.0


def perm_p(xs: list[float], ys: list[float], seed: int = 42) -> float:
    """Two-sided permutation p-value for Spearman's rho."""
    rng = random.Random(seed)
    obs = abs(spearman(xs, ys))
    ys = list(ys)
    hits = 0
    for _ in range(N_PERM):
        rng.shuffle(ys)
        hits += abs(spearman(xs, ys)) >= obs - 1e-12
    return (hits + 1) / (N_PERM + 1)


def repo_sizes(root: Path, tasks: list[Task], out: Path) -> dict[str, int]:
    """Tracked files at each task's commit, cached in ``out`` (a TSV) and ``.cache/sizes``."""
    sizes: dict[str, int] = {}
    if out.exists():
        with out.open() as f:
            rows = csv.DictReader(f, delimiter="\t")
            sizes = {r["task_id"]: int(r["tracked_files"]) for r in rows}
    for t in tasks:
        if t.instance_id not in sizes:
            sizes[t.instance_id] = repos.count_files(root / ".cache", t.repo, t.repo_url,
                                                     t.base_commit)
    by_id = {t.instance_id: t for t in tasks}
    with out.open("w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["task_id", "repo", "tracked_files"])
        for tid in sorted(sizes, key=lambda i: (by_id[i].repo if i in by_id else "", i)):
            w.writerow([tid, by_id[tid].repo if tid in by_id else "", sizes[tid]])
    return sizes


def recall_by_task(results: Path, run: str) -> dict[str, dict[str, float]]:
    """file_recall@10 per arm and task from a run's published records (ok sessions only)."""
    out: dict[str, dict[str, float]] = defaultdict(dict)
    with gzip.open(results / run / "records.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            if r.get("ok"):
                out[r["arm"]][r["task_id"]] = r[f"file_recall@{K}"]
    return out


def agent_label(model: str) -> str:
    return "Gemini 3.8 Flash" if model.startswith("gemini") else "Haiku"


def write(root: Path, parquet: Path, config: str, results: Path, uptake_runs: list[str],
          size_runs: list[str], out_dir: Path) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Track B: why the tools add little inside an agent",
        "",
        "Generated by `csbench trackb-analysis` from the local session transcripts (not "
        "published) and the saved records. See the docstring of "
        "`src/csbench/trackb_analysis.py` for the exact rules.",
        "",
        "## Calls and uptake of the tool's results",
        "",
        f"Per needed file, summed over every task with a finished session in all three arms "
        "(pooled over files, so the shares differ from the per-task means of the run summaries). "
        "*Tool calls*: commands that run the tool (the records' `tool_calls` also count commands "
        "that only name it, such as `ls graphify-out`). "
        f"*Shown*: the tool's output named the file. *Listed*: among the first {K} distinct "
        "files of the agent's answer (the files-found measure). *Opened after*: a later call "
        "of the agent named the file (a lower bound). *Alone*: the same agent without the "
        "tool, on the same task.",
        "",
        "| Agent + tool | Tasks | Tool calls / session | Own calls / session | Needed files "
        "| Shown by the tool | Shown and listed | Shown, opened, not listed "
        "| Shown, never opened, not listed | Not shown but listed | Listed with the tool "
        "| Listed alone | Of the shown files, listed alone |",
        "|" + "---|" * 13,
    ]
    for run in uptake_runs:
        tcfg, _ = trackb.load_config(config, run)
        tasks = trackb.tasks(tcfg, root, parquet)
        logs = next((root / d for d in LOG_DIRS if (root / d / run).exists()), None)
        if logs is None:
            lines.append(f"| {run}: no local transcripts |" + " |" * 12)
            continue
        alone = []
        for arm in TOOLS:
            tot: dict[str, int] = defaultdict(int)
            n_tasks = 0
            base_calls = 0
            for task in tasks:
                s = session(root, run, arm, task, logs)
                b = session(root, run, "baseline", task, logs)
                if s is None or b is None:
                    continue
                n_tasks += 1
                base_calls += len(b["calls"])
                for k, v in uptake(task, arm, s, b, tcfg["max_locations"]).items():
                    tot[k] += v
            if not alone:
                alone = [base_calls / n_tasks if n_tasks else 0.0]
            need = tot["needed"]
            label = f"{agent_label(tcfg['model'])} + {arm}"
            lines.append(
                f"| {label} | {n_tasks} | {tot['tool_calls'] / n_tasks:.1f} "
                f"| {tot['own_calls'] / n_tasks:.1f} (alone {alone[0]:.1f}) | {need} "
                f"| {tot['shown']} ({pct(tot['shown'], need)}) "
                f"| {tot['shown_listed']} ({pct(tot['shown_listed'], tot['shown'])}) "
                f"| {tot['shown_opened_not_listed']} "
                f"| {tot['shown_ignored']} "
                f"| {tot['unshown_listed']} ({pct(tot['unshown_listed'], need - tot['shown'])}) "
                f"| {tot['listed']} ({pct(tot['listed'], need)}) "
                f"| {tot['listed_alone']} ({pct(tot['listed_alone'], need)}) "
                f"| {tot['shown_listed_alone']} ({pct(tot['shown_listed_alone'], tot['shown'])}) |"
            )
    lines += [
        "",
        "Percentages: *shown* of the needed files; *shown and listed* and *of the shown files, "
        "listed alone* of the shown files; *not shown but listed* of the files the tool did not "
        "show; *listed* columns of the needed files.",
        "",
        "## Gain against repository size",
        "",
        f"Gain: a task's files found (file recall@{K}) with the tool minus the same agent alone. "
        "Size: tracked files at the task's base commit "
        f"([repo_sizes.tsv](repo_sizes.tsv)). Spearman's rho over tasks, with a two-sided "
        f"permutation p-value ({N_PERM} permutations, seed 42). One session per task and arm, "
        "so single-task gains are noisy.",
        "",
        "| Run | Agent + tool | Tasks | Tracked files (median, range) | Mean gain | Spearman rho "
        "| p |",
        "|---|---|---|---|---|---|---|",
    ]
    run_tasks = {}
    for run in size_runs:
        tcfg, _ = trackb.load_config(config, run)
        rec = recall_by_task(results, run)
        ts = [t for t in trackb.tasks(tcfg, root, parquet) if t.instance_id in rec["baseline"]]
        run_tasks[run] = (tcfg, ts, rec)
    all_tasks = {t.instance_id: t for _, ts, _ in run_tasks.values() for t in ts}
    sizes = repo_sizes(root, list(all_tasks.values()), out_dir / "repo_sizes.tsv")
    per_repo: dict[tuple[str, str], list[float]] = defaultdict(list)
    for run, (tcfg, ts, rec) in run_tasks.items():
        for arm in TOOLS:
            ids = [t.instance_id for t in ts
                   if t.instance_id in rec.get(arm, {}) and t.instance_id in rec["baseline"]]
            if not ids:
                continue
            xs = [float(sizes[i]) for i in ids]
            gains = [rec[arm][i] - rec["baseline"][i] for i in ids]
            label = f"{agent_label(tcfg['model'])} + {arm}"
            for i, g in zip(ids, gains, strict=True):
                per_repo[(all_tasks[i].repo, f"{label} ({run})")].append(g)
            lines.append(
                f"| {run} | {label} | {len(ids)} | {median(xs):,.0f} ({min(xs):,.0f} to "
                f"{max(xs):,.0f}) | {100 * mean(gains):+.1f} points "
                f"| {spearman(xs, gains):+.2f} | {perm_p(xs, gains):.2f} |"
            )
    cols = sorted({c for _, c in per_repo})
    repos_sorted = sorted({r for r, _ in per_repo},
                          key=lambda r: median(sizes[t.instance_id] for t in all_tasks.values()
                                               if t.repo == r))
    lines += [
        "",
        "Mean gain per project, in points of files found (projects ordered by size; blank: "
        "the project is not in that run):",
        "",
        "| Project | Tracked files | " + " | ".join(cols) + " |",
        "|---|---|" + "---|" * len(cols),
    ]
    for r in repos_sorted:
        size = median(sizes[t.instance_id] for t in all_tasks.values() if t.repo == r)
        cells = []
        for c in cols:
            g = per_repo.get((r, c))
            cells.append(f"{100 * mean(g):+.0f} ({len(g)})" if g else "")
        lines.append(f"| {r} | {size:,.0f} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(text)
    return text
