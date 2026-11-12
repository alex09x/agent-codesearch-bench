import json

from csbench.dataset import Task
from csbench.trackb_analysis import (
    Call,
    agy_calls,
    claude_calls,
    expand,
    names,
    rel,
    semble_roots,
    shown_files,
    spearman,
    uptake,
)

TASK = Task(
    "t1",
    "org/proj",
    "https://github.com/org/proj.git",
    "python",
    "abc",
    "Bug in x",
    "Verified",
    {"pkg/a.py": [(10, 19)], "pkg/b.py": [(1, 5)], "pkg/c.py": [(3, 4)]},
)


def answer(*files: str) -> str:
    locs = ", ".join(f'{{"file": "{f}", "start_line": 1}}' for f in files)
    return f'```json\n{{"locations": [{locs}]}}\n```'


def test_rel_strips_the_checkout_and_drops_outside_paths():
    assert rel("/home/user/proj/pkg/a.py", "proj") == "pkg/a.py"
    assert rel("./pkg/sub/../a.py", "proj") == "pkg/a.py"
    assert rel("/etc/passwd", "proj") == ""
    assert rel("../other/x.py", "proj") == ""
    assert rel(".", "proj") == ""


def test_expand_reads_a_tool_variable_as_the_tool():
    cmd = 'S="uvx --from semble[mcp] semble"; $S search "q" .'
    assert expand(cmd).endswith('semble search "q" .')
    assert expand("X=1; $X") == "X=1; $X"


def test_semble_roots_skip_option_values_and_stop_at_separators():
    cmd = ('semble search "save model" ./pkg --top-k 10; echo ---; '
           "semble search q --max-snippet-lines 5 2>&1 | head; semble find-related pkg/a.py 4 src")
    assert semble_roots(cmd, "proj") == ["pkg", ".", "src"]
    assert semble_roots('semble search "q" /home/user/proj/pkg/sub', "proj") == ["pkg/sub"]


def test_shown_files_resolve_semble_paths_against_the_searched_folder():
    out = json.dumps({"query": "q", "results": [{"file_path": "a.py"}, {"file_path": "x/b.py"}]})
    call = Call(True, 'semble search "q" ./pkg', out)
    assert shown_files(call, "semble", "proj") == {"pkg/a.py", "pkg/x/b.py"}


def test_shown_files_read_every_graphify_format():
    out = (
        "NODE Grid [src=pkg/a.py loc=L287 community=7]\n"
        "Node: X\n  Source:    pkg/b.py L77\n"
        "  <-- y [imports] [EXTRACTED] pkg/c.py:L4600\n"
        "Ambiguous: 'Z' matches 2 nodes\n  pkg/d.py\n    id: pkg_d_z\n"
    )
    found = shown_files(Call(True, "graphify explain X", out), "graphify", "proj")
    assert found == {"pkg/a.py", "pkg/b.py", "pkg/c.py", "pkg/d.py"}


def test_names_needs_a_path_boundary():
    assert names("sed -n 1,40p pkg/a.py", "pkg/a.py")
    assert names("/home/user/proj/pkg/a.py", "pkg/a.py")
    assert names("cat 'pkg/a.py'", "pkg/a.py")
    assert not names("cat pkg/a.pyc", "pkg/a.py")
    assert not names("cat xpkg/a.py", "pkg/a.py")


def test_claude_calls_pair_results_and_flag_only_real_tool_runs():
    lines = [
        json.dumps({"message": {"content": [
            {"type": "tool_use", "id": "1", "name": "Bash",
             "input": {"command": "ls graphify-out"}},
            {"type": "tool_use", "id": "2", "name": "Bash",
             "input": {"command": 'graphify query "x"'}},
            {"type": "tool_use", "id": "3", "name": "Read",
             "input": {"file_path": "/home/user/proj/pkg/a.py"}},
        ]}}),
        json.dumps({"message": {"content": [
            {"type": "tool_result", "tool_use_id": "2", "content": [{"text": "NODE n [src=a]"}]},
        ]}}),
    ]
    calls = claude_calls(lines, "graphify")
    assert [c.tool for c in calls] == [False, True, False]
    assert calls[1].output == "NODE n [src=a]"
    assert calls[2].text == "/home/user/proj/pkg/a.py"


def test_agy_calls_keep_the_last_update_of_each_step():
    def step(i, name, params, output):
        return json.dumps({"event": "step_update", "step_update": {
            "step_index": i, "step_type": "tool", "tool_name": name,
            "tool_info": {"parameters": params, "output": output}}})

    lines = [
        step(0, "run_command", {"CommandLine": 'semble search "q" .'}, ""),
        step(0, "run_command", {"CommandLine": 'semble search "q" .'}, "done"),
        step(1, "read_file", {"Path": "/home/user/proj/pkg/a.py"}, "code"),
        "not json",
    ]
    calls = agy_calls(lines, "semble")
    assert [(c.tool, c.output) for c in calls] == [(True, "done"), (False, "code")]


def test_uptake_counts_shown_opened_and_listed_against_the_agent_alone():
    shown = json.dumps({"results": [{"file_path": "a.py"}, {"file_path": "b.py"}]})
    s = {
        "calls": [
            Call(True, 'semble search "q" pkg', shown),
            Call(False, "sed -n 1,20p pkg/b.py", "..."),
        ],
        "record": {"result_text": answer("pkg/a.py", "pkg/c.py")},
    }
    base = {"calls": [], "record": {"result_text": answer("pkg/a.py")}}
    n = uptake(TASK, "semble", s, base, 20)
    assert n["needed"] == 3 and n["shown"] == 2
    assert n["shown_listed"] == 1 and n["shown_listed_alone"] == 1
    assert n["shown_opened_not_listed"] == 1 and n.get("shown_ignored", 0) == 0
    assert n["unshown_listed"] == 1
    assert (n["listed"], n["listed_alone"]) == (2, 1)
    assert (n["tool_calls"], n["own_calls"]) == (1, 1)


def test_spearman_handles_ties_and_direction():
    assert abs(spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-12
    assert abs(spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-12
    assert abs(spearman([1, 1, 2, 2], [1, 2, 1, 2])) < 1e-12
