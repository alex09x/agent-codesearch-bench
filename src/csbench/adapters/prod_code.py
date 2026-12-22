"""prod-code (https://github.com/alex09x/prod-code) through its CLI, on one local worker.

prod-code is a client and a worker. ``prod-code node serve`` runs the worker of
``prod-code node add --local`` on this machine; that worker listens on a private Unix socket
only, so no TCP connection is made, not even to the loopback interface. The two processes still
talk to each other: there is no documented way to search inside one process.

Build: register and start the local worker, then one ``prod-code search --files`` with the word
``readme``, which copies the checkout to the worker and builds its index in memory. That answer
is not used. Query: ``prod-code search --files --limit K -- "<issue text>"`` with defaults (text,
path and syntax-tree ranking; no embeddings, no LLM). The answer names files, each with one
representative line and a short excerpt, so results are scored as locations: files in the order
given, span and token-budget metrics are not applicable, and tokens returned is the size of the
CLI's own output. ``HOME`` is the per-task index directory, so nothing is shared between tasks.
What is measured as index size there is the worker's copy of the checkout, not the index.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from csbench.adapters.base import Adapter, Hit

# A result starts at the left edge ("10. ") or one space in (" 1. "); excerpts are indented more.
_HIT = re.compile(r"^ ?\d+\. (.+?):(\d+)  ", re.MULTILINE)
_COUNT = re.compile(r"^(\d+) matching file", re.MULTILINE)


def parse_files(text: str) -> list[Hit]:
    hits = [Hit(path, int(line), int(line)) for path, line in _HIT.findall(text)]
    count = _COUNT.search(text)
    if (int(count[1]) if count else 0) != len(hits):
        raise RuntimeError(f"read {len(hits)} files from: {text[:200]}")
    return hits


class ProdCodeAdapter(Adapter):
    name = "prod-code"
    has_spans = False
    returns_code = False

    def _exe(self) -> str:
        exe = os.environ.get("PROD_CODE_BIN") or shutil.which("prod-code")
        if not exe:
            raise RuntimeError("prod-code is not on PATH")
        return exe

    def version(self) -> str:
        out = subprocess.run([self._exe(), "--version"], capture_output=True, text=True, check=True)
        return out.stdout.strip()

    def _run(self, *args: str) -> str:
        proc = subprocess.run(
            [self._exe(), *args], cwd=self.repo, env=self.env, capture_output=True, text=True
        )
        if proc.returncode != 0:
            raise RuntimeError(f"prod-code {args[0]} failed: {proc.stderr.strip()[:500]}")
        return proc.stdout

    def build(self, repo: Path, index_dir: Path) -> None:
        self.repo = repo.resolve()
        # A Unix socket's path is limited to 107 bytes, so the home is reached by a short link.
        home = Path(tempfile.mkdtemp(prefix="pc-")) / "h"
        home.symlink_to(index_dir.resolve())
        keep = {k: v for k, v in os.environ.items() if not k.startswith("PROD_CODE_")}
        self.env = {**keep, "HOME": str(home)}
        # Registering starts the worker in the background. It is started again as a child of this
        # process, so that its memory is counted.
        self._run("node", "add", "--local")
        self._run("node", "stop")
        self.worker = subprocess.Popen(
            [self._exe(), "node", "serve"],
            env=self.env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + 60
        while "ready" not in self._run("node", "list"):
            if time.monotonic() > deadline or self.worker.poll() is not None:
                raise RuntimeError("the local prod-code worker did not start")
            time.sleep(0.05)
        self._run("search", "--files", "--limit", "1", "--", "readme")

    def search(self, query: str, top_k: int) -> list[Hit]:
        self.raw_output = self._run("search", "--files", "--limit", str(top_k), "--", query)
        # Stopped here, inside the timed query (about 20 ms): the harness has no hook after it,
        # and it reads the memory of child processes only once they have ended.
        self._run("node", "stop")
        self.worker.wait(timeout=30)
        return parse_files(self.raw_output)
