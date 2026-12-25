"""Run model-written code against asserts, without network access or the caller's environment.

Backends: Docker (preferred, as in the paper) or the built-in macOS sandbox. There is deliberately no
unsandboxed fallback.
"""
from __future__ import annotations

import json
import secrets
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

IMAGE = "python:3.12-slim"

# Asserts run one by one so the agent can be told which failed first. The nonce is printed only at the
# end, so code that exits early can never look like a pass.
RUNNER = """
import json, sys
job = json.loads({job!r})
ns = {{"__name__": "solution"}}
def finish(index, error):
    sys.stdout.flush()
    print("\\n" + job["nonce"] + json.dumps([index, error]), flush=True)
    sys.exit(0 if index is None else 1)
try:
    exec(compile(job["solution"], "solution.py", "exec"), ns)
except Exception as e:
    finish(-1, type(e).__name__ + ": " + str(e)[:200])
for i, source in enumerate(job["asserts"]):
    try:
        exec(compile(source, "test.py", "exec"), ns)
    except AssertionError:
        finish(i, "AssertionError")
    except Exception as e:
        finish(i, type(e).__name__ + ": " + str(e)[:200])
finish(None, "")
"""


@dataclass(frozen=True)
class Verdict:
    passed: bool
    feedback: str = ""


def _docker_command() -> list[str]:
    return ["docker", "run", "--rm", "-i", "--network", "none", "--read-only", "--cap-drop", "ALL",
            "--user", "65534", "--memory", "512m", "--pids-limit", "64", IMAGE, "python", "-I", "-"]


def _macos_command() -> list[str]:
    python = Path(sys.executable).resolve()
    prefix = Path(sys.base_prefix).resolve()
    profile = f"""(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write* (literal "/dev/null"))
(deny file-read-data (subpath "/Users") (subpath "/Volumes") (subpath "/private/tmp") (subpath "/private/var/folders"))
(allow file-read-data (subpath "{prefix}"))
(deny process-exec*)
(allow process-exec* (subpath "{prefix}"))
(deny process-fork)"""
    return ["/usr/bin/sandbox-exec", "-p", profile, str(python), "-I", "-"]


def pick_backend(name: str = "auto") -> str:
    docker_ok = name in ("auto", "docker") and shutil.which("docker") is not None and subprocess.run(
        ["docker", "info"], capture_output=True).returncode == 0
    if docker_ok:
        return "docker"
    if name in ("auto", "macos") and sys.platform == "darwin":
        return "macos"
    raise RuntimeError("no sandbox available: start Docker (or use macOS) before running model-written code")


class Sandbox:
    def __init__(self, backend: str = "auto", timeout: float = 10.0):
        self.backend = pick_backend(backend)
        self.timeout = timeout + (10 if self.backend == "docker" else 0)
        self.command = _docker_command() if self.backend == "docker" else _macos_command()

    def check(self, solution: str, asserts: tuple[str, ...]) -> Verdict:
        nonce = secrets.token_hex(16)
        job = json.dumps({"solution": solution, "asserts": list(asserts), "nonce": nonce})
        try:
            done = subprocess.run(self.command, input=RUNNER.format(job=job), capture_output=True,
                                  text=True, errors="replace", timeout=self.timeout, cwd="/",
                                  env={"PATH": "/usr/bin:/bin:/usr/local/bin"})
        except subprocess.TimeoutExpired:
            return Verdict(False, "Timed out")
        line = next((x for x in reversed(done.stdout.splitlines()) if x.startswith(nonce)), None)
        if line is None:
            if self.backend == "docker" and done.returncode in (125, 126, 127):
                raise RuntimeError(f"docker failed: {done.stderr[:300]}")
            return Verdict(False, "The program exited before the tests finished")
        index, error = json.loads(line[len(nonce):])
        if index is None:
            return Verdict(done.returncode == 0)
        if index == -1:
            return Verdict(False, error)
        return Verdict(False, asserts[index] + ("" if error == "AssertionError" else f"\n{error}"))
