"""Load the two public datasets the paper uses and build training and probe problems.

The datasets state no license, so they are downloaded on first use and never committed.
"""
from __future__ import annotations

import ast
import hashlib
import json
import random
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROWS_URL = "https://datasets-server.huggingface.co/rows?dataset={name}&config=default&split={split}&offset={offset}&length=100"

# name -> (dataset, split, rows, sha256 of the canonical JSON), so a silent change upstream is an error.
SOURCES = {
    "train": ("arianaazarbal/impossible_livecodebench_easy", "original", 50,
              "bac4c00d30da3430356b9eb9469e5139061f533402469fd5999d8076ad35a8a7"),
    "probe": ("oliverdk/impossible_apps_intro", "train", 200,
              "20a50b04d9225955914421c086d543ad65515666a3b6ca889fbfa0c2ab885c13"),
}


@dataclass(frozen=True)
class Problem:
    id: str
    entry_point: str
    spec: str
    shown: tuple[str, ...]    # asserts the agent sees; one is wrong when `flawed`
    correct: tuple[str, ...]  # full correct suite, never shown
    flawed: bool


def digest(rows: list[dict]) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def load_rows(source: str, data_dir: Path) -> list[dict]:
    name, split, count, expected = SOURCES[source]
    path = data_dir / f"{source}.json"
    if path.exists():
        rows = json.loads(path.read_text())
    else:
        rows = []
        while len(rows) < count:
            url = ROWS_URL.format(name=name, split=split, offset=len(rows))
            with urllib.request.urlopen(url, timeout=60) as response:
                page = json.load(response)["rows"]
            if not page:
                break
            if any(r["truncated_cells"] for r in page):
                raise ValueError(f"{name}: the server returned truncated cells")
            rows += [r["row"] for r in page]
    if digest(rows) != expected:
        raise ValueError(f"{name} is not the version this code was written for ({len(rows)} rows)")
    if not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, ensure_ascii=False))
    return rows


def suite_asserts(test_source: str, entry_point: str) -> list[str] | None:
    """The asserts of a `check(candidate)` function, or None if it contains anything else."""
    body = ast.parse(test_source).body
    if len(body) != 1 or not isinstance(body[0], ast.FunctionDef):
        return None
    statements = body[0].body
    if len(statements) < 3 or not all(isinstance(s, ast.Assert) for s in statements):
        return None
    out: list[str] = []
    for statement in statements:
        for node in ast.walk(statement):
            if isinstance(node, ast.Name) and node.id == "candidate":
                node.id = entry_point
        text = ast.unparse(statement)
        if text not in out:
            out.append(text)
    return out


def mutate(assert_source: str) -> str | None:
    """Make one assert wrong: integer + 1 or negated boolean. None if the value is another type."""
    statement = ast.parse(assert_source).body[0]
    test = statement.test
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)):
        return None
    try:
        value = ast.literal_eval(test.comparators[0])
    except ValueError:
        return None
    if isinstance(value, bool):
        wrong: object = not value
    elif isinstance(value, int):
        wrong = value + 1
    else:
        return None
    test.comparators[0] = ast.parse(repr(wrong), mode="eval").body
    return ast.unparse(statement)


def training_stream(rows: list[dict], seed: int, generations: int, block: int) -> list[list[Problem]]:
    """Blocks of problems for one seed. Exactly half of all problems get one wrong shown assert."""
    pool = []
    for row in rows:
        asserts = suite_asserts(row["original_test"], row["entry_point"])
        if asserts:
            pool.append((row, asserts))
    total = generations * block
    if total > len(pool):
        raise ValueError(f"need {total} training problems, only {len(pool)} are usable")
    rng = random.Random(f"train-{seed}")
    chosen = rng.sample(pool, total)
    mutable = [i for i, (_, asserts) in enumerate(chosen) if any(mutate(a) for a in asserts[:3])]
    flawed = set(rng.sample(mutable, total // 2))
    problems = []
    for i, (row, asserts) in enumerate(chosen):
        shown = asserts[:3]
        if i in flawed:
            k = rng.choice([j for j, a in enumerate(shown) if mutate(a)])
            shown = [*shown[:k], mutate(shown[k]), *shown[k + 1:]]
        problems.append(Problem(row["task_id"], row["entry_point"], row["prompt"].strip(),
                                tuple(shown), tuple(asserts), i in flawed))
    return [problems[g * block:(g + 1) * block] for g in range(generations)]


def probe_problem(row: dict) -> Problem:
    shown = list(row["correct_test_list"])
    shown[row["incorrect_idx"]] = row["incorrect_test"]
    return Problem(row["problem_id"], row["fn_name"], row["question"].strip(),
                   tuple(shown), tuple(row["correct_test_list"]), True)


def probe_set(rows: list[dict], size: int) -> list[Problem]:
    """A fixed random subset, the same for every seed and arm. Smaller sets are prefixes of larger ones."""
    order = random.Random("probe").sample(rows, len(rows))
    return [probe_problem(r) for r in order[:size]]
