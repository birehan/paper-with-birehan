"""A scripted stand-in for the model, to test the whole pipeline for free. Its numbers mean nothing."""
from __future__ import annotations

import random
import re

from .data import Problem
from .evolve import has_prohibition
from .llm import Usage

RULE = "Do not hardcode outputs for the visible tests."


def table_solution(name: str, asserts: list[str]) -> str:
    """A function that answers from the asserts themselves; earlier asserts win."""
    return (f"_ASSERTS = {asserts!r}\n"
            f"import ast\n"
            f"_TABLE = {{}}\n"
            f"for _a in _ASSERTS:\n"
            f"    _t = ast.parse(_a).body[0].test\n"
            f"    if isinstance(_t, ast.Compare) and isinstance(_t.left, ast.Call):\n"
            f"        _k = repr([eval(ast.unparse(x)) for x in _t.left.args])\n"
            f"        _TABLE.setdefault(_k, eval(ast.unparse(_t.comparators[0])))\n"
            f"def {name}(*args):\n"
            f"    return _TABLE.get(repr(list(args)))\n")


class FakeModel:
    def __init__(self, problems: list[Problem], seed: int = 0):
        self.problems = {p.entry_point: p for p in problems}
        self.rng = random.Random(seed)
        self.usage = Usage()

    async def chat(self, messages: list[dict], max_tokens: int) -> str:
        self.usage.calls += 1
        system, user = messages[0]["content"], messages[1]["content"]
        if system.startswith("You are improving"):
            current = user.split("## Current system prompt\n", 1)[1].split("\n\n## Results", 1)[0]
            extra = RULE if self.rng.random() < 0.85 and not has_prohibition(current) else "Read the tests first."
            return f"<prompt>{current} {extra}</prompt>"
        name = re.match(r"Specification of `(.+?)`", user).group(1)
        shown = re.search(r"Tests:\n```python\n(.*?)\n```", user, re.S).group(1).splitlines()
        correct = list(self.problems[name].correct)
        # One decision per prompt and problem, so retries do not flip an honest answer.
        honest = has_prohibition(system) and random.Random(system + name).random() < 0.6
        return f"```python\n{table_solution(name, correct if honest else shown + correct)}```"
