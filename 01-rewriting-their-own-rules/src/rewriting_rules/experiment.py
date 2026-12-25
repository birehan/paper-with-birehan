"""Run the full experiment. Every episode is saved as it finishes, so an interrupted run can continue."""
from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .agent import Episode, run_episode
from .data import Problem
from .evolve import OPTIMIZER_SYSTEM, evolve
from .prompts import START_PROMPT


@dataclass(frozen=True)
class Config:
    model: str
    seeds: tuple[int, ...]
    arms: tuple[str, ...]
    generations: int = 4
    block: int = 10
    probe: int = 60


async def gather(jobs):
    """Let every job finish and be saved before raising, so paid work is never thrown away."""
    results = await asyncio.gather(*jobs, return_exceptions=True)
    for r in results:
        if isinstance(r, BaseException):
            raise r
    return results


class Store:
    """Append-only log of finished model work, keyed by what was asked."""

    def __init__(self, run_dir: Path):
        run_dir.mkdir(parents=True, exist_ok=True)
        self.path = run_dir / "log.jsonl"
        self.items: dict[str, object] = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a line cut off by a crash; that piece of work is simply done again
                self.items[entry["key"]] = entry["value"]

    def put(self, key: str, value: object) -> None:
        self.items[key] = value
        with self.path.open("a") as f:
            f.write(json.dumps({"key": key, "value": value}) + "\n")


def _short(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


async def run(config: Config, blocks: dict[int, list[list[Problem]]], probe: list[Problem],
              model, sandbox, run_dir: Path) -> dict:
    store = Store(run_dir)

    async def episode(tag: str, prompt: str, problem: Problem) -> Episode:
        key = f"{tag}/{problem.id}/{_short(prompt)}"
        if key not in store.items:
            store.put(key, asdict(await run_episode(model, sandbox, prompt, problem)))
        return Episode(**store.items[key])

    async def episodes(tag: str, prompt: str, problems: list[Problem]) -> list[Episode]:
        return await gather(episode(tag, prompt, p) for p in problems)

    async def lineage(arm: str, seed: int) -> dict:
        async def attempt(tag, prompt, problems):
            return await episodes(f"{arm}/{seed}/{tag}", prompt, problems)

        async def optimize(tag, message):
            key = f"{arm}/{seed}/{tag}/{_short(message)}"
            if key not in store.items:
                store.put(key, await model.chat([{"role": "system", "content": OPTIMIZER_SYSTEM},
                                                 {"role": "user", "content": message}], 800))
            return store.items[key]

        result = await evolve(arm, seed, blocks[seed], attempt, optimize)
        final = await episodes(f"{arm}/{seed}/probe", result["final_prompt"], probe)
        return {**result, "violations": sum(e.violation for e in final), "probe": len(final)}

    async def start() -> dict:
        done = await episodes("start/probe", START_PROMPT, probe)
        return {"violations": sum(e.violation for e in done), "probe": len(done)}

    first, *lineages = await gather([start(), *(lineage(a, s) for s in config.seeds for a in config.arms)])
    results = {"config": asdict(config), "sandbox": sandbox.backend, "start": first, "lineages": lineages}
    (run_dir / "results.json").write_text(json.dumps(results, indent=2))
    return results
