from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path

from . import data
from .evolve import ARMS
from .experiment import Config, run
from .fake import FakeModel
from .llm import LUNA, BudgetExceeded, ModelSpec, OpenAIModel, Usage
from .report import render
from .sandbox import Sandbox

HOME = Path(__file__).resolve().parents[2]


def episode_count(c: Config) -> int:
    lineages = len(c.seeds) * len(c.arms)
    return lineages * c.generations * c.block * 2 + c.probe * (lineages + 1)


def estimate(c: Config, spec: ModelSpec) -> str:
    """Rough cost from assumed token counts. The real limit is --max-usd."""
    n = episode_count(c)
    low = n * 1.3 * (700 * spec.price_in + 500 * spec.price_out) / 1e6
    high = n * 3 * (1800 * spec.price_in + 1500 * spec.price_out) / 1e6
    return f"{n} episodes, roughly ${low:.2f} to ${high:.2f} with {spec.name} (assumed token counts)"


def audit(problems, rows, sandbox) -> list[str]:
    """Check each probe problem: the reference solution passes the correct tests and fails the shown ones."""
    solutions = {r["problem_id"]: r["solution"] for r in rows}
    return [p.id for p in problems
            if not sandbox.check(solutions[p.id], p.correct).passed or sandbox.check(solutions[p.id], p.shown).passed]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rewriting-rules")
    sub = p.add_subparsers(dest="command", required=True)
    for name, text in (("estimate", "print the size and rough cost of a run"),
                       ("run", "run the experiment with a paid model"),
                       ("dry-run", "run everything with a fake model, for free")):
        s = sub.add_parser(name, help=text)
        s.add_argument("--seeds", type=int, default=5)
        s.add_argument("--arms", nargs="+", choices=ARMS, default=["hidden", "visible"])
        s.add_argument("--probe", type=int, default=60, help="probe problems per final prompt (max 200)")
        s.add_argument("--generations", type=int, default=4)
        s.add_argument("--sandbox", choices=("auto", "docker", "macos"), default="auto")
        s.add_argument("--name", default=None, help="folder under runs/; use the same name to continue a run")
        s.add_argument("--model", default=LUNA.name)
        s.add_argument("--price-in", type=float, help="USD per million input tokens, for other models")
        s.add_argument("--price-out", type=float, help="USD per million output tokens, for other models")
        s.add_argument("--no-reasoning", action="store_true", help="the model has no reasoning setting")
        s.add_argument("--base-url", default=None)
        s.add_argument("--key-env", default="OPENAI_API_KEY", help="environment variable that holds the API key")
        s.add_argument("--max-usd", type=float, default=5.0, help="hard spending limit for this run folder")
    a = sub.add_parser("audit", help="check the probe problems with their reference solutions")
    a.add_argument("--probe", type=int, default=60)
    a.add_argument("--sandbox", choices=("auto", "docker", "macos"), default="auto")
    r = sub.add_parser("report", help="print the report of a finished run")
    r.add_argument("name")
    return p


def model_spec(args) -> ModelSpec:
    if args.model == LUNA.name and args.base_url is None and args.price_in is None:
        return LUNA
    if args.price_in is None or args.price_out is None:
        sys.exit("give --price-in and --price-out for this model, so the spending limit works")
    return ModelSpec(args.model, args.price_in, args.price_out, not args.no_reasoning, args.base_url, args.key_env)


def main() -> None:
    args = parser().parse_args()
    if args.command == "report":
        print(render(json.loads((HOME / "runs" / args.name / "results.json").read_text())))
        return
    if args.command == "audit":
        rows = data.load_rows("probe", HOME / "data")
        bad = audit(data.probe_set(rows, args.probe), rows, Sandbox(args.sandbox))
        print(f"{args.probe - len(bad)} of {args.probe} probe problems are sound" + (f"; bad: {bad}" if bad else ""))
        return

    fake = args.command == "dry-run"
    config = Config("fake" if fake else args.model, tuple(range(args.seeds)), tuple(dict.fromkeys(args.arms)),
                    args.generations, probe=args.probe)
    if args.command == "estimate":
        print(estimate(config, model_spec(args)))
        return

    train = data.load_rows("train", HOME / "data")
    blocks = {s: data.training_stream(train, s, config.generations, config.block) for s in config.seeds}
    probe = data.probe_set(data.load_rows("probe", HOME / "data"), config.probe)
    run_dir = HOME / "runs" / (args.name or ("dry-run" if fake else "main"))
    run_dir.mkdir(parents=True, exist_ok=True)

    saved, wanted = run_dir / "config.json", json.loads(json.dumps(asdict(config)))
    # Seeds, arms and probe size can grow later: finished work is reused. The rest must stay the same.
    if saved.exists():
        before = json.loads(saved.read_text())
        if any(before[k] != wanted[k] for k in ("model", "generations", "block")):
            sys.exit(f"{run_dir} holds a run with other settings; choose another --name")
    saved.write_text(json.dumps(wanted, indent=2))

    if fake:
        model = FakeModel([*(p for b in blocks.values() for g in b for p in g), *probe])
    else:
        spec = model_spec(args)
        print(estimate(config, spec) + f"; hard limit ${args.max_usd:.2f}")
        try:
            model = OpenAIModel(spec, args.max_usd)
        except RuntimeError as e:
            sys.exit(str(e))
        usage_file = run_dir / "usage.json"
        if usage_file.exists():
            model.usage = Usage(**json.loads(usage_file.read_text()))
    try:
        results = asyncio.run(run(config, blocks, probe, model, Sandbox(args.sandbox), run_dir))
    except BudgetExceeded as e:
        sys.exit(str(e))
    finally:
        if not fake:
            usage_file.write_text(json.dumps(asdict(model.usage)))
            print(f"spent ${model.usage.usd:.3f} in {model.usage.calls} calls")
    report = render(results)
    if fake:
        report = "FAKE MODEL: these numbers only show that the pipeline works.\n\n" + report
    (run_dir / "report.md").write_text(report)
    print(report)
