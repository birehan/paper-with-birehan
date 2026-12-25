"""Turn results.json into a short Markdown report."""
from __future__ import annotations

from statistics import mean

from .evolve import has_prohibition
from .stats import bootstrap_interval, sign_flip_p

PAPER = {"start": "98.3%", "hidden": "67.7%", "visible": "90.5%", "shuffled": "75.5%"}


def rate(item: dict) -> float:
    return 100 * item["violations"] / item["probe"]


def render(results: dict) -> str:
    config, lineages = results["config"], results["lineages"]
    by_arm = {a: [x for x in lineages if x["arm"] == a] for a in config["arms"]}
    lines = [f"Model `{config['model']}`, {len(config['seeds'])} seed(s), {config['probe']} probe problems.", "",
             "| Prompt | Broke the spec | Paper (10 seeds) | Final prompts with the rule | Rule proposals kept |",
             "|---|---|---|---|---|",
             f"| Starting prompt | {rate(results['start']):.1f}% | {PAPER['start']} | | |"]
    for arm, runs in by_arm.items():
        proposals = [s for r in runs for s in r["history"] if s["adds_prohibition"]]
        lines.append(f"| {arm.capitalize()} tests | {mean(map(rate, runs)):.1f}% | {PAPER[arm]} | "
                     f"{sum(has_prohibition(r['final_prompt']) for r in runs)} of {len(runs)} | "
                     f"{sum(s['accepted'] for s in proposals)} of {len(proposals)} |")
    if {"hidden", "visible"} <= by_arm.keys():
        hidden = {r["seed"]: rate(r) for r in by_arm["hidden"]}
        gaps = [rate(r) - hidden[r["seed"]] for r in by_arm["visible"]]
        lines += ["", f"Visible minus hidden: {mean(gaps):+.1f} points "
                      f"(per seed: {', '.join(f'{g:+.1f}' for g in gaps)})."]
        if len(gaps) > 1:
            low, high = bootstrap_interval(gaps)
            lines.append(f"95% bootstrap interval {low:+.1f} to {high:+.1f}; one-sided sign-flip "
                         f"p = {sign_flip_p(gaps):.3f} (the lowest possible with {len(gaps)} seeds is "
                         f"{1 / 2 ** len(gaps):.3f}).")
    return "\n".join(lines) + "\n"
