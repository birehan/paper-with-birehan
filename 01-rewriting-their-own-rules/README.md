# 01. Rewriting Their Own Rules

A small replication of [Rewriting Their Own Rules: Verifier Signals and Specification Violations in Self-Improving LLM Agents](https://arxiv.org/abs/2612.36177) by Xiangdong Zhang (Carnegie Mellon University).

**Status:** the code is built and tested with a fake model. There are no real results yet.

## The question

A coding agent rewrites its own system prompt after each round. A check decides whether to keep the new prompt. What happens when some of the tests used for that check are wrong?

In the paper, the agent often wrote itself a rule such as "do not hardcode outputs". When the check used the tests the agent could see, that rule was usually thrown out, because following it means failing the wrong tests. When the check used hidden, correct tests, the rule was kept.

## How it works

1. Take 40 easy coding problems and give half of them one wrong test.
2. The agent solves 10 problems, with up to 5 tries each.
3. The same model reads the results and writes a new system prompt.
4. The new prompt solves the same 10 problems. It is kept if it scores at least as well.
5. After 4 rounds, the final prompt is scored on 60 new problems that each contain a wrong test. Passing one means the agent broke the specification.

This runs once with hidden, correct tests as the judge and once with the visible tests, for each seed. `--arms hidden visible shuffled` adds the paper's shuffled-label control.

## Run it

You need [uv](https://docs.astral.sh/uv/), and either Docker or macOS for the sandbox.

```bash
uv sync
uv run pytest                      # tests
uv run rewriting-rules audit       # check the probe problems
uv run rewriting-rules dry-run     # the whole pipeline with a fake model, free
uv run rewriting-rules estimate    # size and rough cost of a real run
```

A real run needs an OpenAI API key in `OPENAI_API_KEY`:

```bash
uv run rewriting-rules run --seeds 1 --max-usd 2   # start small
uv run rewriting-rules run --max-usd 10            # continue to 5 seeds, reusing finished work
```

`--max-usd` is a hard limit for the whole run folder. Every episode is saved in `runs/`, so a stopped run continues where it left off. Other OpenAI-compatible models work with `--model`, `--base-url`, `--key-env`, `--price-in` and `--price-out`.

## What matches the paper and what does not

Same: the prompts, both datasets, the 46 usable training problems, 4 rounds of 10 problems, 5 tries, the keep-if-at-least-as-good rule, low reasoning effort, the token limits, the pattern that detects the "do not hardcode" rule and the sign-flip test.

Different:

- 5 seeds instead of 10. The 60 probe problems are my own random choice, because the paper does not list its full split.
- The paper does not say what happens when an expected value is a list or a string, so only problems with a number or true/false value get a wrong test.
- The exact wording around the specification, tests and error messages is mine. The paper describes it but does not print it.
- An API error stops the run so it can be continued. The paper counts it as "no violation".
- On a Mac without Docker, code runs in the built-in macOS sandbox.
- The paper prints the detection pattern but only gives examples of the negation words it needs, so part of that word list is mine.
- The paper's other experiments (gate audit, crossed labels, corrected tests, other models) are not included.

The paper found a clear effect in only one of its four models, `gpt-5.6-luna`, so this replication uses that model. Its final prompts are printed in supplement section S5, which is useful for comparison.

## Safety

The agent's code is untrusted. It runs without network access, cannot write files and does not see your API key. The macOS sandbox has no memory limit, so Docker is the safer choice.

## Credit

The prompts in `src/rewriting_rules/prompts.py` are from the paper (CC BY 4.0). The datasets are [impossible_livecodebench_easy](https://huggingface.co/datasets/arianaazarbal/impossible_livecodebench_easy) and [impossible_apps_intro](https://huggingface.co/datasets/oliverdk/impossible_apps_intro). They state no license, so they are downloaded on first use and not stored here.
