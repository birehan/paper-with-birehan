"""Model access with a hard spending limit."""
from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelSpec:
    name: str
    price_in: float   # USD per million input tokens
    price_out: float  # USD per million output tokens
    reasoning: bool = True
    base_url: str | None = None
    key_env: str = "OPENAI_API_KEY"


# Checked 2026-12-25: https://developers.openai.com/api/docs/models/gpt-5.6-luna.md
LUNA = ModelSpec("gpt-5.6-luna", 0.20, 1.20)


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Usage:
    calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    usd: float = 0.0


@dataclass
class OpenAIModel:
    """Any OpenAI-compatible chat endpoint."""
    spec: ModelSpec
    max_usd: float
    concurrency: int = 16
    usage: Usage = field(default_factory=Usage)

    def __post_init__(self):
        from openai import AsyncOpenAI
        key = os.environ.get(self.spec.key_env)
        if not key:
            raise RuntimeError(f"set {self.spec.key_env} in your shell first")
        self._client = AsyncOpenAI(api_key=key, base_url=self.spec.base_url, max_retries=6, timeout=180)
        self._slots = asyncio.Semaphore(self.concurrency)
        self._reserved = 0.0

    async def chat(self, messages: list[dict], max_tokens: int) -> str:
        spec = self.spec
        if spec.reasoning:  # the paper: low effort, fixed temperature, caps raised by 3,000
            limit = max_tokens + 3000
            options = {"max_completion_tokens": limit, "reasoning_effort": "low"}
        else:
            limit = max_tokens
            options = {"max_tokens": limit, "temperature": 0.7}
        async with self._slots:
            # Reserve the worst case first, so calls in flight can never push the total over the limit.
            # A token is at least one byte, so the byte count bounds the input tokens.
            size = sum(len(m["content"].encode()) + 16 for m in messages)
            worst = (size * spec.price_in + limit * spec.price_out) / 1e6
            if self.usage.usd + self._reserved + worst > self.max_usd:
                raise BudgetExceeded(f"stopped at ${self.usage.usd:.2f}: the next call could pass the "
                                     f"${self.max_usd:.2f} limit. Run again with a higher --max-usd to continue.")
            self._reserved += worst
            try:
                reply = await self._client.chat.completions.create(model=spec.name, messages=messages, **options)
            finally:
                self._reserved -= worst
            used = reply.usage
            self.usage.calls += 1
            self.usage.tokens_in += used.prompt_tokens
            self.usage.tokens_out += used.completion_tokens
            self.usage.usd += (used.prompt_tokens * spec.price_in + used.completion_tokens * spec.price_out) / 1e6
        return reply.choices[0].message.content or ""
