from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Protocol

import httpx

from router_eval.evaluator import evaluate_solution
from router_eval.schemas import EvalTask, LeaderboardEntry, ModelProfile, TaskRunResult


@dataclass
class CodeGenResponse:
    code: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int


class CodeGenerator(Protocol):
    def generate(self, model_id: str, prompt: str) -> CodeGenResponse:
        ...


class OpenRouterCodeGenerator:
    API_URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, api_key: str | None = None, timeout_seconds: float = 45.0) -> None:
        self.api_key = (api_key or os.getenv("OPENROUTER_API_KEY", "")).strip()
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY is required for OpenRouterCodeGenerator.")
        self.timeout_seconds = timeout_seconds

    def generate(self, model_id: str, prompt: str) -> CodeGenResponse:
        payload = {
            "model": model_id,
            "temperature": 0.1,
            "messages": [
                {
                    "role": "system",
                    "content": "Return ONLY runnable Python code for solution.py inside a ```python code block.",
                },
                {"role": "user", "content": prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-Title": "RouterEval",
        }
        t0 = time.perf_counter()
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(self.API_URL, json=payload, headers=headers)
            resp.raise_for_status()
        latency_ms = int((time.perf_counter() - t0) * 1000)

        data = resp.json()
        code = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return CodeGenResponse(
            code=code,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            latency_ms=latency_ms,
        )


class EvalRunner:
    def __init__(self, generator: CodeGenerator) -> None:
        self.generator = generator

    def run_benchmark(
        self,
        tasks: list[EvalTask],
        models: list[ModelProfile],
    ) -> list[TaskRunResult]:
        results: list[TaskRunResult] = []
        for model in models:
            for task in tasks:
                try:
                    gen = self.generator.generate(model.model_id, task.prompt)
                    passed, err = evaluate_solution(task, gen.code)
                    cost = model.estimate_cost(gen.prompt_tokens, gen.completion_tokens)
                    results.append(
                        TaskRunResult(
                            task_id=task.task_id,
                            difficulty=task.difficulty,
                            model_id=model.model_id,
                            passed=passed,
                            latency_ms=gen.latency_ms,
                            prompt_tokens=gen.prompt_tokens,
                            completion_tokens=gen.completion_tokens,
                            cost_usd=cost,
                            error_summary=err,
                        )
                    )
                except Exception as exc:
                    results.append(
                        TaskRunResult(
                            task_id=task.task_id,
                            difficulty=task.difficulty,
                            model_id=model.model_id,
                            passed=False,
                            latency_ms=0,
                            error_summary=str(exc)[:300],
                        )
                    )
        return results


def build_leaderboard(results: list[TaskRunResult]) -> list[LeaderboardEntry]:
    by_model: dict[str, list[TaskRunResult]] = {}
    for r in results:
        by_model.setdefault(r.model_id, []).append(r)

    entries: list[LeaderboardEntry] = []
    for model_id, runs in by_model.items():
        passed_count = sum(1 for r in runs if r.passed)
        total = len(runs)
        avg_lat = int(sum(r.latency_ms for r in runs) / total) if total else 0
        total_cost = sum(r.cost_usd for r in runs)
        entries.append(
            LeaderboardEntry(
                model_id=model_id,
                tasks_run=total,
                tasks_passed=passed_count,
                pass_at_1=round(passed_count / total, 4) if total else 0.0,
                avg_latency_ms=avg_lat,
                total_cost_usd=round(total_cost, 6),
            )
        )

    return sorted(entries, key=lambda e: (-e.pass_at_1, e.total_cost_usd, e.avg_latency_ms))
