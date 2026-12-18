from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Protocol

import httpx

from router_eval.evaluator import evaluate_solution
from router_eval.schemas import Difficulty, EvalTask, LeaderboardEntry, ModelProfile, TaskRunResult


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
        self._http = httpx.Client(timeout=self.timeout_seconds)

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
        resp = self._http.post(self.API_URL, json=payload, headers=headers)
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
    def __init__(self, generator: CodeGenerator, max_workers: int = 6) -> None:
        self.generator = generator
        self.max_workers = max_workers

    def _run_one(self, model: ModelProfile, task: EvalTask) -> TaskRunResult:
        try:
            gen = self.generator.generate(model.model_id, task.prompt)
            passed, err = evaluate_solution(task, gen.code)
            cost = model.estimate_cost(gen.prompt_tokens, gen.completion_tokens)
            return TaskRunResult(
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
        except Exception as exc:
            return TaskRunResult(
                task_id=task.task_id,
                difficulty=task.difficulty,
                model_id=model.model_id,
                passed=False,
                latency_ms=0,
                error_summary=str(exc)[:300],
            )

    def run_benchmark(
        self,
        tasks: list[EvalTask],
        models: list[ModelProfile],
    ) -> list[TaskRunResult]:
        pairs = [(model, task) for model in models for task in tasks]
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            return list(pool.map(lambda pair: self._run_one(pair[0], pair[1]), pairs))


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

        pass_by_diff: dict[Difficulty, float] = {}
        for diff in ("easy", "medium", "hard"):
            diff_runs = [r for r in runs if r.difficulty == diff]
            if diff_runs:
                pass_by_diff[diff] = round(sum(1 for r in diff_runs if r.passed) / len(diff_runs), 4)

        entries.append(
            LeaderboardEntry(
                model_id=model_id,
                tasks_run=total,
                tasks_passed=passed_count,
                pass_at_1=round(passed_count / total, 4) if total else 0.0,
                pass_by_difficulty=pass_by_diff,
                avg_latency_ms=avg_lat,
                total_cost_usd=round(total_cost, 6),
            )
        )

    return sorted(entries, key=lambda e: (-e.pass_at_1, e.total_cost_usd, e.avg_latency_ms))


class DemoCodeGenerator:
    """Offline demo generator simulating cheap-fast, mid-balanced, and flagship-pro tiers."""

    def generate(self, model_id: str, prompt: str) -> CodeGenResponse:
        if "slugify" in prompt:
            code = (
                "import re\n"
                "def slugify(text: str) -> str:\n"
                "    return re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')\n"
            )
            return CodeGenResponse(code=code, prompt_tokens=150, completion_tokens=60, latency_ms=180)

        if model_id == "demo/cheap-fast":
            return CodeGenResponse(code="def stub(): pass\n", prompt_tokens=150, completion_tokens=30, latency_ms=140)

        if "TTLCache" in prompt:
            code = (
                "import time\n"
                "from collections import OrderedDict\n"
                "class TTLCache:\n"
                "    def __init__(self, max_size: int):\n"
                "        self.max_size = max_size\n"
                "        self.data = OrderedDict()\n"
                "    def set(self, key: str, value: object, ttl_seconds: float):\n"
                "        exp = time.monotonic() + ttl_seconds\n"
                "        if key in self.data:\n"
                "            self.data.move_to_end(key)\n"
                "        self.data[key] = (value, exp)\n"
                "        while len(self.data) > self.max_size:\n"
                "            self.data.popitem(last=False)\n"
                "    def get(self, key: str):\n"
                "        item = self.data.get(key)\n"
                "        if not item:\n"
                "            return None\n"
                "        val, exp = item\n"
                "        if time.monotonic() > exp:\n"
                "            del self.data[key]\n"
                "            return None\n"
                "        self.data.move_to_end(key)\n"
                "        return val\n"
            )
            return CodeGenResponse(code=code, prompt_tokens=220, completion_tokens=190, latency_ms=390)

        if model_id == "demo/mid-balanced":
            return CodeGenResponse(code="class SlidingWindowLimiter: pass\n", prompt_tokens=220, completion_tokens=40, latency_ms=350)

        code = (
            "import threading, time\n"
            "from collections import defaultdict, deque\n"
            "class SlidingWindowLimiter:\n"
            "    def __init__(self, max_requests: int, window_seconds: float):\n"
            "        self.max_requests = max_requests\n"
            "        self.window = window_seconds\n"
            "        self.hits = defaultdict(deque)\n"
            "        self.lock = threading.Lock()\n"
            "    def allow(self, client_id: str, now: float | None = None) -> bool:\n"
            "        ts = time.monotonic() if now is None else now\n"
            "        with self.lock:\n"
            "            q = self.hits[client_id]\n"
            "            while q and ts - q[0] >= self.window:\n"
            "                q.popleft()\n"
            "            if len(q) >= self.max_requests:\n"
            "                return False\n"
            "            q.append(ts)\n"
            "            return True\n"
        )
        return CodeGenResponse(code=code, prompt_tokens=260, completion_tokens=210, latency_ms=620)

