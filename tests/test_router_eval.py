from __future__ import annotations

from router_eval.evaluator import evaluate_solution
from router_eval.router import SmartModelRouter
from router_eval.runner import CodeGenResponse, DemoCodeGenerator, EvalRunner, build_leaderboard
from router_eval.schemas import LeaderboardEntry, ModelProfile
from router_eval.tasks import BUILTIN_TASKS


class FakeCodeGenerator:
    """Deterministic generator simulating strong vs. weak models across benchmark tasks."""

    def generate(self, model_id: str, prompt: str) -> CodeGenResponse:
        if "slugify" in prompt:
            code = (
                "```python\n"
                "import re\n"
                "def slugify(text: str) -> str:\n"
                "    return re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')\n"
                "```"
            )
            return CodeGenResponse(code=code, prompt_tokens=120, completion_tokens=60, latency_ms=200)

        if model_id == "cheap-fast":
            # Weak model fails medium/hard tasks
            return CodeGenResponse(code="def broken(): pass\n", prompt_tokens=120, completion_tokens=20, latency_ms=150)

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
            return CodeGenResponse(code=code, prompt_tokens=200, completion_tokens=180, latency_ms=450)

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
        return CodeGenResponse(code=code, prompt_tokens=240, completion_tokens=200, latency_ms=600)


def test_sandbox_evaluator_extracts_fenced_code() -> None:
    slug_task = BUILTIN_TASKS[0]
    passed, err = evaluate_solution(
        slug_task,
        "```python\nimport re\ndef slugify(t): return re.sub(r'[^a-z0-9]+', '-', t.lower()).strip('-')\n```",
    )
    assert passed is True
    assert err == ""


def test_benchmark_and_leaderboard_ranking() -> None:
    profiles = [
        ModelProfile(model_id="cheap-fast", tier="easy", input_cost_per_1m=0.10, output_cost_per_1m=0.20),
        ModelProfile(model_id="flagship-pro", tier="hard", input_cost_per_1m=2.00, output_cost_per_1m=6.00),
    ]
    runner = EvalRunner(generator=FakeCodeGenerator())
    results = runner.run_benchmark(BUILTIN_TASKS, profiles)
    board = build_leaderboard(results)

    assert board[0].model_id == "flagship-pro"
    assert board[0].pass_at_1 == 1.0
    assert board[1].model_id == "cheap-fast"
    assert board[1].tasks_passed == 1


def test_smart_router_optimizes_cost_and_escalates_on_hard_tasks() -> None:
    profiles = [
        ModelProfile(model_id="cheap-fast", tier="easy", input_cost_per_1m=0.10, output_cost_per_1m=0.20),
        ModelProfile(model_id="mid-balanced", tier="medium", input_cost_per_1m=0.50, output_cost_per_1m=1.00),
        ModelProfile(model_id="flagship-pro", tier="hard", input_cost_per_1m=2.00, output_cost_per_1m=6.00),
    ]
    router = SmartModelRouter(profiles=profiles)

    easy_decision = router.route("Write a slugify helper function.")
    assert easy_decision.difficulty == "easy"
    assert easy_decision.selected_model == "cheap-fast"
    assert easy_decision.fallback_chain == ["mid-balanced", "flagship-pro"]

    hard_decision = router.route("Build a thread-safe distributed rate limiter.")
    assert hard_decision.difficulty == "hard"
    assert hard_decision.selected_model == "flagship-pro"
    assert easy_decision.estimated_savings_pct > 90.0


def test_per_difficulty_pass_rate_blocks_weak_model_even_with_high_overall() -> None:
    profiles = [
        ModelProfile(model_id="mid-balanced", tier="medium", input_cost_per_1m=0.5, output_cost_per_1m=1.0),
        ModelProfile(model_id="flagship-pro", tier="hard", input_cost_per_1m=2.0, output_cost_per_1m=6.0),
    ]
    board = [
        LeaderboardEntry(
            model_id="mid-balanced",
            tasks_run=3,
            tasks_passed=2,
            pass_at_1=0.67,
            pass_by_difficulty={"easy": 1.0, "medium": 1.0, "hard": 0.0},
            avg_latency_ms=300,
            total_cost_usd=0.01,
        ),
        LeaderboardEntry(
            model_id="flagship-pro",
            tasks_run=3,
            tasks_passed=3,
            pass_at_1=1.0,
            pass_by_difficulty={"easy": 1.0, "medium": 1.0, "hard": 1.0},
            avg_latency_ms=600,
            total_cost_usd=0.05,
        ),
    ]
    router = SmartModelRouter(profiles=profiles, leaderboard=board, min_pass_rate=0.65)
    # Even if mid-balanced were eligible, hard pass rate 0.0 disqualifies it.
    assert router.route("Build a thread-safe distributed rate limiter.").selected_model == "flagship-pro"


def test_execute_with_fallback_escalates_on_failure() -> None:
    profiles = [
        ModelProfile(model_id="demo/cheap-fast", tier="easy", input_cost_per_1m=0.10, output_cost_per_1m=0.20),
        ModelProfile(model_id="demo/flagship-pro", tier="hard", input_cost_per_1m=2.50, output_cost_per_1m=7.50),
    ]
    # Force cheap-fast to be tried first on a medium task by giving it tier='medium'
    forced_profiles = [
        ModelProfile(model_id="demo/cheap-fast", tier="medium", input_cost_per_1m=0.10, output_cost_per_1m=0.20),
        ModelProfile(model_id="demo/flagship-pro", tier="hard", input_cost_per_1m=2.50, output_cost_per_1m=7.50),
    ]
    router = SmartModelRouter(profiles=forced_profiles)
    outcome = router.execute_with_fallback(BUILTIN_TASKS[1], DemoCodeGenerator())

    assert outcome.passed is True
    assert outcome.models_tried == ["demo/cheap-fast", "demo/flagship-pro"]
    assert outcome.final_model == "demo/flagship-pro"

