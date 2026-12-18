from __future__ import annotations

from router_eval.schemas import EvalTask

BUILTIN_TASKS: list[EvalTask] = [
    EvalTask(
        task_id="slugify_title",
        difficulty="easy",
        prompt=(
            "Write a Python function `slugify(text: str) -> str` in `solution.py` that lowercases text, "
            "replaces non-alphanumeric runs with a single '-', and strips leading/trailing '-'."
        ),
        test_code=(
            "from solution import slugify\n\n"
            "def test_slugify_basic():\n"
            "    assert slugify('Hello, World! 2026') == 'hello-world-2026'\n"
            "    assert slugify('  --AI   Bots--  ') == 'ai-bots'\n"
        ),
    ),
    EvalTask(
        task_id="lru_cache_ttl",
        difficulty="medium",
        prompt=(
            "Write a Python class `TTLCache` in `solution.py` with `__init__(self, max_size: int)`, "
            "`set(self, key: str, value: object, ttl_seconds: float)`, and `get(self, key: str) -> object | None` "
            "that evicts expired keys and oldest-used keys when exceeding `max_size`."
        ),
        test_code=(
            "import time\n"
            "from solution import TTLCache\n\n"
            "def test_ttl_and_lru():\n"
            "    c = TTLCache(max_size=2)\n"
            "    c.set('a', 1, 5.0)\n"
            "    c.set('b', 2, 5.0)\n"
            "    assert c.get('a') == 1\n"
            "    c.set('c', 3, 5.0)\n"
            "    assert c.get('b') is None\n"
            "    c.set('d', 4, 0.01)\n"
            "    time.sleep(0.03)\n"
            "    assert c.get('d') is None\n"
        ),
    ),
    EvalTask(
        task_id="rate_limiter_sliding",
        difficulty="hard",
        prompt=(
            "Write a thread-safe `SlidingWindowLimiter` in `solution.py` with "
            "`__init__(self, max_requests: int, window_seconds: float)` and "
            "`allow(self, client_id: str, now: float | None = None) -> bool` "
            "that allows up to `max_requests` per `window_seconds` per client."
        ),
        test_code=(
            "from solution import SlidingWindowLimiter\n\n"
            "def test_sliding_window():\n"
            "    lim = SlidingWindowLimiter(max_requests=2, window_seconds=10.0)\n"
            "    assert lim.allow('u1', now=1.0) is True\n"
            "    assert lim.allow('u1', now=5.0) is True\n"
            "    assert lim.allow('u1', now=9.0) is False\n"
            "    assert lim.allow('u1', now=11.5) is True\n"
            "    assert lim.allow('u2', now=9.0) is True\n"
        ),
    ),
]

