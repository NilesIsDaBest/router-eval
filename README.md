# RouterEval

A **multi-model coding evaluation harness & cost/accuracy-aware LLM router** that benchmarks models against real `pytest` suites and routes incoming prompts to the cheapest model that meets accuracy targets.

## Architecture

```
Coding Benchmark Tasks (Easy / Medium / Hard)
   │
   ▼
[EvalRunner] ──► Calls multiple models via OpenRouter
   │
   ▼
[Sandboxed pytest Evaluator] ──► Measures Pass@1, Latency (ms), Cost ($)
   │
   ▼
[Leaderboard] ──► Feeds [SmartModelRouter] (classifies prompt + picks cheapest qualifying model + fallback chain)
```

## Quickstart

```bash
pip install -e ".[dev]"
pytest
```

Run the offline benchmark & routing demo (no API key required):

```bash
routereval bench --demo
routereval route "Write a slugify helper" --demo
routereval execute lru_cache_ttl --demo
```

Or run live against OpenRouter:

```bash
routereval route "Build a thread-safe sliding window rate limiter"

export OPENROUTER_API_KEY="sk-or-..."
routereval bench --models qwen/qwen-2.5-7b-instruct:free meta-llama/llama-3.3-70b-instruct:free
```

