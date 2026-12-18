# RouterEval — Development Log

## 2026-12-18
### Per-Difficulty Routing, Fallback Escalation, Savings & Demo Mode
- **Per-Difficulty Pass@1 & Cost Savings** (`schemas.py`, `runner.py`, `router.py`): Added `pass_by_difficulty` (`easy`, `medium`, `hard`) and `estimated_savings_pct` vs. flagship pricing.
- **Live Fallback Escalation** (`router.py`, `cli.py`): Added `execute_with_fallback()` (`routereval execute <task_id>`) to escalate automatically down `fallback_chain` when a cheaper model fails `pytest`.
- **Zero-Key `--demo` Mode** (`runner.py`, `cli.py`): Added `DemoCodeGenerator` for `routereval bench --demo`, `routereval route --demo`, and `routereval execute --demo`.

### Initial Release: Multi-Model Coding Eval & Smart Router
- **Evaluation Harness** (`src/router_eval/`):
  - `schemas.py` & `tasks.py`: Typed benchmark suite (`easy`, `medium`, `hard`) with real `pytest` assertions.
  - `evaluator.py`: Isolated temp-directory `pytest` runner with markdown code-fence extraction.
  - `runner.py`: OpenRouter code generator + `EvalRunner` + `build_leaderboard` (`Pass@1`, latency, USD cost).
  - `router.py`: `SmartModelRouter` with prompt complexity classification, accuracy-threshold filtering, and fallback escalation chain.
  - `cli.py`: Rich Leaderboard table and `route` command.
- **Verification** (`tests/test_router_eval.py`): Added deterministic `pytest` tests for sandbox evaluation, leaderboard ranking, and cost/difficulty routing.

