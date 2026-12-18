from __future__ import annotations

import argparse
import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from router_eval.router import SmartModelRouter
from router_eval.runner import (
    DemoCodeGenerator,
    EvalRunner,
    OpenRouterCodeGenerator,
    build_leaderboard,
)
from router_eval.schemas import LeaderboardEntry, ModelProfile
from router_eval.tasks import BUILTIN_TASKS

DEFAULT_PROFILES = [
    ModelProfile(model_id="qwen/qwen-2.5-7b-instruct:free", tier="easy", input_cost_per_1m=0.0, output_cost_per_1m=0.0),
    ModelProfile(model_id="meta-llama/llama-3.3-70b-instruct:free", tier="medium", input_cost_per_1m=0.0, output_cost_per_1m=0.0),
    ModelProfile(model_id="openrouter/free", tier="hard", input_cost_per_1m=0.0, output_cost_per_1m=0.0),
]

DEMO_PROFILES = [
    ModelProfile(model_id="demo/cheap-fast", tier="easy", input_cost_per_1m=0.10, output_cost_per_1m=0.20),
    ModelProfile(model_id="demo/mid-balanced", tier="medium", input_cost_per_1m=0.50, output_cost_per_1m=1.20),
    ModelProfile(model_id="demo/flagship-pro", tier="hard", input_cost_per_1m=2.50, output_cost_per_1m=7.50),
]


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="routereval",
        description="RouterEval: Multi-model coding eval harness and smart LLM router.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    bench_p = sub.add_parser("bench", help="Run coding eval suite across models and print leaderboard.")
    bench_p.add_argument("--models", nargs="+", default=[p.model_id for p in DEFAULT_PROFILES])
    bench_p.add_argument("--out", default="eval_results.json")
    bench_p.add_argument("--demo", action="store_true", help="Run offline benchmark demo without an API key.")

    route_p = sub.add_parser("route", help="Show which model the Smart Router selects for a prompt.")
    route_p.add_argument("prompt", help="Coding prompt to classify and route.")
    route_p.add_argument("--results", default="eval_results.json", help="Optional benchmark results file.")
    route_p.add_argument("--demo", action="store_true", help="Route using demo pricing profiles.")

    exec_p = sub.add_parser("execute", help="Run a benchmark task with automatic fallback escalation.")
    exec_p.add_argument("task_id", choices=[t.task_id for t in BUILTIN_TASKS], help="Task ID to execute.")
    exec_p.add_argument("--demo", action="store_true", help="Execute using offline demo generator.")

    args = parser.parse_args()
    console = Console()

    if args.command == "route":
        leaderboard: list[LeaderboardEntry] | None = None
        results_path = Path(args.results)
        if results_path.exists():
            raw = json.loads(results_path.read_text(encoding="utf-8"))
            leaderboard = [LeaderboardEntry.model_validate(e) for e in raw.get("leaderboard", [])]
        profiles = DEMO_PROFILES if args.demo else DEFAULT_PROFILES
        router = SmartModelRouter(profiles=profiles, leaderboard=leaderboard)
        decision = router.route(args.prompt)
        console.print(f"[bold cyan]Difficulty:[/bold cyan] {decision.difficulty}")
        console.print(f"[bold green]Selected:[/bold green] {decision.selected_model}")
        console.print(f"[dim]Fallbacks:[/dim] {decision.fallback_chain}")
        console.print(f"[dim]Est. Savings vs Flagship:[/dim] {decision.estimated_savings_pct}%")
        console.print(f"[dim]Reason:[/dim] {decision.reason}")
        return 0

    if args.command == "execute":
        task = next(t for t in BUILTIN_TASKS if t.task_id == args.task_id)
        profiles = DEMO_PROFILES if args.demo else DEFAULT_PROFILES
        generator = DemoCodeGenerator() if args.demo else OpenRouterCodeGenerator()
        router = SmartModelRouter(profiles=profiles)
        outcome = router.execute_with_fallback(task, generator)
        console.print(f"[bold cyan]Task:[/bold cyan] {outcome.task_id}")
        console.print(f"[bold green]Passed:[/bold green] {outcome.passed} (final={outcome.final_model})")
        console.print(f"[dim]Models tried:[/dim] {outcome.models_tried}")
        console.print(f"[dim]Latency:[/dim] {outcome.total_latency_ms} ms  [dim]Cost:[/dim] ${outcome.total_cost_usd:.6f}")
        return 0 if outcome.passed else 1

    if args.demo:
        profiles = DEMO_PROFILES
        generator = DemoCodeGenerator()
    else:
        known_by_id = {p.model_id: p for p in DEFAULT_PROFILES}
        profiles = [known_by_id.get(m, ModelProfile(model_id=m, tier="medium")) for m in args.models]
        generator = OpenRouterCodeGenerator()

    runner = EvalRunner(generator=generator)
    results = runner.run_benchmark(BUILTIN_TASKS, profiles)
    leaderboard = build_leaderboard(results)

    table = Table(title="RouterEval Leaderboard")
    table.add_column("Model", style="cyan")
    table.add_column("Pass@1", justify="right")
    table.add_column("Easy / Med / Hard", justify="center")
    table.add_column("Avg Latency", justify="right")
    table.add_column("Total Cost", justify="right")

    for entry in leaderboard:
        e_pct = f"{entry.pass_by_difficulty.get('easy', 0.0) * 100:.0f}%"
        m_pct = f"{entry.pass_by_difficulty.get('medium', 0.0) * 100:.0f}%"
        h_pct = f"{entry.pass_by_difficulty.get('hard', 0.0) * 100:.0f}%"
        table.add_row(
            entry.model_id,
            f"{entry.pass_at_1 * 100:.1f}%",
            f"{e_pct} / {m_pct} / {h_pct}",
            f"{entry.avg_latency_ms} ms",
            f"${entry.total_cost_usd:.6f}",
        )

    console.print(table)
    Path(args.out).write_text(
        json.dumps(
            {
                "leaderboard": [e.model_dump() for e in leaderboard],
                "results": [r.model_dump() for r in results],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
