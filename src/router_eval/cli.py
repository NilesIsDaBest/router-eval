from __future__ import annotations

import argparse
import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from router_eval.router import SmartModelRouter
from router_eval.runner import EvalRunner, OpenRouterCodeGenerator, build_leaderboard
from router_eval.schemas import LeaderboardEntry, ModelProfile
from router_eval.tasks import BUILTIN_TASKS

DEFAULT_PROFILES = [
    ModelProfile(model_id="qwen/qwen-2.5-7b-instruct:free", tier="easy", input_cost_per_1m=0.0, output_cost_per_1m=0.0),
    ModelProfile(model_id="meta-llama/llama-3.3-70b-instruct:free", tier="medium", input_cost_per_1m=0.0, output_cost_per_1m=0.0),
    ModelProfile(model_id="openrouter/free", tier="hard", input_cost_per_1m=0.0, output_cost_per_1m=0.0),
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

    route_p = sub.add_parser("route", help="Show which model the Smart Router selects for a prompt.")
    route_p.add_argument("prompt", help="Coding prompt to classify and route.")
    route_p.add_argument("--results", default="eval_results.json", help="Optional benchmark results file.")

    args = parser.parse_args()
    console = Console()

    if args.command == "route":
        leaderboard: list[LeaderboardEntry] | None = None
        results_path = Path(args.results)
        if results_path.exists():
            raw = json.loads(results_path.read_text(encoding="utf-8"))
            leaderboard = [LeaderboardEntry.model_validate(e) for e in raw.get("leaderboard", [])]
        router = SmartModelRouter(profiles=DEFAULT_PROFILES, leaderboard=leaderboard)
        decision = router.route(args.prompt)
        console.print(f"[bold cyan]Difficulty:[/bold cyan] {decision.difficulty}")
        console.print(f"[bold green]Selected:[/bold green] {decision.selected_model}")
        console.print(f"[dim]Fallbacks:[/dim] {decision.fallback_chain}")
        console.print(f"[dim]Reason:[/dim] {decision.reason}")
        return 0

    known_by_id = {p.model_id: p for p in DEFAULT_PROFILES}
    profiles = [known_by_id.get(m, ModelProfile(model_id=m, tier="medium")) for m in args.models]
    generator = OpenRouterCodeGenerator()
    runner = EvalRunner(generator=generator)
    results = runner.run_benchmark(BUILTIN_TASKS, profiles)
    leaderboard = build_leaderboard(results)

    table = Table(title="RouterEval Leaderboard")
    table.add_column("Model", style="cyan")
    table.add_column("Pass@1", justify="right")
    table.add_column("Passed", justify="right")
    table.add_column("Avg Latency", justify="right")
    table.add_column("Total Cost", justify="right")

    for entry in leaderboard:
        table.add_row(
            entry.model_id,
            f"{entry.pass_at_1 * 100:.1f}%",
            f"{entry.tasks_passed}/{entry.tasks_run}",
            f"{entry.avg_latency_ms} ms",
            f"${entry.total_cost_usd:.5f}",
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

