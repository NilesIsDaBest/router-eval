from __future__ import annotations

from router_eval.evaluator import evaluate_solution
from router_eval.runner import CodeGenerator
from router_eval.schemas import (
    Difficulty,
    EvalTask,
    ExecutionOutcome,
    LeaderboardEntry,
    ModelProfile,
    RoutingDecision,
)

_TIER_ORDER: dict[Difficulty, int] = {"easy": 0, "medium": 1, "hard": 2}


class SmartModelRouter:
    """Routes coding prompts to the cheapest model meeting per-difficulty Pass@1 targets."""

    def __init__(
        self,
        profiles: list[ModelProfile],
        leaderboard: list[LeaderboardEntry] | None = None,
        min_pass_rate: float = 0.65,
    ) -> None:
        self.profiles = profiles
        self.profiles_by_id = {p.model_id: p for p in profiles}
        self.leaderboard_by_model = {entry.model_id: entry for entry in (leaderboard or [])}
        self.min_pass_rate = min_pass_rate

    @staticmethod
    def classify_prompt(prompt: str) -> Difficulty:
        lower = prompt.lower()
        hard_signals = [
            "thread-safe", "concurrent", "async", "distributed", "rate limiter",
            "consensus", "lock", "graph", "compiler", "parser", "database",
        ]
        medium_signals = [
            "class", "cache", "ttl", "lru", "api", "retry", "pagination", "cli", "regex",
        ]
        if any(sig in lower for sig in hard_signals) or len(prompt) > 320:
            return "hard"
        if any(sig in lower for sig in medium_signals) or len(prompt) > 140:
            return "medium"
        return "easy"

    def route(self, prompt: str) -> RoutingDecision:
        difficulty = self.classify_prompt(prompt)
        required_tier = _TIER_ORDER[difficulty]

        eligible = [p for p in self.profiles if _TIER_ORDER[p.tier] >= required_tier]
        if not eligible:
            eligible = list(self.profiles)

        def score_key(profile: ModelProfile) -> tuple[int, float, int]:
            stats = self.leaderboard_by_model.get(profile.model_id)
            if stats is None:
                meets_accuracy = 0
            else:
                diff_rate = stats.pass_by_difficulty.get(difficulty, stats.pass_at_1)
                meets_accuracy = 0 if diff_rate >= self.min_pass_rate else 1
            est_cost = profile.input_cost_per_1m + profile.output_cost_per_1m
            return (meets_accuracy, est_cost, _TIER_ORDER[profile.tier])

        ranked = sorted(eligible, key=score_key)
        selected = ranked[0]
        fallbacks = [p.model_id for p in ranked[1:]]

        max_unit_cost = max((p.input_cost_per_1m + p.output_cost_per_1m) for p in self.profiles)
        sel_unit_cost = selected.input_cost_per_1m + selected.output_cost_per_1m
        savings_pct = (
            round(((max_unit_cost - sel_unit_cost) / max_unit_cost) * 100.0, 1)
            if max_unit_cost > 0
            else 0.0
        )

        return RoutingDecision(
            difficulty=difficulty,
            selected_model=selected.model_id,
            fallback_chain=fallbacks,
            estimated_savings_pct=savings_pct,
            reason=(
                f"Classified as '{difficulty}'; picked '{selected.model_id}' "
                f"(tier={selected.tier}, est=${sel_unit_cost:.2f}/1M, saves {savings_pct}% vs flagship)."
            ),
        )

    def execute_with_fallback(self, task: EvalTask, generator: CodeGenerator) -> ExecutionOutcome:
        """Run routed model against task tests, escalating down fallback_chain on failure."""
        decision = self.route(task.prompt)
        candidates = [decision.selected_model, *decision.fallback_chain]
        models_tried: list[str] = []
        total_latency = 0
        total_cost = 0.0
        last_err = ""

        for model_id in candidates:
            models_tried.append(model_id)
            gen = generator.generate(model_id, task.prompt)
            total_latency += gen.latency_ms
            profile = self.profiles_by_id.get(model_id)
            if profile:
                total_cost += profile.estimate_cost(gen.prompt_tokens, gen.completion_tokens)

            passed, err = evaluate_solution(task, gen.code)
            if passed:
                return ExecutionOutcome(
                    task_id=task.task_id,
                    passed=True,
                    final_model=model_id,
                    models_tried=models_tried,
                    total_latency_ms=total_latency,
                    total_cost_usd=round(total_cost, 6),
                )
            last_err = err

        return ExecutionOutcome(
            task_id=task.task_id,
            passed=False,
            final_model=models_tried[-1],
            models_tried=models_tried,
            total_latency_ms=total_latency,
            total_cost_usd=round(total_cost, 6),
            error_summary=last_err,
        )
