from __future__ import annotations

from router_eval.schemas import Difficulty, LeaderboardEntry, ModelProfile, RoutingDecision

_TIER_ORDER: dict[Difficulty, int] = {"easy": 0, "medium": 1, "hard": 2}


class SmartModelRouter:
    """Routes coding prompts to the cheapest model that meets accuracy/tier requirements."""

    def __init__(
        self,
        profiles: list[ModelProfile],
        leaderboard: list[LeaderboardEntry] | None = None,
        min_pass_rate: float = 0.65,
    ) -> None:
        self.profiles = profiles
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

        eligible = [
            p for p in self.profiles if _TIER_ORDER[p.tier] >= required_tier
        ]
        if not eligible:
            eligible = list(self.profiles)

        def score_key(profile: ModelProfile) -> tuple[float, float, int]:
            stats = self.leaderboard_by_model.get(profile.model_id)
            meets_accuracy = 0 if (stats is None or stats.pass_at_1 >= self.min_pass_rate) else 1
            est_cost = profile.input_cost_per_1m + profile.output_cost_per_1m
            return (meets_accuracy, est_cost, _TIER_ORDER[profile.tier])

        ranked = sorted(eligible, key=score_key)
        selected = ranked[0]
        fallbacks = [p.model_id for p in ranked[1:]]

        return RoutingDecision(
            difficulty=difficulty,
            selected_model=selected.model_id,
            fallback_chain=fallbacks,
            reason=(
                f"Classified as '{difficulty}'; picked '{selected.model_id}' "
                f"(tier={selected.tier}, est=${selected.input_cost_per_1m + selected.output_cost_per_1m:.2f}/1M)."
            ),
        )

