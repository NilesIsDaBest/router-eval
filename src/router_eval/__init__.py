"""RouterEval: Multi-model coding eval harness and smart LLM router."""

from router_eval.router import SmartModelRouter
from router_eval.runner import EvalRunner, build_leaderboard

__all__ = ["EvalRunner", "SmartModelRouter", "build_leaderboard"]

