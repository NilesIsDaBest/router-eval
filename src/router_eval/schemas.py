from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field

Difficulty = Literal["easy", "medium", "hard"]


class ModelProfile(BaseModel):
    model_id: str
    tier: Difficulty = "medium"
    input_cost_per_1m: float = 0.0
    output_cost_per_1m: float = 0.0

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            (prompt_tokens / 1_000_000) * self.input_cost_per_1m
            + (completion_tokens / 1_000_000) * self.output_cost_per_1m
        )


class EvalTask(BaseModel):
    task_id: str
    difficulty: Difficulty
    prompt: str
    module_filename: str = "solution.py"
    test_filename: str = "test_solution.py"
    test_code: str


class TaskRunResult(BaseModel):
    task_id: str
    difficulty: Difficulty
    model_id: str
    passed: bool
    latency_ms: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    error_summary: str = ""


class LeaderboardEntry(BaseModel):
    model_id: str
    tasks_run: int
    tasks_passed: int
    pass_at_1: float
    pass_by_difficulty: dict[Difficulty, float] = Field(default_factory=dict)
    avg_latency_ms: int
    total_cost_usd: float


class RoutingDecision(BaseModel):
    difficulty: Difficulty
    selected_model: str
    fallback_chain: list[str] = Field(default_factory=list)
    estimated_savings_pct: float = 0.0
    reason: str


class ExecutionOutcome(BaseModel):
    task_id: str
    passed: bool
    final_model: str
    models_tried: list[str] = Field(default_factory=list)
    total_latency_ms: int = 0
    total_cost_usd: float = 0.0
    error_summary: str = ""
