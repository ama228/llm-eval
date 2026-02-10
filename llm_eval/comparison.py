"""Side-by-side comparison of two LLM responses.

Implements pairwise preference evaluation - the standard approach
used in RLHF data collection (which model gave the better answer).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ComparisonResult:
    """Result of comparing two responses."""

    prompt: str
    response_a: str
    response_b: str
    winner: str  # "a", "b", or "tie"
    scores_a: dict[str, float] = field(default_factory=dict)
    scores_b: dict[str, float] = field(default_factory=dict)
    reason: str = ""


@dataclass
class WinRate:
    """Win rate statistics for a model comparison."""

    model_a_wins: int
    model_b_wins: int
    ties: int
    total: int

    @property
    def model_a_rate(self) -> float:
        return self.model_a_wins / self.total if self.total else 0.0

    @property
    def model_b_rate(self) -> float:
        return self.model_b_wins / self.total if self.total else 0.0

    @property
    def tie_rate(self) -> float:
        return self.ties / self.total if self.total else 0.0


JudgeFn = Callable[[str, str, str], dict[str, Any]]


def compare_responses(
    prompts: list[str],
    responses_a: list[str],
    responses_b: list[str],
    judge_fn: JudgeFn | None = None,
    metric_fns: dict[str, Callable[[str, str], float]] | None = None,
    expected: list[str] | None = None,
) -> tuple[list[ComparisonResult], WinRate]:
    """Compare two sets of model responses head-to-head.

    Parameters
    ----------
    prompts:
        Input prompts.
    responses_a:
        Responses from model A.
    responses_b:
        Responses from model B.
    judge_fn:
        Optional LLM-as-judge function. Takes (prompt, response_a, response_b)
        and returns {"winner": "a"/"b"/"tie", "reason": "..."}.
    metric_fns:
        Optional metric functions for automated scoring.
        Each takes (response, expected) and returns a float.
    expected:
        Optional reference answers for metric-based comparison.

    Returns
    -------
    Tuple of (list of ComparisonResults, WinRate summary).
    """
    if not (len(prompts) == len(responses_a) == len(responses_b)):
        raise ValueError("All input lists must be the same length")

    results = []
    wins_a, wins_b, ties = 0, 0, 0

    for i in range(len(prompts)):
        prompt = prompts[i]
        resp_a = responses_a[i]
        resp_b = responses_b[i]

        scores_a: dict[str, float] = {}
        scores_b: dict[str, float] = {}
        winner = "tie"
        reason = ""

        # automated metrics
        if metric_fns and expected:
            ref = expected[i]
            total_a = 0.0
            total_b = 0.0
            for name, fn in metric_fns.items():
                sa = fn(resp_a, ref)
                sb = fn(resp_b, ref)
                scores_a[name] = sa
                scores_b[name] = sb
                total_a += sa
                total_b += sb

            if total_a > total_b:
                winner = "a"
                reason = "higher aggregate metric scores"
            elif total_b > total_a:
                winner = "b"
                reason = "higher aggregate metric scores"
            else:
                winner = "tie"
                reason = "equal metric scores"

        # LLM judge (overrides metrics if present)
        if judge_fn:
            judgment = judge_fn(prompt, resp_a, resp_b)
            winner = judgment.get("winner", winner)
            reason = judgment.get("reason", reason)

        results.append(ComparisonResult(
            prompt=prompt,
            response_a=resp_a,
            response_b=resp_b,
            winner=winner,
            scores_a=scores_a,
            scores_b=scores_b,
            reason=reason,
        ))

        if winner == "a":
            wins_a += 1
        elif winner == "b":
            wins_b += 1
        else:
            ties += 1

    win_rate = WinRate(
        model_a_wins=wins_a,
        model_b_wins=wins_b,
        ties=ties,
        total=len(prompts),
    )

    return results, win_rate
