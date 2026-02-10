"""Core evaluator that runs metrics across a dataset."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


@dataclass
class EvalResult:
    """Result of evaluating a single example."""

    example_id: str
    prompt: str
    response: str
    expected: str | None
    scores: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0

    @property
    def passed(self) -> bool:
        """True if all scored metrics are >= 0.5."""
        return all(v >= 0.5 for v in self.scores.values()) if self.scores else False


@dataclass
class EvalSummary:
    """Aggregated results across a dataset."""

    total: int
    passed: int
    failed: int
    pass_rate: float
    avg_scores: dict[str, float]
    avg_latency_ms: float
    results: list[EvalResult]


MetricFn = Callable[[str, str], float | dict[str, float]]


class Evaluator:
    """Run evaluation metrics across a set of examples.

    Supports any combination of metrics. Each metric is a function
    that takes (predicted, expected) and returns a score or dict of scores.

    Example
    -------
    >>> ev = Evaluator()
    >>> ev.add_metric("exact", exact_match)
    >>> ev.add_metric("fuzzy", fuzzy_match)
    >>> results = ev.evaluate(dataset)
    """

    def __init__(self):
        self._metrics: dict[str, MetricFn] = {}
        self._model_fn: Callable[[str], str] | None = None

    def add_metric(self, name: str, fn: MetricFn) -> "Evaluator":
        """Register a metric function. Returns self for chaining."""
        self._metrics[name] = fn
        return self

    def set_model(self, fn: Callable[[str], str]) -> "Evaluator":
        """Set the model function to generate responses."""
        self._model_fn = fn
        return self

    def evaluate_single(
        self,
        prompt: str,
        response: str,
        expected: str | None = None,
    ) -> EvalResult:
        """Evaluate a single prompt/response pair."""
        scores: dict[str, float] = {}

        if expected is not None:
            for name, metric_fn in self._metrics.items():
                result = metric_fn(response, expected)
                if isinstance(result, dict):
                    for k, v in result.items():
                        scores[f"{name}_{k}"] = v
                else:
                    scores[name] = result

        return EvalResult(
            example_id="",
            prompt=prompt,
            response=response,
            expected=expected,
            scores=scores,
        )

    def evaluate(
        self,
        dataset: list[dict[str, Any]],
        generate: bool = False,
    ) -> EvalSummary:
        """Evaluate across a dataset.

        Each item in dataset needs:
            'prompt': the input prompt
            'expected': the expected/reference output (optional)
            'response': pre-generated response (optional, ignored if generate=True)

        If generate=True, uses the model function to generate responses.
        """
        results: list[EvalResult] = []

        for i, example in enumerate(dataset):
            prompt = example["prompt"]
            expected = example.get("expected")

            if generate and self._model_fn:
                start = time.perf_counter()
                response = self._model_fn(prompt)
                latency = (time.perf_counter() - start) * 1000
            else:
                response = example.get("response", "")
                latency = 0.0

            result = self.evaluate_single(prompt, response, expected)
            result.example_id = example.get("id", f"ex_{i}")
            result.latency_ms = latency
            result.metadata = example.get("metadata", {})
            results.append(result)

        return self._summarize(results)

    def _summarize(self, results: list[EvalResult]) -> EvalSummary:
        """Aggregate individual results into a summary."""
        if not results:
            return EvalSummary(
                total=0, passed=0, failed=0, pass_rate=0.0,
                avg_scores={}, avg_latency_ms=0.0, results=[],
            )

        passed = sum(1 for r in results if r.passed)

        # average each score across all results
        all_score_keys = set()
        for r in results:
            all_score_keys.update(r.scores.keys())

        avg_scores = {}
        for key in sorted(all_score_keys):
            vals = [r.scores[key] for r in results if key in r.scores]
            avg_scores[key] = sum(vals) / len(vals) if vals else 0.0

        avg_latency = sum(r.latency_ms for r in results) / len(results)

        return EvalSummary(
            total=len(results),
            passed=passed,
            failed=len(results) - passed,
            pass_rate=passed / len(results),
            avg_scores=avg_scores,
            avg_latency_ms=avg_latency,
            results=results,
        )

    @staticmethod
    def load_dataset(path: str | Path) -> list[dict[str, Any]]:
        """Load a JSONL evaluation dataset."""
        data = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
        return data
