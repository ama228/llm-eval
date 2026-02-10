"""Tests for the evaluator."""

import json
import pytest
from llm_eval.evaluator import Evaluator, EvalResult
from llm_eval.metrics import exact_match, fuzzy_match, rouge_l
from llm_eval.comparison import compare_responses, WinRate


class TestEvalResult:
    def test_passed_when_all_above_threshold(self):
        r = EvalResult(example_id="1", prompt="", response="", expected="",
                       scores={"acc": 0.8, "f1": 0.9})
        assert r.passed is True

    def test_failed_when_any_below_threshold(self):
        r = EvalResult(example_id="1", prompt="", response="", expected="",
                       scores={"acc": 0.8, "f1": 0.3})
        assert r.passed is False

    def test_no_scores_means_failed(self):
        r = EvalResult(example_id="1", prompt="", response="", expected="")
        assert r.passed is False


class TestEvaluator:
    def test_single_metric(self):
        ev = Evaluator()
        ev.add_metric("exact", exact_match)

        result = ev.evaluate_single("test", "hello", expected="hello")
        assert result.scores["exact"] == 1.0

    def test_multiple_metrics(self):
        ev = Evaluator()
        ev.add_metric("exact", exact_match)
        ev.add_metric("fuzzy", fuzzy_match)

        result = ev.evaluate_single("test", "hello world", expected="hello wrld")
        assert result.scores["exact"] == 0.0
        assert result.scores["fuzzy"] > 0.7

    def test_rouge_metric(self):
        ev = Evaluator()
        ev.add_metric("rouge", rouge_l)

        result = ev.evaluate_single("test", "the cat sat", expected="the cat sat on the mat")
        assert "rouge_f1" in result.scores
        assert "rouge_precision" in result.scores

    def test_evaluate_dataset(self):
        ev = Evaluator()
        ev.add_metric("exact", exact_match)

        dataset = [
            {"prompt": "q1", "response": "yes", "expected": "yes"},
            {"prompt": "q2", "response": "no", "expected": "yes"},
            {"prompt": "q3", "response": "maybe", "expected": "maybe"},
        ]

        summary = ev.evaluate(dataset)
        assert summary.total == 3
        assert summary.passed == 2  # "yes" and "maybe" match
        assert summary.failed == 1
        assert summary.pass_rate == pytest.approx(2 / 3)

    def test_evaluate_with_generation(self):
        ev = Evaluator()
        ev.add_metric("exact", exact_match)
        ev.set_model(lambda p: "generated answer")

        dataset = [
            {"prompt": "test", "expected": "generated answer"},
        ]

        summary = ev.evaluate(dataset, generate=True)
        assert summary.results[0].scores["exact"] == 1.0
        assert summary.results[0].latency_ms > 0

    def test_chaining(self):
        ev = Evaluator().add_metric("a", exact_match).add_metric("b", fuzzy_match)
        assert "a" in ev._metrics
        assert "b" in ev._metrics

    def test_empty_dataset(self):
        ev = Evaluator()
        summary = ev.evaluate([])
        assert summary.total == 0
        assert summary.pass_rate == 0.0

    def test_load_dataset(self, tmp_path):
        path = tmp_path / "eval.jsonl"
        lines = [
            json.dumps({"prompt": "q1", "expected": "a1"}),
            json.dumps({"prompt": "q2", "expected": "a2"}),
        ]
        path.write_text("\n".join(lines))

        data = Evaluator.load_dataset(path)
        assert len(data) == 2
        assert data[0]["prompt"] == "q1"


class TestComparison:
    def test_metric_based(self):
        results, win_rate = compare_responses(
            prompts=["What is 2+2?"],
            responses_a=["4"],
            responses_b=["5"],
            metric_fns={"exact": exact_match},
            expected=["4"],
        )
        assert results[0].winner == "a"
        assert win_rate.model_a_wins == 1

    def test_tie(self):
        results, win_rate = compare_responses(
            prompts=["test"],
            responses_a=["same"],
            responses_b=["same"],
            metric_fns={"exact": exact_match},
            expected=["same"],
        )
        assert results[0].winner == "tie"
        assert win_rate.ties == 1

    def test_judge_function(self):
        def fake_judge(prompt, a, b):
            return {"winner": "b", "reason": "better reasoning"}

        results, win_rate = compare_responses(
            prompts=["test"],
            responses_a=["ans a"],
            responses_b=["ans b"],
            judge_fn=fake_judge,
        )
        assert results[0].winner == "b"
        assert results[0].reason == "better reasoning"

    def test_win_rate_stats(self):
        wr = WinRate(model_a_wins=3, model_b_wins=1, ties=1, total=5)
        assert wr.model_a_rate == 0.6
        assert wr.model_b_rate == 0.2
        assert wr.tie_rate == 0.2

    def test_mismatched_lengths(self):
        with pytest.raises(ValueError):
            compare_responses(
                prompts=["a", "b"],
                responses_a=["1"],
                responses_b=["1", "2"],
            )
