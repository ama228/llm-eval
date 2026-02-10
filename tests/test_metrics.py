"""Tests for evaluation metrics."""

import sys
import pytest
from llm_eval.metrics import (
    exact_match, fuzzy_match, rouge_l, contains_keywords,
    code_correctness, response_length,
)


class TestExactMatch:
    def test_identical(self):
        assert exact_match("hello", "hello") == 1.0

    def test_different(self):
        assert exact_match("hello", "world") == 0.0

    def test_normalized(self):
        assert exact_match("  Hello  ", "hello") == 1.0

    def test_not_normalized(self):
        assert exact_match("Hello", "hello", normalize=False) == 0.0


class TestFuzzyMatch:
    def test_identical(self):
        assert fuzzy_match("hello", "hello") == 1.0

    def test_similar(self):
        score = fuzzy_match("hello world", "hello wrld")
        assert score > 0.8

    def test_completely_different(self):
        score = fuzzy_match("abc", "xyz")
        assert score < 0.3


class TestRougeL:
    def test_identical(self):
        result = rouge_l("the cat sat on the mat", "the cat sat on the mat")
        assert result["f1"] == pytest.approx(1.0)

    def test_partial_overlap(self):
        result = rouge_l("the cat sat", "the cat sat on the mat")
        assert result["precision"] == pytest.approx(1.0)
        assert result["recall"] < 1.0

    def test_no_overlap(self):
        result = rouge_l("hello world", "foo bar baz")
        assert result["f1"] == 0.0

    def test_empty_strings(self):
        result = rouge_l("", "hello")
        assert result["f1"] == 0.0


class TestContainsKeywords:
    def test_all_present(self):
        assert contains_keywords("Python is great for ML", ["python", "ml"]) == 1.0

    def test_partial(self):
        assert contains_keywords("Python is great", ["python", "ml"]) == 0.5

    def test_none_present(self):
        assert contains_keywords("hello world", ["python", "ml"]) == 0.0

    def test_empty_keywords(self):
        assert contains_keywords("anything", []) == 1.0

    def test_case_sensitive(self):
        assert contains_keywords("Python", ["python"], case_sensitive=True) == 0.0
        assert contains_keywords("Python", ["Python"], case_sensitive=True) == 1.0


class TestCodeCorrectness:
    def test_correct_code(self):
        code = "print('hello')"
        tests = [{"input": "", "expected_output": "hello"}]
        result = code_correctness(code, tests)
        assert result["pass_rate"] == 1.0
        assert result["passed"] == 1

    def test_wrong_output(self):
        code = "print('wrong')"
        tests = [{"input": "", "expected_output": "right"}]
        result = code_correctness(code, tests)
        assert result["pass_rate"] == 0.0
        assert result["failed"] == 1

    def test_multiple_tests(self):
        code = "x = int(input()); print(x * 2)"
        tests = [
            {"input": "5", "expected_output": "10"},
            {"input": "3", "expected_output": "6"},
            {"input": "0", "expected_output": "0"},
        ]
        result = code_correctness(code, tests)
        assert result["pass_rate"] == 1.0
        assert result["total"] == 3

    def test_timeout(self):
        code = "import time; time.sleep(10)"
        tests = [{"input": "", "expected_output": ""}]
        result = code_correctness(code, tests, timeout=0.5)
        assert result["failed"] == 1

    def test_syntax_error(self):
        code = "def broken(:"
        tests = [{"input": "", "expected_output": "should have output"}]
        result = code_correctness(code, tests)
        assert result["failed"] == 1


class TestResponseLength:
    def test_basic(self):
        stats = response_length("Hello world. How are you?")
        assert stats["words"] == 5
        assert stats["sentences"] >= 2
        assert stats["chars"] == 25
