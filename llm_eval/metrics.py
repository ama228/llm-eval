"""Evaluation metrics for LLM outputs.

Includes text similarity, code correctness, and factual accuracy checks.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from difflib import SequenceMatcher
from pathlib import Path


def exact_match(predicted: str, expected: str, normalize: bool = True) -> float:
    """Check if predicted exactly matches expected.

    Returns 1.0 for match, 0.0 for mismatch.
    If normalize=True, strips whitespace and lowercases.
    """
    if normalize:
        predicted = predicted.strip().lower()
        expected = expected.strip().lower()
    return 1.0 if predicted == expected else 0.0


def fuzzy_match(predicted: str, expected: str) -> float:
    """Fuzzy string similarity using SequenceMatcher.

    Returns a float between 0.0 and 1.0.
    """
    return SequenceMatcher(None, predicted.lower(), expected.lower()).ratio()


def _lcs_length(a: list[str], b: list[str]) -> int:
    """Longest common subsequence length."""
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[m][n]


def rouge_l(predicted: str, reference: str) -> dict[str, float]:
    """Compute ROUGE-L score (longest common subsequence based).

    Returns dict with precision, recall, and f1.
    Used a lot in summarization eval.
    """
    pred_tokens = predicted.lower().split()
    ref_tokens = reference.lower().split()

    if not pred_tokens or not ref_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    lcs = _lcs_length(pred_tokens, ref_tokens)

    precision = lcs / len(pred_tokens) if pred_tokens else 0.0
    recall = lcs / len(ref_tokens) if ref_tokens else 0.0

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return {"precision": precision, "recall": recall, "f1": f1}


def contains_keywords(text: str, keywords: list[str], case_sensitive: bool = False) -> float:
    """Check what fraction of keywords appear in the text.

    Useful for checking if an answer mentions required concepts.
    """
    if not keywords:
        return 1.0

    check_text = text if case_sensitive else text.lower()
    found = sum(
        1 for kw in keywords
        if (kw if case_sensitive else kw.lower()) in check_text
    )
    return found / len(keywords)


def code_correctness(
    code: str,
    test_cases: list[dict[str, str]],
    timeout: float = 5.0,
    language: str = "python",
) -> dict[str, float | int | list]:
    """Run code against test cases and check outputs.

    Each test_case dict has:
        'input': stdin input string
        'expected_output': expected stdout

    Returns dict with pass_rate, passed, failed, errors.
    """
    if language != "python":
        raise NotImplementedError(f"Only Python supported, got {language}")

    results = {"pass_rate": 0.0, "passed": 0, "failed": 0, "errors": [], "total": len(test_cases)}

    for i, tc in enumerate(test_cases):
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
                f.write(code)
                tmp_path = f.name

            proc = subprocess.run(
                [sys.executable, tmp_path],
                input=tc.get("input", ""),
                capture_output=True,
                text=True,
                timeout=timeout,
            )

            actual = proc.stdout.strip()
            expected = tc["expected_output"].strip()

            if actual == expected:
                results["passed"] += 1
            else:
                results["failed"] += 1
                results["errors"].append({
                    "test": i,
                    "expected": expected,
                    "actual": actual,
                    "stderr": proc.stderr[:200] if proc.stderr else "",
                })
        except subprocess.TimeoutExpired:
            results["failed"] += 1
            results["errors"].append({"test": i, "error": "timeout"})
        except Exception as e:
            results["failed"] += 1
            results["errors"].append({"test": i, "error": str(e)})
        finally:
            if tmp_path:
                Path(tmp_path).unlink(missing_ok=True)

    total = results["passed"] + results["failed"]
    results["pass_rate"] = results["passed"] / total if total > 0 else 0.0

    return results


def response_length(text: str) -> dict[str, int]:
    """Basic length stats for a response."""
    words = text.split()
    sentences = re.split(r'[.!?]+', text)
    return {
        "chars": len(text),
        "words": len(words),
        "sentences": len([s for s in sentences if s.strip()]),
        "lines": len(text.splitlines()),
    }
