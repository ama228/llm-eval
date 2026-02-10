"""llm-eval - toolkit for evaluating and comparing LLM outputs."""

from .evaluator import Evaluator, EvalResult
from .metrics import exact_match, fuzzy_match, rouge_l, code_correctness, bleu_score
from .comparison import compare_responses, WinRate

__version__ = "0.1.0"
