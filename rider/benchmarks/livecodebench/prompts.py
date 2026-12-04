"""Benchmark loading, prompt construction, and answer extraction."""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Tuple


def livecodebench_doc_to_text(
    doc: Dict[str, Any],
) -> Tuple[List[Dict[str, str]], Dict[str, Any], str]:
    """Reproduce the zero-shot LiveCodeBench prompt used by Saber."""
    prompt = (
        "You will be given a question (problem specification) and will generate a "
        "correct Python program that matches the specification and passes all tests. "
        "You will NOT return anything except for the program.\n\n"
        f"Question:\n{doc['question_content']}\n"
    )
    starter_code = doc.get("starter_code", "")
    if starter_code:
        prompt += (
            "You will use the following starter code to write the solution to the "
            "problem and enclose your code within delimiters.\n"
            f"```python\n{starter_code}\n```\n\n"
        )
    else:
        prompt += (
            "Read the inputs from stdin solve the problem and write the answer to "
            "stdout (do not directly test on the sample inputs). Enclose your code "
            "within delimiters as follows. Ensure that when the python program runs, "
            "it reads the inputs, runs the algorithm and writes output to STDOUT.\n"
            "```python\n# YOUR CODE HERE\n```\n\n"
        )
    return [{"role": "user", "content": prompt}], doc, ""


def extract_livecodebench_answer(generated_text: str, doc: Dict[str, Any]) -> str:
    """Extract the first Python fence exactly as Saber's dataset handler does."""
    del doc
    match = re.search(r"```python\s*(.*?)\s*```", str(generated_text), re.DOTALL)
    return match.group(1).strip() if match else str(generated_text).strip()
