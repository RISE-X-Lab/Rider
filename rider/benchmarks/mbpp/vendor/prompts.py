"""Benchmark loading, prompt construction, and answer extraction."""

from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def format_mbpp_problem(question: str, tests: Iterable[str]) -> str:
    return ">>> Problem:\n{}\n>>> Test Cases:\n{}\n".format(
        question.strip(), "\n".join(tests)
    )


def load_mbpp(path: Path) -> List[Dict[str, Any]]:
    docs = []
    for index, example in enumerate(load_jsonl(path)):
        tests = example.get("test_list")
        if not isinstance(tests, list) or not tests:
            raise ValueError(f"MBPP example {index} has no test_list")
        candidates = re.findall(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", tests[0])
        if not candidates:
            raise ValueError(f"cannot find MBPP entry point in example {index}")
        docs.append(
            {
                "task_id": example.get("task_id", str(index)),
                "prompt": format_mbpp_problem(example["prompt"], tests),
                "entry_point": candidates[-1],
                "examples": [],
            }
        )
    return docs


def mbpp_doc_to_text(
    doc: Dict[str, Any],
) -> Tuple[List[Dict[str, str]], Dict[str, Any], str]:
    prompt = (
        "You are an expert Python programmer. Please write a python function to solve "
        f"the following problem:\n{doc['prompt']}"
    )
    return [{"role": "user", "content": prompt}], doc, ">>> Code:\n```python\n"


def extract_mbpp_answer(generated_text: str, doc: Dict[str, Any]) -> str:
    pattern = re.compile(
        rf"(def\s+{re.escape(doc['entry_point'])}\s*\(.*?\):\n.*?)(?=^```)",
        re.DOTALL | re.MULTILINE,
    )
    match = pattern.search(generated_text)
    if match:
        return match.group(1).rstrip()
    return textwrap.indent(generated_text, " " * 4)

