from __future__ import annotations

import re


def normalize_ltl(formula: str) -> str:
    if not formula:
        return ""
    text = formula.strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s*([()!&|])\s*", r"\1", text)
    text = re.sub(r"\s*U\s*", " U ", text)
    text = re.sub(r"\s*->\s*", "->", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def exact_match(predicted: str, expected: str) -> bool:
    return normalize_ltl(predicted) == normalize_ltl(expected)
