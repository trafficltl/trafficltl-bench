from __future__ import annotations

import re


LABEL_PATTERN = re.compile(r"^(ltl|formula|output)\s*:\s*", re.IGNORECASE)
FORMULA_PATTERN = re.compile(r"[GFUX!\(\)\-\>&\|A-Za-z0-9_ ]+")


def _strip_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```[a-zA-Z0-9_]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _clean_line(line: str) -> str:
    line = line.strip()
    line = LABEL_PATTERN.sub("", line)
    if (line.startswith('"') and line.endswith('"')) or (line.startswith("'") and line.endswith("'")):
        line = line[1:-1].strip()
    return line


def _looks_like_formula(text: str) -> bool:
    if not text:
        return False
    if "->" not in text and " U " not in text and "G" not in text and "F" not in text:
        return False
    return bool(FORMULA_PATTERN.fullmatch(text))


def parse_ltl(raw_response: str) -> str:
    if not raw_response:
        return ""

    text = _strip_fences(raw_response)
    lines = [ln for ln in (ln.strip() for ln in text.splitlines()) if ln]
    if not lines:
        return ""

    for line in lines:
        cleaned = _clean_line(line)
        if _looks_like_formula(cleaned):
            return cleaned

    cleaned_all = _clean_line(" ".join(lines))
    if _looks_like_formula(cleaned_all):
        return cleaned_all

    return ""
