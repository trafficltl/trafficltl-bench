from __future__ import annotations

import json


def _format_propositions(propositions: dict[str, str]) -> str:
    return json.dumps(propositions, indent=2, ensure_ascii=False)


def build_prompt(nl: str, propositions: dict[str, str]) -> str:
    header = (
        "You are given a temporal sequence of driving images, a natural language driving instruction, "
        "and a set of allowed atomic propositions.\n\n"
        "Your task is to generate exactly one Linear Temporal Logic formula that captures the required driving behavior.\n\n"
        "The images are ordered in time. Use the visual sequence to identify the driving condition, relevant signs, road layout, "
        "hazards, actors, and how the scene changes over time.\n\n"
    )
    body = f"Natural language instruction:\n{nl}\n\nAllowed atomic propositions:\n{_format_propositions(propositions)}\n\n"

    rules = (
        "Rules:\n"
        "- Use only the proposition names listed above.\n"
        "- Do not invent new propositions.\n"
        "- Use standard LTL operators: G, F, X, U, &, |, !, ->.\n"
        "- Encode the trigger condition, required response, persistence condition, and termination condition when applicable.\n"
        "- Return only the LTL formula.\n"
        "- Do not include explanations, markdown, labels, or commentary.\n"
    )

    return header + body + rules
