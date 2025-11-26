import numpy as numpy
import re
from typing import Optional

def reward_func(prompts, completions, answer, **kwargs) -> float:
    responses = [completion[0] for completion in completions]
    q = prompts
    extracted_responses = [extract_answer(r) for r in responses]

    return [1.0 if r == a else 0.0 for r, a in zip(extracted_responses, answer)]

def extract_answer(text):
    match = re.search(
        r'(?i)^ANSWER\s*:\s*([A-Za-z\d ,]+)\s*(?:$|\n|\.)',
        text,
        flags=re.MULTILINE,
    )

    # If we couldn't match the strict version, we can try the less strict
    # version for backward compatibility
    if match is None:
        match = re.search(
            r'(?i)ANSWER\s*:\s*([A-Za-z\d ,]+)(?:[^\w]|\n|$|\.)',
            text,
        )

    if match is None:
        fallback_answer = _fallback_parse_answer(text)
        if fallback_answer:
            return fallback_answer

    if match is None:
        return ""

    matched = match.group(1)

    # Strip trailing period / full stop
    matched = matched.strip()
    matched = matched.rstrip('.')

    answers = matched
    return answers

def _fallback_parse_answer(completion: str) -> Optional[str]:
    # Fallback to find the last upper case letter
    for letter in reversed(completion):
        if letter.isupper():
            return letter
    return None