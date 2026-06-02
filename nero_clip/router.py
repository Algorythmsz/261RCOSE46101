"""Conservative case-insensitive regex over 11 surface negation markers."""
import re

NEG_LEX = [
    r'\bno\b', r'\bnot\b', r'\bwithout\b', r'\babsent\b', r'\bmissing\b',
    r'\bnothing\b', r'\bneither\b', r'\bnever\b', r"n't\b",
    r'\bnone\b', r'\bempty\b',
]
NEG_PATTERN = re.compile('|'.join(NEG_LEX), re.IGNORECASE)


def is_negated(caption: str) -> bool:
    return bool(NEG_PATTERN.search(caption))
