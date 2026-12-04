"""
Typo tolerance — correct a misspelled question word TOWARDS THE DOCUMENT.

------------------------------------------------------------------------------
THE PROBLEM
------------------------------------------------------------------------------
An embedding model does not know "statemnet" is "statement"; it reads an
unfamiliar token and the question's vector drifts. Measured on a real upload:

    "what was the problem statemnet"   best similarity 0.230  -> refused
    "what was the problem statement"   best similarity 0.338  -> answered

One transposed letter cost 0.11 — enough to fall under the 0.30 hard floor,
so a question the document answers was declined without the LLM ever seeing it.

------------------------------------------------------------------------------
WHY NOT LOWER THE FLOOR, OR ASK AN LLM TO FIX THE SPELLING?
------------------------------------------------------------------------------
Lowering the floor admits off-topic questions too — it trades a typo problem
for a hallucination problem. An LLM rewrite costs a call, adds latency and can
"fix" a question into a different one.

Instead, a question word that does NOT occur in the document is replaced by a
word that DOES, when the two are one or two keystrokes apart (Damerau-
Levenshtein: insert, delete, substitute, swap two neighbours). Deterministic,
free, and inspectable — the corrected query is shown as what was searched.

------------------------------------------------------------------------------
WHY IT CANNOT TURN AN OFF-TOPIC QUESTION INTO AN ANSWER
------------------------------------------------------------------------------
  * It runs only AFTER a search found nothing above the hard floor, and the
    corrected search must clear that same floor on its own.
  * Words already in the document, and short words (< 4 letters), are never
    touched; a candidate must share the first letter and be at most 1 edit
    away (2 for words of 8+ letters).
  * "What is the capital of France?" has nothing within one keystroke of a
    finance PDF's vocabulary, so it is refused exactly as before.
  * The model still answers the user's ORIGINAL wording, under the same
    grounding and refusal rules.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

_WORD = re.compile(r"[A-Za-z]+")
MIN_WORD_LENGTH = 4


def document_vocabulary(texts: Iterable[str]) -> Counter:
    """Lower-cased word -> frequency over the given texts."""
    counts: Counter = Counter()
    for text in texts:
        counts.update(word.lower() for word in _WORD.findall(text or ""))
    return counts


def _max_edits(length: int) -> int:
    return 1 if length <= 7 else 2


def edit_distance(a: str, b: str, limit: int) -> int:
    """
    Optimal-string-alignment distance (Levenshtein plus adjacent swaps).

    Returns limit + 1 as soon as the distance is known to exceed `limit`, so
    scanning a whole vocabulary stays cheap.
    """
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    previous2: list[int] | None = None
    previous = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        current = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
            if (previous2 is not None and i > 1 and j > 1
                    and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]):
                current[j] = min(current[j], previous2[j - 2] + 1)
        if min(current) > limit:
            return limit + 1
        previous2, previous = previous, current
    return previous[-1]


def _best_match(word: str, vocabulary: Counter) -> str | None:
    """The document word closest to `word`, or None when none is close or it is ambiguous."""
    limit = _max_edits(len(word))
    best: list[tuple[int, int, str]] = []
    for candidate, count in vocabulary.items():
        if len(candidate) < MIN_WORD_LENGTH or candidate[0] != word[0]:
            continue
        distance = edit_distance(word, candidate, limit)
        if distance <= limit:
            best.append((distance, -count, candidate))
    if not best:
        return None
    best.sort()
    # Two equally close, equally common candidates: guessing would be a coin flip.
    if len(best) > 1 and best[0][:2] == best[1][:2]:
        return None
    return best[0][2]


def correct_query(query: str, vocabulary: Counter) -> str | None:
    """
    The query with misspelled words replaced by the document's spelling.

    Returns None when nothing was changed, so the caller can skip a second search.
    """
    changed = False

    def fix(match: re.Match) -> str:
        nonlocal changed
        word = match.group(0)
        lower = word.lower()
        if len(lower) < MIN_WORD_LENGTH or lower in vocabulary:
            return word
        replacement = _best_match(lower, vocabulary)
        if replacement is None:
            return word
        changed = True
        return replacement.capitalize() if word[0].isupper() else replacement

    corrected = _WORD.sub(fix, query)
    return corrected if changed else None
