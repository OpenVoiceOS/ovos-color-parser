"""Pure-Python multi-pattern substring matcher.

Color matching needs to find every known name that appears inside a spoken
description ("make the lamp *moss green*" -> "moss green", "green"). A full
Aho-Corasick automaton solves that in one pass over the text but requires a
compiled dependency.

Descriptions are short and color names are bounded in length, so a windowed
lookup is both simpler and, in practice, faster here: for each start position we
test the substrings up to the longest stored key against a hash set. Cost scales
with the *text* length and longest key, not with the size of the vocabulary
(which can be thousands of entries), so a big palette costs nothing extra per
query. The surface deliberately mirrors the subset of the old automaton API the
library used — ``add_word`` / ``make_automaton`` / ``iter`` / ``len`` — so it is a
drop-in replacement.
"""
from typing import Dict, Iterator, Tuple
from unicodedata import category


def _word_flags(text: str, *, underscores: bool = False) -> Iterator[bool]:
    """Mark word characters without changing the original code-point offsets.

    Unicode marks continue a word, including spacing vowel signs in Hindi.
    A mark cannot start a word. The emoji presentation selector and enclosing
    keycap end one even when the emoji starts with a letter or digit.
    """
    in_word = False
    for char in text:
        in_word = (char.isalnum() or (underscores and char == "_") or
                   (in_word and char not in "\ufe0f\u20e3" and category(char).startswith("M")))
        yield in_word


class SubstringMatcher:
    def __init__(self, word_boundaries: bool = True) -> None:
        self._words: Dict[str, str] = {}
        self._max_len = 0
        self._word_boundaries = word_boundaries

    def add_word(self, key: str, value: str) -> None:
        """Register ``key`` (an already-normalised name) mapping to ``value``
        (its hex code). The first key wins on collision, so the vocabulary added
        first (the common palette) keeps the name."""
        if not key or key in self._words:
            return
        self._words[key] = value
        self._max_len = max(self._max_len, len(key))

    def make_automaton(self) -> None:
        """Present for API compatibility; the windowed matcher needs no build
        step, so this is a no-op."""

    def __len__(self) -> int:
        return len(self._words)

    def iter(self, text: str) -> Iterator[Tuple[int, str]]:
        """Yield ``(end_index, value)`` for every stored key occurring in ``text``.

        ``end_index`` is the index of the match's last character, mirroring the
        old automaton's contract so callers that unpack ``(_, value)`` keep
        working.

        With ``word_boundaries`` (the default), a key only matches when it is a
        whole word or run of words — so "red" is found in "dark red" but not in
        "shredded", and "green" is not found inside "evergreen". This is what a
        color name should mean in a spoken phrase.
        """
        n = len(text)
        word = list(_word_flags(text)) if self._word_boundaries else None
        for start in range(n):
            if word is not None and start > 0 and word[start - 1]:
                continue
            end = min(start + self._max_len, n)
            for stop in range(start + 1, end + 1):
                if word is not None and stop < n and word[stop]:
                    continue
                value = self._words.get(text[start:stop])
                if value is not None:
                    yield stop - 1, value
