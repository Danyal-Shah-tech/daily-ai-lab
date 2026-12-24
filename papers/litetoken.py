"""Minimal reproduction of LiteToken: find and remove BPE merge residues.

Paper: Yike Sun, Haotong Yang, Zhouchen Lin, Muhan Zhang, "LiteToken: Removing
Intermediate Merge Residues From BPE Tokenizers", arXiv:2602.04706 (2026).
https://arxiv.org/abs/2602.04706 . Notes: ``papers/litetoken.md``.

A merge residue is a learned token that was frequent while merges were being
learned, but is almost always merged further, so it is rarely emitted.
Following the paper:

- FI ratio ``R(t) = F1 / (F1 + F2)``: ``F1`` = times t is emitted when the corpus
  is tokenized; ``F1 + F2`` = times t existed during merge learning (counted
  right after the merge that created it, since every later occurrence either
  survives or is consumed by a further merge);
- neighbour entropy ``S(t)`` = min(entropy of left neighbours, entropy of right
  neighbours) of t in the tokenized corpus (0 if t is never emitted);
- t is a residue if ``R(t) <= r`` and ``S(t) <= s``.

LiteToken then (1) splits every residue back into the pair that formed it,
recursively, and (2) re-merges the pieces with only the non-residue merges, so
residues are never emitted and the text decodes identically.

Builds on :mod:`nlp.bpe`.
"""

from __future__ import annotations

import math
from collections import Counter

from nlp.bpe import EOW, BPETokenizer, _merge


def _creation_counts(tok: BPETokenizer, words: list[str]) -> dict[str, int]:
    """For each merged token, its count in the corpus right after it was created."""
    seqs = Counter(tuple(w) + (EOW,) for w in words)
    counts: dict[str, int] = {}
    for pair in tok.merges:
        seqs = Counter({_merge(s, pair): f for s, f in seqs.items()})
        new = pair[0] + pair[1]
        counts[new] = sum(f * s.count(new) for s, f in seqs.items())
    return counts


def _entropy(counter: Counter[str]) -> float:
    total = sum(counter.values())
    return -sum(c / total * math.log2(c / total) for c in counter.values()) if total else 0.0


def residue_stats(tok: BPETokenizer, text: str) -> dict[str, tuple[float, float]]:
    """Map each merged token to ``(R, S)``: FI ratio and min neighbour entropy."""
    words = text.split()
    created = _creation_counts(tok, words)
    left: dict[str, Counter[str]] = {t: Counter() for t in created}
    right: dict[str, Counter[str]] = {t: Counter() for t in created}
    emitted: Counter[str] = Counter()
    seq = ["<s>"] + tok.encode(text) + ["</s>"]
    for i in range(1, len(seq) - 1):
        t = seq[i]
        emitted[t] += 1
        if t in created:
            left[t][seq[i - 1]] += 1
            right[t][seq[i + 1]] += 1
    return {
        t: (emitted[t] / c if c else 0.0, min(_entropy(left[t]), _entropy(right[t])))
        for t, c in created.items()
    }


def find_residues(tok: BPETokenizer, text: str, r: float = 0.25, s: float = 4.0) -> set[str]:
    """Tokens with FI ratio <= r and neighbour entropy <= s (paper's thresholds for BPE)."""
    return {t for t, (ratio, ent) in residue_stats(tok, text).items() if ratio <= r and ent <= s}


class LiteTokenizer:
    """Wrap a trained BPE tokenizer so that residue tokens are never emitted."""

    def __init__(self, base: BPETokenizer, residues: set[str]) -> None:
        self.base = base
        self.residues = residues
        self.parent = {a + b: (a, b) for a, b in base.merges}
        self.kept = [p for p in base.merges if p[0] + p[1] not in residues]

    def _split(self, token: str) -> list[str]:
        if token not in self.residues:
            return [token]
        a, b = self.parent[token]
        return self._split(a) + self._split(b)

    def encode_word(self, word: str) -> list[str]:
        pieces = tuple(p for t in self.base.encode_word(word) for p in self._split(t))
        for pair in self.kept:  # re-merge with the surviving merges, in learned order
            pieces = _merge(pieces, pair)
        return list(pieces)

    def encode(self, text: str) -> list[str]:
        return [t for w in text.split() for t in self.encode_word(w)]

    def decode(self, tokens: list[str]) -> str:
        return self.base.decode(tokens)
