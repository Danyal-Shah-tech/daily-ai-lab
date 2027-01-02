"""Find or remove near-duplicate lines in a text file with MinHash and LSH.

Usage::

    python -m tools.near_dupes data.txt                    # report near-duplicates
    python -m tools.near_dupes data.txt --out clean.txt    # also write the kept lines
    python -m tools.near_dupes data.txt --threshold 0.9 --json

Method (Broder, 1997, for MinHash; banding as in Leskovec, Rajaraman & Ullman,
"Mining of Massive Datasets", ch. 3):

1. Normalise a line and turn it into its set of character ``k``-shingles.
2. MinHash: for each of ``bands * rows`` random hash functions keep the smallest
   hash in the set. Two sets agree on one such value with probability equal to
   their Jaccard similarity ``s``.
3. LSH: split the signature into ``bands`` groups of ``rows`` values. Lines that
   share a whole band become candidates, with probability ``1 - (1 - s^rows)^bands``.
4. Compute the exact Jaccard similarity of each candidate pair, so a reported
   pair is never a false positive. LSH can only miss a pair, not invent one.

Lines are processed in order and compared with *kept* lines only, so every
removed line really is at least ``threshold`` similar to a line that stays.
Blank lines are always kept.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from tools.wer_eval import normalize

PRIME = (1 << 31) - 1  # Mersenne prime; a * x + b stays below 2^63, so uint64 is safe
BANDS, ROWS = 32, 4  # compares 98.8% of pairs at similarity 0.6, over 99.99% at 0.8


@dataclass(frozen=True)
class Duplicate:
    line: int  # 1-based line that was dropped
    of: int  # 1-based kept line it duplicates
    similarity: float


def shingles(text: str, k: int = 4) -> frozenset[str]:
    """Character k-shingles of the normalised text (the whole text if shorter than k)."""
    t = normalize(text)
    if not t:
        return frozenset()
    return frozenset(t[i : i + k] for i in range(max(1, len(t) - k + 1)))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 0.0


class MinHasher:
    """Family of ``num`` hash functions ``(a * x + b) mod p`` with a fixed seed."""

    def __init__(self, num: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, PRIME, size=(num, 1), dtype=np.uint64)
        self.b = rng.integers(0, PRIME, size=(num, 1), dtype=np.uint64)

    def signature(self, items: frozenset[str]) -> np.ndarray:
        # blake2b rather than hash(): the built-in is salted per process
        digests = (hashlib.blake2b(s.encode(), digest_size=8).digest() for s in items)
        x = np.array([int.from_bytes(d, "big") % PRIME for d in digests], dtype=np.uint64)
        return ((self.a * x + self.b) % PRIME).min(axis=1)


def candidate_probability(s: float, bands: int, rows: int) -> float:
    """Chance that LSH compares two lines whose Jaccard similarity is ``s``."""
    return 1 - (1 - s**rows) ** bands


def find_duplicates(
    lines: list[str], threshold: float = 0.8, *, k: int = 4, bands: int = BANDS, rows: int = ROWS
) -> list[Duplicate]:
    """Lines that are at least ``threshold`` similar to an earlier kept line."""
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    if min(k, bands, rows) < 1:
        raise ValueError("k, bands and rows must be positive")
    hasher = MinHasher(bands * rows)
    buckets: defaultdict[tuple[int, bytes], list[int]] = defaultdict(list)
    kept: dict[int, frozenset[str]] = {}
    found: list[Duplicate] = []
    for i, line in enumerate(lines):
        items = shingles(line, k)
        if not items:
            continue
        sig = hasher.signature(items).reshape(bands, rows)
        keys = [(b, sig[b].tobytes()) for b in range(bands)]
        candidates = sorted({j for key in keys for j in buckets.get(key, ())})
        best = max(((jaccard(items, kept[j]), -j) for j in candidates), default=(0.0, 0))
        if best[0] >= threshold:
            found.append(Duplicate(line=i + 1, of=1 - best[1], similarity=best[0]))
            continue
        kept[i] = items
        for key in keys:
            buckets[key].append(i)
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Find or remove near-duplicate lines.")
    parser.add_argument("file", type=Path)
    parser.add_argument("--threshold", type=float, default=0.8, help="minimum Jaccard similarity")
    parser.add_argument("--out", type=Path, help="write the kept lines to this file")
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = parser.parse_args(argv)
    try:
        lines = args.file.read_text(encoding="utf-8-sig").splitlines()
        dupes = find_duplicates(lines, args.threshold)
    except (OSError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    if (p := candidate_probability(args.threshold, BANDS, ROWS)) < 0.95:
        print(
            f"warning: threshold {args.threshold} is low for this banding; "
            f"up to {1 - p:.0%} of borderline pairs are missed",
            file=sys.stderr,
        )
    if args.out:
        drop = {d.line for d in dupes}
        text = "".join(f"{ln}\n" for i, ln in enumerate(lines, start=1) if i not in drop)
        args.out.write_text(text, encoding="utf-8")
    if args.json:
        print(json.dumps({"lines": len(lines), "duplicates": [asdict(d) for d in dupes]}, indent=2))
    else:
        print(f"{len(dupes)} near-duplicate(s) in {len(lines)} lines")
        for d in dupes:
            print(f"  line {d.line} ~ line {d.of} ({d.similarity:.2f}): {lines[d.line - 1][:60]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
