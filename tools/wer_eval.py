"""Score hypothesis text against references with word or character error rate.

Usage::

    python -m tools.wer_eval refs.txt hyps.txt            # corpus WER + worst lines
    python -m tools.wer_eval refs.txt hyps.txt --cer      # character error rate
    python -m tools.wer_eval refs.txt hyps.txt --json     # machine-readable output

Both files hold one utterance per line, aligned by line number. Text is
case-folded and Unicode punctuation stripped by default (``--no-normalize`` keeps it).

Corpus error rate is total edits / total reference units, *not* the mean of
per-line rates. The mean would let a one-word line count as much as a
fifty-word one.

Built on :func:`dsa.edit_distance.edit_distance`.
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

from dsa.edit_distance import edit_distance


@dataclass(frozen=True)
class LineScore:
    line: int
    edits: int
    ref_len: int

    @property
    def rate(self) -> float:
        return self.edits / self.ref_len if self.ref_len else float(self.edits > 0)


def normalize(text: str) -> str:
    """Unicode-aware normalisation for scoring.

    1. NFKC, so compatibility forms match (full-width letters, "…" becomes "...").
    2. ``casefold`` (stronger than ``lower``: "Straße" and "STRASSE" both become "strasse").
    3. Dashes (Unicode category Pd: "-", "–", "—") become spaces, so
       "state-of-the-art" scores as four words.
    4. All other punctuation (categories P*, e.g. curly quotes) is deleted, so
       "it’s" and "it's" both become "its".
    5. Whitespace is collapsed.

    >>> normalize("“Hello,” she said — it’s fine…")
    'hello she said its fine'
    """
    out = []
    for ch in unicodedata.normalize("NFKC", text).casefold():
        cat = unicodedata.category(ch)
        if cat == "Pd":
            out.append(" ")
        elif not cat.startswith("P"):
            out.append(ch)
    return " ".join("".join(out).split())


def units(text: str, cer: bool) -> list[str]:
    """Words for WER; characters (spaces removed) for CER."""
    return list(text.replace(" ", "")) if cer else text.split()


def score_lines(
    refs: list[str], hyps: list[str], *, cer: bool = False, norm: bool = True
) -> list[LineScore]:
    """Score aligned reference/hypothesis lines."""
    if len(refs) != len(hyps):
        raise ValueError(f"line count mismatch: {len(refs)} references vs {len(hyps)} hypotheses")
    scores = []
    for i, (r, h) in enumerate(zip(refs, hyps, strict=True), start=1):
        if norm:
            r, h = normalize(r), normalize(h)
        ru, hu = units(r, cer), units(h, cer)
        scores.append(LineScore(line=i, edits=edit_distance(ru, hu), ref_len=len(ru)))
    return scores


def corpus_rate(scores: list[LineScore]) -> float:
    """Total edits divided by total reference length."""
    total = sum(s.ref_len for s in scores)
    if total == 0:
        raise ValueError("references contain no words/characters")
    return sum(s.edits for s in scores) / total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("references", type=Path)
    parser.add_argument("hypotheses", type=Path)
    parser.add_argument("--cer", action="store_true", help="character error rate instead of WER")
    parser.add_argument("--no-normalize", action="store_true", help="keep case and punctuation")
    parser.add_argument("--worst", type=int, default=5, help="how many worst lines to list")
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = parser.parse_args(argv)

    try:
        # "utf-8-sig" drops a byte-order mark, which would count as part of the first word.
        refs = args.references.read_text(encoding="utf-8-sig").splitlines()
        hyps = args.hypotheses.read_text(encoding="utf-8-sig").splitlines()
        scores = score_lines(refs, hyps, cer=args.cer, norm=not args.no_normalize)
        rate = corpus_rate(scores)
    except (OSError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2

    metric = "CER" if args.cer else "WER"
    worst = sorted(scores, key=lambda s: (-s.rate, s.line))[: args.worst]
    if args.json:
        payload = {"metric": metric, "corpus": rate, "lines": len(scores)}
        payload["worst"] = [asdict(s) | {"rate": s.rate} for s in worst]
        print(json.dumps(payload, indent=2))
    else:
        print(f"{metric}: {rate:.2%} over {len(scores)} lines")
        for s in worst:
            print(f"  line {s.line}: {s.rate:.2%} ({s.edits}/{s.ref_len})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
