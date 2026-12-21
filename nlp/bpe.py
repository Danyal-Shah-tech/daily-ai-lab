"""Byte-pair encoding (BPE) tokenizer, trained from scratch.

Sennrich, Haddow & Birch, "Neural Machine Translation of Rare Words with
Subword Units" (ACL 2016) adapted BPE compression to build subword vocabularies:

1. Split every word into characters plus an end-of-word marker ``</w>``.
2. Count adjacent symbol pairs across the corpus (weighted by word frequency).
3. Merge the most frequent pair into one new symbol everywhere; record the merge.
4. Repeat for ``num_merges`` steps.

Encoding a new word replays the learned merges in the order they were learned,
so frequent words become single tokens and rare words fall back to pieces,
down to single characters. Nothing is ever out of vocabulary at the character
level. The end-of-word marker makes decoding exact up to whitespace.

Training cost: O(num_merges * U * L) for U unique words of length L (this
version recounts pairs each step; production tokenizers update counts
incrementally).
"""

from __future__ import annotations

from collections import Counter

EOW = "</w>"


def _pairs(symbols: tuple[str, ...]) -> list[tuple[str, str]]:
    return list(zip(symbols, symbols[1:], strict=False))


def _merge(symbols: tuple[str, ...], pair: tuple[str, str]) -> tuple[str, ...]:
    """Replace every non-overlapping occurrence of ``pair`` (left to right)."""
    out: list[str] = []
    i = 0
    while i < len(symbols):
        if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == pair:
            out.append(symbols[i] + symbols[i + 1])
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)


class BPETokenizer:
    """Learn merges with :meth:`train`; then :meth:`encode` / :meth:`decode`.

    >>> tok = BPETokenizer().train("low low low lower lowest", num_merges=3)
    >>> tok.encode("low")
    ['low</w>']
    """

    def __init__(self) -> None:
        self.merges: list[tuple[str, str]] = []

    def train(self, text: str, num_merges: int) -> BPETokenizer:
        if num_merges < 0:
            raise ValueError("num_merges must be non-negative")
        vocab: Counter[tuple[str, ...]] = Counter(tuple(word) + (EOW,) for word in text.split())
        self.merges = []
        for _ in range(num_merges):
            counts: Counter[tuple[str, str]] = Counter()
            for symbols, freq in vocab.items():
                for pair in _pairs(symbols):
                    counts[pair] += freq
            if not counts:
                break
            # most frequent pair; ties broken by the pair itself so training is deterministic
            best = max(counts, key=lambda p: (counts[p], p))
            if counts[best] < 2:
                break  # a merge seen once compresses nothing useful
            self.merges.append(best)
            vocab = Counter({_merge(s, best): f for s, f in vocab.items()})
        return self

    def encode_word(self, word: str) -> list[str]:
        symbols = tuple(word) + (EOW,)
        for pair in self.merges:
            if len(symbols) == 1:
                break
            symbols = _merge(symbols, pair)
        return list(symbols)

    def encode(self, text: str) -> list[str]:
        return [tok for word in text.split() for tok in self.encode_word(word)]

    def decode(self, tokens: list[str]) -> str:
        return "".join(tokens).replace(EOW, " ").strip()

    @property
    def vocab(self) -> set[str]:
        """Merged symbols learned during training (base characters not included)."""
        return {a + b for a, b in self.merges}
