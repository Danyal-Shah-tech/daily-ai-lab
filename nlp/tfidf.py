"""TF-IDF vectors and cosine search from scratch, over words, BPE pieces or letter triples.

A document becomes a vector with one weight per term. A term weighs more the more often it
appears in the document (tf) and the fewer documents contain it (idf):

    weight(t, d) = tf(t, d) * idf(t)
    idf(t) = ln((1 + N) / (1 + df(t))) + 1

for N documents, df(t) of which contain t. The two added ones act like an extra document that
holds every term, so nothing divides by zero, and the last one keeps terms that appear
everywhere from vanishing. Vectors are scaled to length 1, which makes the dot product of two
vectors their cosine similarity. These are the same choices as scikit-learn's
``TfidfVectorizer``, and the tests check that both give the same numbers (Sparck Jones, "A
statistical interpretation of term specificity", 1972, introduced idf).

Vectors are stored sparsely as ``{term index: weight}``. An inverted index (term -> documents
that contain it) means a search only touches documents that share a term with the query:
O(sum of df(t)) over the query's terms, instead of O(N * vocabulary).

The tokenizer is a parameter, because it decides what counts as a match. Whole words miss a
word with a typo in it. BPE pieces (:mod:`nlp.bpe`) look like a remedy and are not one: a typo
breaks the learned merges, so the word falls apart into single letters that match everything.
Overlapping letter triples do help, because a typo only touches the few triples around it.
``python -m nlp.tfidf`` measures all three.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from statistics import mean

from nlp.bpe import BPETokenizer

Tokenizer = Callable[[str], list[str]]
Vector = dict[int, float]


def words(text: str) -> list[str]:
    """Lower-case runs of two or more word characters, as scikit-learn does by default."""
    return re.findall(r"\b\w\w+\b", text.lower())


def bpe_pieces(tokenizer: BPETokenizer) -> Tokenizer:
    """Lower-case words cut into the pieces a trained BPE tokenizer knows."""
    return lambda text: tokenizer.encode(" ".join(words(text)))


def triples(text: str) -> list[str]:
    """Every run of three letters in every word, with a space marking where words start and end."""
    framed = [f" {w} " for w in words(text)]
    return [w[i : i + 3] for w in framed for i in range(len(w) - 2)]


class TfidfIndex:
    """Fit on documents, then :meth:`vector` for new text or :meth:`search` for the closest ones.

    >>> index = TfidfIndex().fit(["the cat sat", "the dog ran", "a cat and a dog"])
    >>> [doc for doc, _ in index.search("cat")]
    [0, 2]
    """

    def __init__(self, tokenize: Tokenizer = words) -> None:
        self.tokenize = tokenize
        self.vocabulary: dict[str, int] = {}
        self.idf: list[float] = []
        self.vectors: list[Vector] = []
        self._holders: dict[int, list[int]] = {}

    def fit(self, documents: Iterable[str]) -> TfidfIndex:
        counts = [Counter(self.tokenize(d)) for d in documents]
        df = Counter(term for c in counts for term in c)
        self.vocabulary = {term: i for i, term in enumerate(sorted(df))}
        self.idf = [math.log((1 + len(counts)) / (1 + df[t])) + 1 for t in self.vocabulary]
        self.vectors = [self._weigh(c) for c in counts]
        holders: defaultdict[int, list[int]] = defaultdict(list)
        for doc, vector in enumerate(self.vectors):
            for term in vector:
                holders[term].append(doc)
        self._holders = dict(holders)
        return self

    def _weigh(self, counts: Counter[str]) -> Vector:
        known = {self.vocabulary[t]: n for t, n in counts.items() if t in self.vocabulary}
        raw = {i: n * self.idf[i] for i, n in known.items()}
        length = math.sqrt(sum(w * w for w in raw.values()))
        return {i: w / length for i, w in raw.items()}

    def vector(self, text: str) -> Vector:
        """The text's unit vector. Terms the documents never used are dropped."""
        return self._weigh(Counter(self.tokenize(text)))

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        """The ``k`` closest documents and their cosine similarity, best first.

        Documents that share no term with the query are never returned.
        """
        if k < 1:
            raise ValueError("k must be at least 1")
        scores: defaultdict[int, float] = defaultdict(float)
        for term, weight in self.vector(query).items():
            for doc in self._holders[term]:
                scores[doc] += weight * self.vectors[doc][term]
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]


def with_typos(text: str, share: float, rng: random.Random) -> str:
    """Swap two neighbouring letters in about ``share`` of the words of four letters or more."""

    def swap(word: str) -> str:
        if len(word) < 4 or rng.random() >= share:
            return word
        i = rng.randrange(1, len(word) - 2)
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]

    return " ".join(swap(w) for w in text.split())


def find_again(index: TfidfIndex, documents: Sequence[str], share: float, seed: int = 0) -> float:
    """How often six words from the middle of a document lead back to it, after adding typos."""
    rng = random.Random(seed)
    found = 0
    for doc, text in enumerate(documents):
        tokens = words(text)
        start = max(0, len(tokens) // 2 - 3)
        hits = index.search(with_typos(" ".join(tokens[start : start + 6]), share, rng), k=1)
        found += bool(hits) and hits[0][0] == doc
    return found / len(documents)


def main() -> None:
    from sklearn import datasets

    loaders = ("iris", "wine", "digits", "diabetes", "breast_cancer", "linnerud")
    text = "\n\n".join(getattr(datasets, f"load_{name}")().DESCR for name in loaders)
    paragraphs = [p for p in re.split(r"\n\s*\n", text) if len(words(p)) >= 8]
    tokenizer = BPETokenizer().train(" ".join(w for p in paragraphs for w in words(p)), 400)
    kinds = {"words": words, "BPE": bpe_pieces(tokenizer), "triples": triples}
    indexes = {name: TfidfIndex(tokenize).fit(paragraphs) for name, tokenize in kinds.items()}
    print(f"{len(paragraphs)} paragraphs")
    print("typos  " + "".join(f"{name:>9}" for name in kinds))
    for share in (0.0, 0.25, 0.5, 0.75, 1.0):
        row = [
            mean(find_again(i, paragraphs, share, s) for s in range(20)) for i in indexes.values()
        ]
        print(f"{share:5.0%}  " + "".join(f"{score:9.1%}" for score in row))


if __name__ == "__main__":
    main()
