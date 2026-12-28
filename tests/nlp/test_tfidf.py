import math
import random

import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from nlp.bpe import BPETokenizer
from nlp.tfidf import TfidfIndex, bpe_pieces, triples, with_typos

DOCS = [
    "The cat sat on the mat. The cat slept.",
    "A dog chased the cat around the garden",
    "Gardens need rain, sun and patience",
    "Rain fell on the mat all night",
    "",
]


def test_same_numbers_as_scikit_learn():
    ours = TfidfIndex().fit(DOCS)
    theirs = TfidfVectorizer().fit(DOCS)
    assert ours.vocabulary == {t: int(i) for t, i in theirs.vocabulary_.items()}
    assert ours.idf == pytest.approx(theirs.idf_.tolist())
    for text in [*DOCS, "a cat in the rain with an umbrella"]:
        expected = theirs.transform([text]).toarray()[0]
        got = ours.vector(text)
        assert [got.get(i, 0.0) for i in range(len(expected))] == pytest.approx(expected.tolist())


def test_search_equals_comparing_with_every_document():
    index = TfidfIndex().fit(DOCS)
    query = index.vector("cat on the mat")
    every = [sum(w * v.get(t, 0.0) for t, w in query.items()) for v in index.vectors]
    assert dict(index.search("cat on the mat", k=99)) == pytest.approx(
        {doc: score for doc, score in enumerate(every) if score > 0}
    )


def test_a_document_finds_itself_first():
    index = TfidfIndex().fit(DOCS)
    for doc, text in enumerate(DOCS[:4]):
        best, score = index.search(text, k=1)[0]
        assert best == doc
        assert score == pytest.approx(1.0)


def test_nothing_in_common_finds_nothing():
    index = TfidfIndex().fit(DOCS)
    assert index.search("umbrella") == []
    assert index.search("") == []
    assert TfidfIndex().fit([]).search("cat") == []
    with pytest.raises(ValueError):
        index.search("cat", k=0)


def test_rare_terms_weigh_more_than_common_ones():
    index = TfidfIndex().fit(DOCS)
    rare, common = (index.idf[index.vocabulary[t]] for t in ("patience", "the"))
    assert rare > common
    assert rare == pytest.approx(math.log(6 / 2) + 1)


def test_triples_survive_a_typo_that_words_do_not():
    docs = ["watermelon and melon", "bicycle and cycling"]
    typo = "watermleon"
    assert TfidfIndex().fit(docs).search(typo) == []
    assert TfidfIndex(triples).fit(docs).search(typo, k=1)[0][0] == 0


def test_triples_mark_where_words_start_and_end():
    assert triples("To the") == [" to", "to ", " th", "the", "he "]


def test_a_typo_breaks_bpe_pieces_into_small_ones():
    tokenizer = BPETokenizer().train("watermelon watermelon bicycle bicycle", 40)
    pieces = bpe_pieces(tokenizer)
    assert pieces("Watermelon") == ["watermelon</w>"]
    assert len(pieces("watermleon")) > 3


def test_typos_keep_the_letters():
    text = "one small tested piece of work"
    typed = with_typos(text, 1.0, random.Random(1))
    assert typed != text
    assert [sorted(w) for w in typed.split()] == [sorted(w) for w in text.split()]
    assert with_typos(text, 0.0, random.Random(1)) == text
