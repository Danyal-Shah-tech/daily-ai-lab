import random

import pytest

from nlp.bpe import EOW, BPETokenizer
from papers.litetoken import LiteTokenizer, find_residues, residue_stats

# Sennrich et al. (2016) toy corpus: low x5, lower x2, newest x6, widest x3.
CORPUS = " ".join(["low"] * 5 + ["lower"] * 2 + ["newest"] * 6 + ["widest"] * 3)


@pytest.fixture(scope="module")
def tok() -> BPETokenizer:
    return BPETokenizer().train(CORPUS, num_merges=10)


def test_fi_ratio(tok: BPETokenizer) -> None:
    stats = residue_stats(tok, CORPUS)
    # 'est</w>' existed 9 times when created (newest x6 + widest x3) but newest later
    # merged into one token, so it is emitted only for the 3 widest: R = 3/9.
    assert stats["est" + EOW][0] == pytest.approx(3 / 9)
    assert stats["t" + EOW][0] == 0.0  # always merged further
    assert stats["newest" + EOW][0] == 1.0  # a final word token is always emitted


def test_residues_are_exactly_the_never_emitted_intermediates(tok: BPETokenizer) -> None:
    residues = find_residues(tok, CORPUS)
    emitted = set(tok.encode(CORPUS))
    assert residues == {"t" + EOW, "st" + EOW, "ow", "ne", "west" + EOW}
    assert residues.isdisjoint(emitted)


def test_litetoken_never_emits_residues_and_roundtrips(tok: BPETokenizer) -> None:
    residues = find_residues(tok, CORPUS)
    lite = LiteTokenizer(tok, residues)
    assert lite.encode(CORPUS) == tok.encode(CORPUS)  # free on the training corpus
    rng = random.Random(0)
    for _ in range(200):
        text = " ".join("".join(rng.choices("lowenstid", k=rng.randint(1, 7))) for _ in range(5))
        out = lite.encode(text)
        assert residues.isdisjoint(out)
        assert lite.decode(out) == tok.decode(tok.encode(text))
        assert len(out) >= len(tok.encode(text))


def test_unseen_word_pays_one_extra_token(tok: BPETokenizer) -> None:
    lite = LiteTokenizer(tok, find_residues(tok, CORPUS))
    assert tok.encode_word("west") == ["west" + EOW]  # base emits the residue
    assert lite.encode_word("west") == ["w", "est" + EOW]  # split, then re-merged
