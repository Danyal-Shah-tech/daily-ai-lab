import random

import pytest

from nlp.bpe import EOW, BPETokenizer

# Toy corpus from Sennrich et al. (2016): low x5, lower x2, newest x6, widest x3.
CORPUS = " ".join(["low"] * 5 + ["lower"] * 2 + ["newest"] * 6 + ["widest"] * 3)


def test_first_merges_build_the_suffix_est_like_the_paper() -> None:
    tok = BPETokenizer().train(CORPUS, num_merges=3)
    # 'e s', 's t' and 't </w>' all occur 9 times (newest x6 + widest x3). Whatever the
    # tie-break order, three merges of these pairs produce the suffix token 'est</w>',
    # as in the paper's walkthrough.
    tied = {("e", "s"), ("s", "t"), ("t", EOW)}
    assert tok.merges[0] in tied
    assert tok.encode_word("widest")[-1] == "est" + EOW
    assert tok.encode_word("newest")[-1] == "est" + EOW


def test_roundtrip_on_seen_and_unseen_text() -> None:
    tok = BPETokenizer().train(CORPUS, num_merges=10)
    for text in ["low newest widest", "lowest  newer", "zebra quux", "a"]:
        assert tok.decode(tok.encode(text)) == " ".join(text.split())


def test_frequent_words_become_single_tokens_and_rare_ones_split() -> None:
    tok = BPETokenizer().train(CORPUS, num_merges=10)
    assert tok.encode_word("newest") == ["newest" + EOW]
    assert len(tok.encode_word("lowest")) > 1  # never seen, built from learned pieces
    assert tok.encode_word("xyz") == ["x", "y", "z", EOW]  # character fallback


def test_more_merges_never_increase_token_count() -> None:
    rng = random.Random(0)
    words = ["".join(rng.choices("abcde", k=rng.randint(2, 6))) for _ in range(300)]
    text = " ".join(words)
    lengths = [len(BPETokenizer().train(text, n).encode(text)) for n in (0, 5, 20, 60)]
    assert lengths == sorted(lengths, reverse=True)
    assert lengths[0] == sum(len(w) + 1 for w in words)  # chars + one EOW per word


def test_training_stops_early_and_validates() -> None:
    assert BPETokenizer().train("abc", 50).merges == []  # every pair seen only once
    with pytest.raises(ValueError):
        BPETokenizer().train(CORPUS, -1)
