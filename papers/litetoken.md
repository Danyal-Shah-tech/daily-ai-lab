# LiteToken: removing BPE merge residues

**Paper:** Yike Sun, Haotong Yang, Zhouchen Lin, Muhan Zhang (Peking University),
*LiteToken: Removing Intermediate Merge Residues From BPE Tokenizers*, arXiv:2602.04706, 2026.
[arxiv.org/abs/2602.04706](https://arxiv.org/abs/2602.04706)
**Code here:** [`litetoken.py`](litetoken.py), built on this repo's [`nlp/bpe.py`](../nlp/bpe.py)

## Summary

BPE keeps every token it creates while learning merges. Some of these are only stepping
stones: a piece like `ruption` is frequent while the merges are being learned, but almost
every occurrence is later absorbed into a longer token, so the finished tokenizer rarely
outputs it. The paper calls these intermediate merge residues. They take up embedding rows
and output-layer columns, the model barely sees them during training, and they're a
possible weak point when unusual input forces them to appear.

To find them, the authors compare how often a token is emitted when a corpus is tokenized
(F1) with how often it existed during merge learning (F1 + F2). A low ratio
R = F1 / (F1 + F2) flags a residue. A second filter, the entropy of the token's left and
right neighbours, spares roots and affixes that appear in many contexts. With
dataset-specific thresholds, about 5 to 10% of the vocabulary is flagged across Qwen,
DeepSeek-V3, BLOOM, Llama-3, Gemma-3 and GPT's o200k tokenizer.

LiteToken removes residues without retraining. After normal tokenization, any residue is
split back into the pair that formed it, recursively, and the pieces are re-merged using
only the remaining merges. Their output-layer columns are masked so they're never
generated. On Qwen3 and Llama-3 models without fine-tuning, bits per character change by
under 0.2, sequences get about 3% longer, and downstream scores barely move. Robustness to
single-token perturbations improves. The study is limited to English, uses C4 as a proxy for
the unreleased training data, and can't re-merge during cached generation.

## What the reproduction shows

On the Sennrich et al. toy corpus (low, lower, newest, widest) with 10 merges, 5 of the 10
learned tokens (`t</w>`, `st</w>`, `ow`, `ne`, `west</w>`) are residues: R = 0, and they're
never emitted. Removing them leaves the training corpus's tokenization unchanged. On unseen
text the cost appears: `west` drops from one token to `w` + `est</w>`. That's the
paper's small sequence-length increase on a miniature scale. Tests check that LiteToken never
emits a residue on 200 random strings, that it always decodes to the same text, and that it
never produces fewer tokens than plain BPE.
