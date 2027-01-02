# daily-ai-lab

[![CI](https://github.com/Danyal-Shah-tech/daily-ai-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Danyal-Shah-tech/daily-ai-lab/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

One small, tested piece of work a day in NLP, machine learning, algorithms and tooling.
Each entry is written from scratch, type-hinted, documented, and checked by `ruff` and
`pytest` in CI.

## Highlights

Four good places to start:

- **[BPE tokenizer](nlp/bpe.py)**, written from scratch, then used to
  [reproduce a 2026 paper](papers/litetoken.md) on tokens that a vocabulary keeps but almost
  never uses.
- **[Near-duplicate finder](tools/near_dupes.py)** for cleaning text datasets with MinHash and
  LSH. On a synthetic 4,000-line corpus it removes the same 968 lines as comparing every pair,
  about 6 times faster.
- **[K-means](ml/kmeans.py)** with k-means++ seeding. Over 500 runs on iris, k-means++ ends in a
  worse local optimum 8.4% of the time, against 18.4% for random seeding. Results match
  scikit-learn from the same starting centroids.
- **[Paper note on RMNP](papers/rmnp.md)**, a cheaper alternative to Muon's orthogonalization,
  with a NumPy test of when its shortcut holds and when it breaks down.

## Layout

| Folder | What goes there |
|---|---|
| [`nlp/`](nlp/) | Small NLP implementations: tokenizers, TF-IDF, embeddings, text classifiers |
| [`ml/`](ml/) | From-scratch ML algorithms and small experiments with plots |
| [`dsa/`](dsa/) | Algorithm solutions with complexity analysis |
| [`papers/`](papers/) | Short paper notes plus a minimal reproduction of one idea |
| [`tools/`](tools/) | Small CLI utilities: data cleaning, eval scripts, prompt helpers |
| [`log/`](log/LEARNING_LOG.md) | `LEARNING_LOG.md`, one dated entry per day |
| [`tests/`](tests/) | pytest suites mirroring the folders above |

Weekly rhythm: Mon NLP · Tue DSA · Wed ML · Thu paper · Fri tooling · Sat quality pass ·
Sun weekly summary.

## Index

| Date | Topic | Folder | Link |
|---|---|---|---|
| 2027-01-02 | Quality pass: messy files and constant data now give an error or the right answer, not a wrong score | tools | [clf_report.py](tools/clf_report.py) |
| 2027-01-01 | Compare two models on the same test set: McNemar's exact test and paired bootstrap intervals | tools | [compare_preds.py](tools/compare_preds.py) |
| 2026-12-31 | Paper note: calibrating a ridge classifier without a calibration set, reproduced on digits | papers | [loo_calibration.md](papers/loo_calibration.md) |
| 2026-12-30 | Probability calibration: reliability diagrams, calibration error and temperature scaling on digits | ml | [calibration.py](ml/calibration.py) |
| 2026-12-29 | Aho-Corasick: find thousands of words in one pass over a text, timed against simpler ways | dsa | [aho_corasick.py](dsa/aho_corasick.py) |
| 2026-12-28 | TF-IDF and cosine search from scratch; words, BPE pieces and letter triples compared on typos | nlp | [tfidf.py](nlp/tfidf.py) |
| 2026-12-27 | Weekly summary + README highlights + broken-link check for all Markdown files | tools | [check_index.py](tools/check_index.py) |
| 2026-12-26 | Quality pass: fix k-means precision for data far from the origin | ml | [kmeans.py](ml/kmeans.py) |
| 2026-12-25 | Near-duplicate line finder for text datasets (MinHash + LSH) | tools | [near_dupes.py](tools/near_dupes.py) |
| 2026-12-24 | Paper note: LiteToken (BPE merge residues), reproduced on this repo's BPE | papers | [litetoken.md](papers/litetoken.md) |
| 2026-12-23 | PCA from scratch via SVD on digits, explained-variance curve | ml | [pca.py](ml/pca.py) |
| 2026-12-22 | Union-find (path halving, union by size) and Kruskal's minimum spanning forest | dsa | [union_find.py](dsa/union_find.py) |
| 2026-12-21 | Byte-pair encoding (BPE) tokenizer from scratch: train, encode, decode | nlp | [bpe.py](nlp/bpe.py) |
| 2026-12-20 | Weekly summary + generated "By folder" README section, checked in CI | tools | [check_index.py](tools/check_index.py) |
| 2026-12-19 | Quality pass: Unicode-aware text normalization for the WER/CER tool | tools | [wer_eval.py](tools/wer_eval.py) |
| 2026-12-18 | Classification report CLI: per-class P/R/F1, macro/weighted/micro, confusion matrix | tools | [clf_report.py](tools/clf_report.py) |
| 2026-12-17 | Paper note: RMNP (row normalization vs Muon orthogonalization), NumPy check | papers | [rmnp.md](papers/rmnp.md) |
| 2026-12-16 | K-means with k-means++ seeding on iris, elbow plot and local-optimum rates | ml | [kmeans.py](ml/kmeans.py) |
| 2026-12-15 | Trie with frequency-ranked top-k autocomplete (heap) | dsa | [trie_autocomplete.py](dsa/trie_autocomplete.py) |
| 2026-12-13 | Weekly summary + README index checker (runs in CI) | tools | [check_index.py](tools/check_index.py) |
| 2026-12-12 | Quality pass: input validation, `score()` and `n_classes` for softmax regression | ml | [softmax_regression.py](ml/softmax_regression.py) |
| 2026-12-11 | WER/CER evaluation CLI (corpus-weighted, JSON output) | tools | [wer_eval.py](tools/wer_eval.py) |
| 2026-12-10 | Paper note: Exclusive Self Attention (XSA), with a NumPy reproduction | papers | [exclusive_self_attention.md](papers/exclusive_self_attention.md) |
| 2026-12-09 | Softmax regression from scratch on sklearn digits, with loss curve | ml | [softmax_regression.py](ml/softmax_regression.py) |
| 2026-12-08 | Levenshtein edit distance, alignment backtrace and word error rate | dsa | [edit_distance.py](dsa/edit_distance.py) |

## By folder

<!-- by-folder:start -->
**nlp/**
- [bpe.py](nlp/bpe.py): Byte-pair encoding (BPE) tokenizer from scratch: train, encode, decode
- [tfidf.py](nlp/tfidf.py): TF-IDF and cosine search from scratch; words, BPE pieces and letter triples compared on typos

**ml/**
- [softmax_regression.py](ml/softmax_regression.py): Softmax regression from scratch on sklearn digits, with loss curve
- [kmeans.py](ml/kmeans.py): K-means with k-means++ seeding on iris, elbow plot and local-optimum rates
- [pca.py](ml/pca.py): PCA from scratch via SVD on digits, explained-variance curve
- [calibration.py](ml/calibration.py): Probability calibration: reliability diagrams, calibration error and temperature scaling on digits

**dsa/**
- [edit_distance.py](dsa/edit_distance.py): Levenshtein edit distance, alignment backtrace and word error rate
- [trie_autocomplete.py](dsa/trie_autocomplete.py): Trie with frequency-ranked top-k autocomplete (heap)
- [union_find.py](dsa/union_find.py): Union-find (path halving, union by size) and Kruskal's minimum spanning forest
- [aho_corasick.py](dsa/aho_corasick.py): Aho-Corasick: find thousands of words in one pass over a text, timed against simpler ways

**papers/**
- [exclusive_self_attention.md](papers/exclusive_self_attention.md): Paper note: Exclusive Self Attention (XSA), with a NumPy reproduction
- [rmnp.md](papers/rmnp.md): Paper note: RMNP (row normalization vs Muon orthogonalization), NumPy check
- [litetoken.md](papers/litetoken.md): Paper note: LiteToken (BPE merge residues), reproduced on this repo's BPE
- [loo_calibration.md](papers/loo_calibration.md): Paper note: calibrating a ridge classifier without a calibration set, reproduced on digits

**tools/**
- [wer_eval.py](tools/wer_eval.py): WER/CER evaluation CLI (corpus-weighted, JSON output)
- [check_index.py](tools/check_index.py): Weekly summary + README index checker (runs in CI)
- [clf_report.py](tools/clf_report.py): Classification report CLI: per-class P/R/F1, macro/weighted/micro, confusion matrix
- [near_dupes.py](tools/near_dupes.py): Near-duplicate line finder for text datasets (MinHash + LSH)
- [compare_preds.py](tools/compare_preds.py): Compare two models on the same test set: McNemar's exact test and paired bootstrap intervals

<!-- by-folder:end -->

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ruff check . && ruff format --check .
pytest
```

## Datasets

Only public datasets are used (scikit-learn built-ins, Hugging Face `datasets`, UCI). Each
entry that uses one cites it in its docstring and in the learning log.

## License

[MIT](LICENSE)
