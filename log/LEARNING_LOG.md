# Learning Log

One entry per day, newest first.

## 2027-01-02 (Sat): Quality pass, wrong scores that looked right

**Fixed:** I started with two known faults. [`tools/clf_report.py`](../tools/clf_report.py) crashed
on a CSV row with a missing cell, and [`ml/pca.py`](../ml/pca.py) returned NaN for data that never
change. Trying similar input turned up worse ones, where the answer was wrong without any sign of it:

| Input | Before | Now |
|---|---|---|
| Two identical texts, one saved with a byte-order mark | 25% word error rate | 0% |
| Correct predictions, one comment with an unquoted comma | 50% accuracy | error with the line number |
| One empty prediction in ten, the other nine right | a third class named "", macro F1 of 0.63 | error with the line number |
| PCA on a table where every value is 0.1 | one component explains 100% | 0%, nothing to explain |
| Components needed for 100% of the variance, 8 columns | 9 in 65 of 200 random tables | 8 |

[`tools/compare_preds.py`](../tools/compare_preds.py) from yesterday had the comma fault too, so
both tools now share one strict CSV reader. [`tools/wer_eval.py`](../tools/wer_eval.py) and
[`tools/near_dupes.py`](../tools/near_dupes.py) also ignore the byte-order mark. Of the 14 new test
cases, 12 fail on the old code.

**Key idea:** a crash is the friendly kind of bug, because someone notices it. An empty cell read as
a class named "" gives a neat report with a believable number. So input that can't be scored has to
stop the program and name the line.

**Learned:** the 0.1 case is pure rounding. The mean of seven values of 0.1 isn't exactly 0.1, so
centring leaves about 1e-17 in every cell, and PCA reports that as a real direction. With 1.0 the
mean is exact and the same code gave NaN. A test with round numbers would have missed half of the
problem.

## 2027-01-01 (Fri): Tooling, is the new model better or just lucky?

**Built:** [`tools/compare_preds.py`](../tools/compare_preds.py), a command that compares two
models' predictions on the same test rows. Run it with
`python -m tools.compare_preds preds.csv --a old --b new [--true label] [--json]`. It prints
accuracy and macro F1 for both models, a 95% interval for each difference, and the p-value of
McNemar's exact test. A missing column or an empty cell is reported with its line. The tests check
the p-value against SciPy and the scores against Dec 18's
[`tools/clf_report.py`](../tools/clf_report.py).

**Key idea:** rows that both models get right, or both get wrong, can't show which one is better.
Only the rows where they differ count, and for two equally good models each of those is a coin
flip.

**Learned:** small test sets hide real differences. I trained this repo's softmax regression and
yesterday's ridge classifier on 800 digits, 50 times with different splits. Softmax regression was
about 1.4 points more accurate on average, but one test set rarely proves it:

| Test images | Splits where the gap was significant | Splits where ridge looked better |
|---:|---:|---:|
| 100 | 4 of 50 | 8 of 50 |
| 449 | 12 of 50 | 2 of 50 |
| 900 | 25 of 50 | 2 of 50 |

So "no significant difference" often only means that the test set is too small. The tool says that
in words instead of calling the models equal.

My first version took 87 seconds for 200,000 rows. Nearly all of it was `math.comb`, called from
scratch for every term of the exact test. Each term follows from the one before it with one
multiplication and one division, and now the same file takes 0.9 seconds.

## 2026-12-31 (Thu): Paper note, calibration without a calibration set

**Built:** a note on Pourkamali-Anaraki and Ahmed, *Calibration Without a Calibration Set*
(arXiv:2612.39656, 23 December 2026) in
[`papers/loo_calibration.md`](../papers/loo_calibration.md), plus
[`papers/loo_calibration.py`](../papers/loo_calibration.py). The code fits a ridge classifier,
computes its leave-one-out scores from that single fit, and passes them to yesterday's
[`ml/calibration.py`](../ml/calibration.py) to fit the temperature.

**Key idea:** in ridge regression, the score a row would get from a model trained without it is
an exact formula, `(s - h * y) / (1 - h)`, where `h` is the row's leverage. So every training row
can also serve as unseen data. For 1,200 rows, one fit took 1.4 ms and refitting without each row
took 1.8 s, with the same answer.

**Learned:** fitting the temperature on the plain training scores looks fine until data is scarce.
With 100 rows the model got every training row right in 20 of 30 splits. Then nothing tells the
temperature to stop, it falls to its lower limit, and the few mistakes on new digits are made with
total confidence: the average log-loss was 16.7, against 0.45 with leave-one-out scores. At 1,200
rows the difference is gone.

## 2026-12-30 (Wed): ML, does 90% sure mean right 90% of the time?

**Built:** [`ml/calibration.py`](../ml/calibration.py), which checks whether a classifier's
confidence can be trusted, and corrects it. It sorts predictions into confidence bins, measures
the expected calibration error (ECE, the average gap between confidence and accuracy), and fits
temperature scaling (Guo et al., 2017). The tests compare the fitted temperature with SciPy's
optimiser and the probabilities with scikit-learn's own version.

**Key idea:** divide all logits by one number, T, fitted on data the model has not seen. The
order of the classes stays the same, so accuracy can't change, only how sure the model sounds.

I tried it on the scikit-learn digits dataset (UCI hand-written digits), averaged over 20 random
splits. The reliability diagrams are in
[`ml/calibration_reliability.png`](../ml/calibration_reliability.png).

| | Accuracy | T | ECE before | ECE after | ECE of a perfect model |
|---|---:|---:|---:|---:|---:|
| Softmax regression (Dec 9) | 94.8% | 0.47 | 0.125 | 0.020 | 0.018 |
| Gaussian naive Bayes | 90.3% | 16.4 | 0.089 | **0.128** | 0.036 |

The last column is above zero because small bins are noisy, so 0.020 is about as good as this
much data can show.

**Learned:** the standard fix made naive Bayes worse. T is chosen to lower the log-loss, and it
did, from 4.79 to 0.62. But log-loss punishes a wrong answer by how sure it was, and a few naive
Bayes mistakes are extremely sure. Leaving out the worst 1% of the calibration rows, 4 of 449,
drops T from 16.4 to 9.4 and the ECE to 0.048. So four images were making the model doubt all the
others. Leaving rows out only shows the cause, it isn't a fix. With more smoothing in naive Bayes
(`var_smoothing` of 0.1 instead of 0.001) there are no such extreme mistakes, and temperature
scaling works: 0.066 before, 0.029 after.

## 2026-12-29 (Tue): DSA, finding many words at once with Aho-Corasick

**Built:** [`dsa/aho_corasick.py`](../dsa/aho_corasick.py), a matcher that finds every occurrence
of a whole list of words in one pass over a text. It is the trie from Dec 15 with two extra
links per node: a fail link, which says where to carry on when the next letter doesn't fit,
and an exit link, which leads to the next shorter word that ends at the same place. The tests
compare it with checking every word at every position, on 600 random cases.

**Key idea:** never move back in the text. After a failed match, the letters just read are
already known, so the longest part of them that could still start a word is worked out in
advance. That makes the search time depend on the text and the number of matches, and not on
how many words are in the list.

I timed it on the scikit-learn dataset descriptions (43,000 characters), with a word list made
from their vocabulary plus made-up variants of it. Times are in milliseconds.

| Words in the list | Aho-Corasick, build + search | `str.find` for each word | One regex, `a\|b\|c` |
|---:|---:|---:|---:|
| 10 | 4.5 | 0.3 | 0.6 |
| 100 | 5.8 | 2.6 | 8.8 |
| 1,000 | 6.7 | 20 | 114 |
| 10,000 | 29 | 256 | 654 |

**Learned:** the better algorithm loses on short lists. `str.find` runs in C and this runs in
Python, so below about 250 words the simple loop is faster. The regex has a second problem: it
skips overlaps, so with 10,000 words it reported 2,367 matches out of 3,382.

## 2026-12-28 (Mon): TF-IDF search, and which pieces of a word survive a typo

**Built:** [`nlp/tfidf.py`](../nlp/tfidf.py), TF-IDF vectors and cosine search from scratch. The
vectors are sparse and an inverted index means a query only touches documents that share a
term with it. The numbers match scikit-learn's `TfidfVectorizer`, and a test checks that.

**Key idea:** the tokenizer decides what counts as a match, so it is a parameter. I expected
last week's BPE pieces to help with misspelled queries, and measured it on 45 paragraphs from
the scikit-learn dataset descriptions: take six words from a paragraph, add typos, and see if
the search still finds the paragraph (20 rounds).

| Words with a typo | Words | BPE pieces | Letter triples |
|---:|---:|---:|---:|
| none | 97.8% | 97.8% | 100.0% |
| half | 93.0% | 85.9% | 95.7% |
| all | 67.7% | 62.1% | 92.3% |

**Learned:** BPE made it worse. Merges are replayed from single letters, so one swapped pair
breaks most of them and the word falls apart into letters that match every document.
Overlapping triples keep all the parts the typo did not touch. My explanation was already in
the docstring before I ran the numbers, and it was wrong.

## 2026-12-27 (Sun): Weekly summary, week 3

**This week (Dec 21 to 27):**

| Day | Area | Entry | Tests added |
|---|---|---|---|
| Mon | NLP | Byte-pair encoding tokenizer from scratch | 6 |
| Tue | DSA | Union-find and Kruskal's minimum spanning forest | 5 |
| Wed | ML | PCA via SVD on digits: 21 of 64 components keep 90% of the variance | 4 |
| Thu | Papers | LiteToken (arXiv:2602.04706), reproduced on Monday's tokenizer | 4 |
| Fri | Tools | `near_dupes`: near-duplicate finder with MinHash and LSH | 9 |
| Sat | Quality | K-means precision fix for data far from the origin | 10 |
| Sun | Tools | README highlights and a broken-link check for all Markdown files | 2 |

This was the first week with an entry every day. The suite went from 67 to 107 tests.

**Threads that connect:** entries are starting to build on each other. Thursday's paper
reproduction runs on Monday's tokenizer, and Friday's tool reuses the text normalization from
the WER scorer.

**Most useful lesson:** passing tests only cover the inputs they use. The k-means code had
passed all its tests since Dec 16, yet it gave wrong clusters for large values, because every
test used data near zero. A test of something that must always hold ("shifting the data
changes nothing") found the bug at once.

**Built today:** [`tools/check_index.py`](../tools/check_index.py) now checks every relative link
in the README, this log and the paper notes, and CI fails if one breaks. The README also has a
short Highlights section, because the index has grown too long to show where to start.

**Next week:** TF-IDF from scratch on Monday, using the BPE tokenizer. Two known problems are
waiting for Saturday: `clf_report` crashes on an incomplete CSV row, and `pca` returns NaN when
all rows are identical.

## 2026-12-26 (Sat): Quality pass, k-means precision bug

**Fixed:** [`ml/kmeans.py`](../ml/kmeans.py) from Dec 16 gave wrong clusters, with no warning,
when the data were far from zero. Shifting a dataset can't change its clusters, but with iris
shifted by 1e8 all 20 test runs put points in different clusters, and one run's inertia read
928 instead of 142.8. Columns such as Unix timestamps (about 1.8e9) are that large. The
distance function now centres the data first, the inertia is computed directly, and NaN,
infinite or non-2-D input is rejected. The 10 new test cases check that shifts up to 1.8e9
change nothing and that results match scikit-learn from the same starting centroids. Eight of
them fail on the old code.

**Key idea:** `|x|² - 2x·c + |c|²` is fast because it's a matrix product, but far from the origin
it subtracts huge, nearly equal numbers and the small true distance is lost to rounding.
Centring fixes that and keeps the speed: at 20,000 x 64 with 32 clusters it takes about 17 ms,
against 109 ms for a direct loop.

**Learned:** the Dec 16 tests all used data near zero, so none of them could see this. Testing
a property that must hold, such as "shifting changes nothing", found it at once. The fix also
moved one iris figure slightly: random seeding now ends in a worse optimum in 92 of 500 runs
(18.4%) instead of 93. Iris is measured to 0.1 cm, so some points are exactly as far from two
centroids, and rounding decides which one they join.

## 2026-12-25 (Fri): Tooling, near-duplicate finder

**Built:** [`tools/near_dupes.py`](../tools/near_dupes.py), a command-line tool that finds
near-duplicate lines in a text dataset and can write a cleaned copy. Run it with
`python -m tools.near_dupes data.txt [--threshold 0.8] [--out clean.txt] [--json]`. It
compares character 4-shingles with MinHash signatures (Broder, 1997) and LSH banding, then
confirms each candidate with the exact Jaccard similarity. Tests compare it with a
brute-force version on synthetic corpora at three thresholds.

**Key idea:** two sets agree on a MinHash value with probability equal to their Jaccard
similarity. Grouping the values into bands turns that into a steep S-curve, so similar lines
almost always share a band and most dissimilar ones are never compared.

**Learned:** LSH errors only go one way. Checking the exact similarity rules out false
positives, but a pair that never shares a band is missed without any sign of it. With 32
bands of 4 rows that's negligible at a similarity of 0.8, but 44% of pairs are missed at 0.4,
so the tool now warns when the threshold is too low for the banding. On a synthetic
4,000-line corpus it dropped the same 968 lines as brute force, about 6 times faster (3.8 s
against 21.8 s).

## 2026-12-24 (Thu): Paper note, LiteToken

**Built:** a note on Sun, Yang, Lin and Zhang, *LiteToken: Removing Intermediate Merge
Residues From BPE Tokenizers* (arXiv:2602.04706, 2026) in
[`papers/litetoken.md`](../papers/litetoken.md), plus
[`papers/litetoken.py`](../papers/litetoken.py). The code adds the paper's FI ratio and
neighbour-entropy residue detector and a LiteToken wrapper (split residues, re-merge with
the remaining merges) on top of Monday's [`nlp/bpe.py`](../nlp/bpe.py).

**Key idea:** BPE keeps every intermediate token it creates, even ones that are almost always
merged further. Comparing how often a token is emitted with how often it existed during
training identifies these residues. They can be dropped at tokenization time without
touching the model.

**Learned:** the toy corpus I used for Monday's tests is a textbook case. Half of its 10
learned tokens are never emitted. On the training text, removing them costs nothing; on an
unseen word like `west` it costs one extra token. That's the trade-off behind the paper's
roughly 3% longer sequences.

## 2026-12-23 (Wed): ML, PCA from scratch

**Built:** [`ml/pca.py`](../ml/pca.py), principal component analysis via the thin SVD of
the centred data. It has `fit`, `transform` and `inverse_transform`, explained-variance
ratios, and a deterministic sign convention (each component's largest loading is positive).
On the scikit-learn digits dataset (UCI ML hand-written digits, 64 pixel features), 21
components keep 90% of the variance, 29 keep 95% and 41 keep 99%. The curve is saved to
[`ml/pca_variance.png`](../ml/pca_variance.png). Tests match scikit-learn's variances and
components up to sign, check orthonormality, lossless reconstruction at full rank, and
reproducible signs under row reordering.

**Key idea:** the SVD of the data gives the principal directions directly. Eigendecomposing
the covariance matrix would square the condition number and lose precision on small
components.

**Learned:** my first test expected 3 components to be needed for 99% variance on synthetic
data with three latent axes. But variance scales with the *square* of the axis scale, so
axes scaled 5 : 2 : 0.5 carry variance 25 : 4 : 0.25, and two components already explain
99.6%. The code was right and my intuition was linear when it should have been quadratic.

## 2026-12-22 (Tue): DSA, union-find and Kruskal's MST

**Built:** [`dsa/union_find.py`](../dsa/union_find.py), a disjoint-set structure with path
halving and union by size (O(α(n)) amortised per operation), plus Kruskal's algorithm on top
of it for a minimum spanning forest in O(E log E). Tests compare component membership and
MST weight with SciPy's `connected_components` and `minimum_spanning_tree` on 100 random
graphs, check that a forest has V − C edges, and check that trees stay shallow. I also
pinned SciPy in `requirements.txt`, since the tests now import it directly.

**Key idea:** Kruskal only ever asks one question, "would this edge join two different
groups?", and union-find answers it in near-constant time. That turns a graph problem into a
sort plus a scan.

**Learned:** the SciPy cross-check needs care. Building a sparse matrix from an edge list
*sums* duplicate (u, v) entries, so a random graph with two parallel edges would look heavier
to SciPy than to Kruskal. I wrote the test to keep only the lightest edge per pair from the
start, which is the graph Kruskal effectively uses. (Corrected on Dec 23: an earlier wording
said this mismatch had happened during testing. It hadn't.)

## 2026-12-21 (Mon): NLP, BPE tokenizer from scratch

**Built:** [`nlp/bpe.py`](../nlp/bpe.py), a byte-pair-encoding subword tokenizer in pure
Python, following Sennrich et al. (ACL 2016). It splits words into characters plus an
end-of-word marker `</w>`, repeatedly merges the most frequent adjacent pair, and encodes new
text by replaying the merges in the order they were learned. Tests use the paper's toy corpus
(low, lower, newest, widest). They check exact decode round-trips, character fallback for
unseen words, that more merges never produce more tokens, and early stopping once no pair
repeats.

**Key idea:** frequent words collapse into one token while rare words break into reusable
pieces, so the vocabulary stays small and nothing is ever out of vocabulary.

**Learned:** in the paper's corpus, `e s`, `s t` and `t </w>` are tied at 9 occurrences, so
the "first merge" depends on how ties are broken. My first test assumed the paper's order
and failed. Any tie order still ends up with the same `est</w>` token after three merges,
so the test now checks that outcome. Ties are also why I break them explicitly: without
that, training could depend on dictionary order.

## 2026-12-20 (Sun): Weekly summary, week 2

**This week (Dec 14 to 20):**

| Day | Area | Entry | Tests added |
|---|---|---|---|
| Mon | NLP | Missed: the run didn't fire in time, and no backdated commit was made | 0 |
| Tue | DSA | Trie with frequency-ranked top-k autocomplete | 5 |
| Wed | ML | K-means with k-means++ seeding on iris, plus local-optimum rates | 5 |
| Thu | Papers | RMNP (arXiv:2603.20527): row normalization vs Muon's orthogonalization | 4 |
| Fri | Tools | `clf_report`: per-class P/R/F1, averages, confusion matrix | 4 |
| Sat | Quality | Unicode-aware normalization in the WER/CER tool | 9 |
| Sun | Tools | Generated "By folder" README section, checked in CI | 2 |

The suite went from 38 to 67 tests.

**Pattern of the week:** each entry was checked against an independent reference. The trie
was compared with brute-force sorting, the classification report with scikit-learn, RMNP's
shortcut with the exact SVD polar factor, and k-means with 500 seeds instead of one. The
most useful results were the caveats. k-means++ halves bad local optima but doesn't remove
them. RMNP only holds when rows are close to uncorrelated. And the WER tool was miscounting
curly quotes.

**Built today:** `python -m tools.check_index --write` now generates a "By folder" section in
the README from the index table (one line per file, in order of first appearance). The
check fails CI if the section goes stale, so the README can't drift from the log.

**Next week:** the Monday NLP slot is still open. A byte-pair-encoding tokenizer would feed
later TF-IDF and text-classification entries.

## 2026-12-19 (Sat): Quality pass on the WER tool's normalization

**Improved:** [`tools/wer_eval.py`](../tools/wer_eval.py) from Dec 11. Normalization used to
strip only ASCII punctuation, so curly quotes, em-dashes and "…" survived. As a result,
`it’s` against `it's` counted as a word error, and that's exactly the kind of text speech
and OCR systems produce. It now applies Unicode NFKC, then `casefold`, turns every dash
(category Pd) into a space, and deletes all other Unicode punctuation. Nine new test cases
cover curly versus straight quotes, hyphenated words, German ß, full-width letters and
Cyrillic, and confirm that `--no-normalize` still reports the difference.

**Key idea:** decide by Unicode category rather than listing characters, so every quote
and dash in every script is handled the same way.

**Learned:** two subtle choices matter here. `casefold()` differs from `lower()` (ß becomes
"ss"), and dashes have to become spaces while apostrophes are deleted. If apostrophes
became spaces too, "it's" would turn into two words and inflate the error count for the
opposite reason.

## 2026-12-18 (Fri): Tooling, classification report CLI

**Built:** [`tools/clf_report.py`](../tools/clf_report.py), a standard-library-only command
line tool. It reads a CSV of gold and predicted labels and prints per-class precision,
recall, F1 and support, the macro, weighted and micro averages, accuracy and a confusion
matrix, with optional JSON. Run it with
`python -m tools.clf_report preds.csv [--true col --pred col] [--json]`. The tests check
every number against scikit-learn on 20 random label sets, including a class that appears
only in predictions.

**Key idea:** the three averages answer different questions. Macro asks how good the model
is per class, so rare classes count fully. Weighted asks how good it is per example, by
class. Micro pools all decisions, and for single-label data it collapses to plain
accuracy.

**Learned:** the order of labels matters as much as the formulas. The first comparison is
only meaningful if the confusion-matrix rows and columns use the same label order on both
sides, so the tool uses the sorted union of gold and predicted labels and passes that same
list to scikit-learn. Without that, a predicted-only class would shift every column.

## 2026-12-17 (Thu): Paper note, RMNP vs Muon

**Built:** a note on Deng et al., *RMNP: Row-Momentum Normalized Preconditioning*
(arXiv:2603.20527, 2026) in [`papers/rmnp.md`](../papers/rmnp.md), plus
[`papers/rmnp.py`](../papers/rmnp.py). The code has the exact polar factor (via SVD), Muon's
quintic Newton-Schulz iteration, and RMNP's row normalization. It measures how closely each
matches true orthogonalization as the rows of the matrix become more correlated.

**Key idea:** orthogonalization is `(V Vᵀ)^(-1/2) V`. Keeping only the diagonal of `V Vᵀ`
turns this into "divide each row by its norm", which drops the cost from O(mn·min(m,n)) to
O(mn). It's exact when the rows are orthogonal.

**Learned:** the approximation depends heavily on row correlation. Its cosine with the exact
update is 0.97 for independent rows and 0.40 when rows share a strong direction, while
Newton-Schulz stays around 0.98 throughout. The method's benefit therefore depends on the
paper's empirical finding that Transformer momenta keep their rows nearly uncorrelated.

## 2026-12-16 (Wed): ML, k-means with k-means++ seeding

**Built:** [`ml/kmeans.py`](../ml/kmeans.py), Lloyd's k-means in NumPy with random or
k-means++ initialisation. The distance matrix is computed with the expansion
`|x|² - 2x·c + |c|²`, so there's no (n, k, d) tensor, and an empty cluster keeps its
previous centroid. The experiment uses the scikit-learn iris dataset (Fisher, 1936; UCI)
and saves an elbow plot to [`ml/kmeans_elbow.png`](../ml/kmeans_elbow.png); the bend is at
k = 3, matching the three species. Tests check the distance formula against a direct
computation, cluster recovery up to label permutation, k-means++ spreading, and argument
errors.

**Key idea:** k-means only finds a local optimum, so where it starts matters. k-means++
picks each new centre with probability proportional to its squared distance from the
centres already chosen, which spreads the starting points out.

**Learned:** over 500 seeds on iris with k = 3, random seeding ended in a worse local
optimum (inertia about 143 instead of 78.85) 18.6% of the time, and k-means++ 8.4% of the
time. That halves the failure rate but doesn't remove it, which is why libraries run
several restarts (`n_init`) and keep the best.

## 2026-12-15 (Tue): DSA, trie with top-k autocomplete

**Built:** [`dsa/trie_autocomplete.py`](../dsa/trie_autocomplete.py), a character trie that
stores word frequencies and returns the `k` most frequent completions of a prefix, with
ties broken alphabetically. The completion search walks the prefix's subtree while a
size-`k` min-heap keeps only the best candidates. Tests compare it against a brute-force
sort on a random 400-word corpus, across prefixes and values of `k`.

**Key idea:** keeping a bounded heap costs O(m log k) instead of O(m log m) for sorting all
m matches. Production autocomplete goes further and caches each node's top-k, so a lookup
is O(prefix length) and the cost moves to updates.

**Learned:** Python's `heapq` is a min-heap, so the heap top must be the *worst* candidate.
Expressing "higher count, then alphabetically earlier" as a single ordering needed a small
key class with a custom `__lt__`. Negating the count alone doesn't handle the alphabetical
tie-break.

## 2026-12-13 (Sun): Weekly summary, week 1

**This week (Dec 8 to 13):**

| Day | Area | Entry | Tests added |
|---|---|---|---|
| Tue | DSA | Levenshtein distance, alignment backtrace, WER | 14 |
| Wed | ML | Softmax regression from scratch, 97.1% on sklearn digits | 4 |
| Thu | Papers | Exclusive Self Attention (arXiv:2603.09078) note + NumPy reproduction | 5 |
| Fri | Tools | `wer_eval` CLI for corpus-weighted WER/CER | 5 |
| Sat | Quality | Input validation, `score()` and `n_classes` for softmax regression | 7 |
| Sun | Tools | `check_index`: README index vs log consistency, run by the test suite | 3 |

Thirty-eight tests now run in CI with ruff lint and format checks.

**Threads that connect:** edit distance turned out to be a foundation. The WER metric from
Tuesday became Friday's evaluation CLI. Wednesday's softmax regression and Thursday's
attention paper share the same softmax, along with the same max-subtraction trick for
numerical stability.

**Built today:** [`tools/check_index.py`](../tools/check_index.py). It checks that every
dated log entry has a README index row and the reverse, that every index link points to a
real file, and that the folder column matches the link. A test runs it on the real repo, so
CI fails if a day's entry is pushed without updating the index.

**Takeaways for next week:** writing an independent check (a naive oracle or finite
differences) caught a real mistake twice this week, once in a test expectation and once in
a metric. Next week: an NLP tokenizer (BPE) on Monday, and the tokenizer could feed later
TF-IDF and classifier entries.

## 2026-12-12 (Sat): Quality pass on softmax regression

**Improved:** [`ml/softmax_regression.py`](../ml/softmax_regression.py) from Wednesday.
Bad input used to fail with confusing errors: predicting before `fit()` raised an
`AttributeError`, and mismatched or non-integer labels gave numpy `IndexError`s. It now
validates shapes, labels and hyperparameters and raises errors that say what's wrong. It
also checks the feature count at prediction time. I added a `score()` method and an
optional `n_classes`, which keeps the output width fixed when a training split is missing
the highest class. There are 7 new test cases, and the digits experiment still reaches
97.1%.

**Key idea:** validate at the public entry points (`fit`, `predict_proba`, `score`) and
keep the numerical core assuming clean arrays.

**Learned:** labels like `[0, 2, 2]` were silently accepted as a 3-class problem with an
unused class 1. That's harmless here, but a split missing class 2 would shrink the output
layer. Making `n_classes` explicit avoids this.

## 2026-12-11 (Fri): Tooling, WER/CER evaluation CLI

**Built:** [`tools/wer_eval.py`](../tools/wer_eval.py), a command-line scorer for
speech-recognition or OCR output. It reads a references file and a hypotheses file (one
line each, aligned by line), optionally normalises case and punctuation, and reports the
corpus WER or CER, the worst lines, and optional JSON. Run it with
`python -m tools.wer_eval refs.txt hyps.txt [--cer] [--json]`. It reuses Tuesday's
`dsa/edit_distance.py`, and tests cover normalisation, CER, mismatched files and the CLI's
exit codes.

**Key idea:** corpus error rate is total edits over total reference length. Averaging the
per-line rates would weight a one-word line the same as a long one.

**Learned:** the test for this shows how far the two disagree. A one-word miss next to a
perfect ten-word line gives a line mean of 50% but a true corpus WER of about 9%. That gap
is easy to report by mistake.

## 2026-12-10 (Thu): Paper note, Exclusive Self Attention

**Built:** a note on Zhai, *Exclusive Self Attention* (arXiv:2603.09078, 2026) in
[`papers/exclusive_self_attention.md`](../papers/exclusive_self_attention.md), plus a NumPy
reproduction in [`papers/exclusive_self_attention.py`](../papers/exclusive_self_attention.py).
The reproduction has causal attention, XSA's projection, and the paper's
"attention similarity bias" metric, cos(y_i, v_i). With correlated synthetic values,
standard attention scores 0.85 on that metric and XSA scores 0.

**Key idea:** the residual path already carries the token itself, so each head's output
keeps only the part orthogonal to the token's own value and spends its capacity on context.

**Learned:** my first version of the metric was slightly off from zero for XSA. The cause
was the first token: with a causal mask it attends only to itself, so XSA removes its
entire output, and the cosine of a near-zero vector is just noise. I now skip zero outputs
in the metric, and a test checks this case.

## 2026-12-09 (Wed): ML, softmax regression from scratch

**Built:** [`ml/softmax_regression.py`](../ml/softmax_regression.py), a multinomial logistic
regression in NumPy with L2 regularisation and full-batch gradient descent. It is trained on
the scikit-learn digits dataset (a copy of the UCI ML hand-written digits test set) and
reaches 97.1% test accuracy on a stratified 25% hold-out. The loss curve is saved to
[`ml/softmax_loss.png`](../ml/softmax_loss.png). Tests check the analytic gradient against
central finite differences.

**Key idea:** with softmax and cross-entropy together, the gradient with respect to the
logits is simply `probs - one_hot(y)`, so backprop is a single matrix product.

**Learned:** subtracting each row's max logit before `exp` changes nothing mathematically,
but without it a logit of 1000 overflows to `inf` and the probabilities become `nan`. The
doctest covers exactly that case.

## 2026-12-08 (Tue): DSA, Levenshtein edit distance

**Built:** [`dsa/edit_distance.py`](../dsa/edit_distance.py). It has a two-row
`edit_distance`, an `align` that recovers one optimal list of match/sub/ins/del edits by
backtracking the full DP table, and `word_error_rate`, which applies the same DP to word
tokens. The functions are generic over any `Sequence`, so they work on characters and
tokens alike. Tests check them against a naive recursive oracle on 300 random string pairs,
and verify that each alignment rebuilds the target string at optimal cost.

**Key idea:** `D[i][j]` depends only on row `i-1` and the cell to its left. You need just
two rows to get the distance, which takes memory down to O(min(n, m)). You need the full
O(n·m) table when you want the actual edit script.

**Learned:** WER is not a bounded error rate. Its denominator is the reference length, so a
hypothesis full of insertions can push it above 1.0. For example, "hi" → "oh hi there" gives
a WER of 2.0. My first draft of the tests asserted 1.0 for that case, and the failing
test made me redo the arithmetic.
