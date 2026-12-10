# Learning Log

One entry per day, newest first.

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
