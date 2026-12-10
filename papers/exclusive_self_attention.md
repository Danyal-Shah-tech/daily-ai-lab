# Exclusive Self Attention (XSA)

**Paper:** Shuangfei Zhai, *Exclusive Self Attention*, arXiv:2603.09078, March 2026.
[arxiv.org/abs/2603.09078](https://arxiv.org/abs/2603.09078)
**Code here:** [`exclusive_self_attention.py`](exclusive_self_attention.py)

## Summary

The paper starts from an observation about trained Transformers. A self-attention output
`y_i` tends to point in nearly the same direction as the token's own value vector `v_i`, and
this "attention similarity bias" grows in deeper layers. Two things cause it. Value vectors
in a head are positively correlated with each other, and each token puts noticeable weight
on itself. The author argues this is wasted effort. The residual stream already carries the
token's own information forward to the feed-forward block, so attention spends capacity
re-encoding something the network has anyway.

XSA makes attention "exclusive" of the self token. Within each head, before the output
projection, the component of `y_i` along `v_i` is subtracted, leaving `z_i` orthogonal to the
token's own value. In code, that's two extra lines: normalise `V`, then remove
`(Y · V̂) V̂` from `Y`. The parameter count is unchanged and the compute overhead is negligible.

The experiments train NanoGPT-style decoders (0.7B, 1.3B and 2.7B non-embedding
parameters) on about 100B FineWeb tokens. XSA keeps a steady training and validation loss
margin over the baseline at every size. Average accuracy across eight downstream tasks
rises by about 0.3, 1.0 and 1.4 points as the models get larger, though individual tasks
are mixed. The margin also holds across learning rates, grows with longer contexts, and
survives adding learned attention sinks. The author frames XSA as an implicit attention
sink: weight a head puts on itself produces nothing, so it costs the head nothing. The
paper is upfront that the justification is empirical and that larger scales, other
optimisers and other modalities are untested.

## What the reproduction shows

A NumPy implementation with synthetic, positively correlated value vectors (4 heads,
64 tokens, head dim 16):

| | mean cos(output, own value) |
|---|---|
| standard causal attention | +0.847 |
| XSA | 0.000 |

So the bias appears without any training once values share a direction, and XSA removes it
by construction. A side effect worth knowing: under causal masking the first token can only
attend to itself, so its XSA output is exactly zero.
