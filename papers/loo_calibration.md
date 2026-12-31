# Calibrating a ridge classifier without a calibration set

**Paper:** Farhad Pourkamali-Anaraki, Nisar R. Ahmed (University of Colorado), *Calibration
Without a Calibration Set: Analytic Leave-One-Out Temperature Scaling for Ridge Classifiers*,
arXiv:2612.39656, December 2026. [arxiv.org/abs/2612.39656](https://arxiv.org/abs/2612.39656)
**Code here:** [`loo_calibration.py`](loo_calibration.py), built on this repo's
[`ml/calibration.py`](../ml/calibration.py)

This note covers the abstract, the method and part of the AIDERv2 results, not all 27 pages.

## Summary

A quick way to reuse a pretrained network is to freeze it and fit a ridge classifier on its
features, which is one linear solve. The catch is the confidence. Ridge scores lie roughly
between 0 and 1, and softmax turns such small numbers into nearly equal probabilities. With
ViT-B/16 features on the AIDERv2 aerial photos, accuracy is 96.6% but the expected calibration
error (ECE) is 0.53.

Temperature scaling repairs this, but normally needs labelled data the model has not seen.
The paper avoids that with an old property of ridge regression: the score each training row
would get from a model trained without it can be computed exactly from the one fit. Those
leave-one-out scores take the place of the held-out set. The penalty and the temperature are
then chosen together by the lowest leave-one-out log-loss. A Cholesky factorization keeps it
cheap, since the full hat matrix is never built.

With the same penalty for every method, leave-one-out scaling brings the ECE on the ViT
features to 0.007, against 0.008 with a real held-out set. Fitting on the plain training
scores does as well there (0.006), but not with VGG-19 features (0.023 against 0.009).

The idea has a close predecessor: Dempster, Webb and Schmidt, *Prevalidated Ridge Regression*
([arXiv:2401.15610](https://arxiv.org/abs/2401.15610), 2024), also scale ridge scores by
leave-one-out log-loss.

## What the reproduction shows

On scikit-learn digits (UCI), with penalty 1 and 30 random splits, the ECE on unseen digits is:

| Training rows | No scaling | Training scores | Held-out fifth | Leave-one-out |
|---:|---:|---:|---:|---:|
| 100 | 0.696 | 0.114 | 0.063 | **0.030** |
| 200 | 0.731 | 0.043 | 0.035 | **0.022** |
| 400 | 0.746 | 0.025 | 0.022 | **0.016** |
| 1,200 | 0.760 | **0.017** | 0.022 | 0.019 |

The method matters most when labels are scarce. Holding out a fifth of 100 rows also costs
accuracy (85.0% against 86.8%). With 1,200 rows all three ways work. Tests check the shortcut
against really refitting without each row.
