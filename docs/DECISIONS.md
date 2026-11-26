# Decision log

## 001 — Dataset version
The 8 807-title Kaggle version (to Sep 2021), not the older 6 234-title one.

## 002 — Cleaning rules
Shifted duration → rating fixed for 3 rows; dates parsed with an explicit format after stripping; minutes and seasons split by type; list columns split on commas.

## 003 — Recommender
TF-IDF (1–2-grams, sublinear tf, min_df 2) over description + prefixed genre/director/top-3-cast tokens; genres counted twice. Cosine via linear_kernel on L2-normalised vectors.

## 004 — Evaluation
precision@5 = share of the 5 recommendations sharing ≥ 1 genre with the query, 800 random query titles. Baselines: random, random of the same type, description-only. Known bias: genre tokens are features → optimistic for the full model.
