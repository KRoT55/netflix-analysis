"""Content-based recommender: TF-IDF over description + genres + people, cosine similarity.

Evaluation without user data: a recommendation is 'relevant' if it shares at least one genre with
the query title (precision@k), compared with random picks and with description-only TF-IDF.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from . import config as cfg


def _tokens(names: list[str], prefix: str) -> str:
    return " ".join(prefix + n.lower().replace(" ", "_").replace(".", "") for n in names)


def build_text(d: pd.DataFrame, use_meta: bool = True) -> pd.Series:
    if not use_meta:
        return d["description"].fillna("")
    return (d["description"].fillna("") + " "
            + d["genres"].apply(lambda g: _tokens(g, "g_") * 1) + " "
            + d["genres"].apply(lambda g: _tokens(g, "g_")) + " "          # genres count twice
            + d["directors"].apply(lambda x: _tokens(x, "d_")) + " "
            + d["cast_list"].apply(lambda x: _tokens(x[:3], "c_")) + " "    # top-billed cast only
            + d["type"].str.replace(" ", "_").str.lower())


class Recommender:
    def __init__(self, d: pd.DataFrame, use_meta: bool = True):
        self.d = d.reset_index(drop=True)
        self.vec = TfidfVectorizer(stop_words="english", min_df=2, ngram_range=(1, 2),
                                   sublinear_tf=True, token_pattern=r"(?u)\b\w[\w_]+\b")
        self.X = self.vec.fit_transform(build_text(self.d, use_meta))
        self.index = pd.Series(self.d.index, index=self.d["title"].str.lower())

    def similar(self, title: str, k: int = 5) -> pd.DataFrame:
        key = title.lower()
        if key not in self.index:
            raise KeyError(f"Title not in catalog: {title!r}")
        i = self.index[key]
        i = int(i.iloc[0]) if isinstance(i, pd.Series) else int(i)
        sims = linear_kernel(self.X[i], self.X).ravel()
        sims[i] = -1
        top = np.argsort(-sims)[:k]
        out = self.d.loc[top, ["title", "type", "release_year", "listed_in"]].copy()
        out["score"] = sims[top].round(3)
        return out.reset_index(drop=True)

    def top_k_indices(self, i: int, k: int) -> np.ndarray:
        sims = linear_kernel(self.X[i], self.X).ravel()
        sims[i] = -1
        return np.argpartition(-sims, k)[:k]


def precision_at_k(d: pd.DataFrame, recs: dict[int, np.ndarray]) -> float:
    g = d["genres"].apply(set).to_numpy()
    hits = [np.mean([len(g[i] & g[j]) > 0 for j in js]) for i, js in recs.items()]
    return float(np.mean(hits))


def evaluate(d: pd.DataFrame, k: int = 5, n: int = 800) -> dict:
    d = d.reset_index(drop=True)
    rng = np.random.default_rng(cfg.SEED)
    sample = rng.choice(len(d), size=min(n, len(d)), replace=False)
    full, desc = Recommender(d, True), Recommender(d, False)
    rand = {i: rng.choice(np.delete(np.arange(len(d)), i), k, replace=False) for i in sample}
    # popularity-free "same type" baseline: random title of the same type
    by_type = {t: np.where(d["type"] == t)[0] for t in d["type"].unique()}
    same_type = {i: rng.choice(by_type[d.loc[i, "type"]][by_type[d.loc[i, "type"]] != i], k, replace=False)
                 for i in sample}
    return {
        "Random": precision_at_k(d, rand),
        "Random, same type": precision_at_k(d, same_type),
        "TF-IDF description": precision_at_k(d, {i: desc.top_k_indices(i, k) for i in sample}),
        "TF-IDF + genres + people": precision_at_k(d, {i: full.top_k_indices(i, k) for i in sample}),
    }
