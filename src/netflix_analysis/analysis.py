"""Catalog trends."""
from __future__ import annotations

import pandas as pd

from . import config as cfg


def in_years(d):
    return d[d.year_added.between(*cfg.YEARS)]


def monthly_additions(d) -> pd.DataFrame:
    m = (in_years(d).set_index("date_added").groupby("type").resample("MS").size().unstack(0).fillna(0))
    return m.rolling(3, min_periods=1).mean()


def yearly(d) -> pd.DataFrame:
    y = in_years(d).groupby(["year_added", "type"]).size().unstack().fillna(0)
    y["tv_share"] = y["TV Show"] / y.sum(axis=1)
    return y


def countries(d, top: int = 10) -> pd.Series:
    return d.explode("countries")["countries"].value_counts().head(top)


def mature_share(d) -> pd.Series:
    return in_years(d).groupby("year_added")["mature"].mean()


def age_at_add(d) -> pd.DataFrame:
    g = in_years(d).groupby(["year_added", "type"])["age_at_add"].median().unstack()
    return g


def genres(d, top: int = 12) -> pd.Series:
    return d.explode("genres")["genres"].value_counts().head(top)


def summary(d) -> dict:
    y = yearly(d)
    mat = mature_share(d)
    peak = y[["Movie", "TV Show"]].sum(axis=1).idxmax()
    return {"titles": int(len(d)), "movies": int((d.type == "Movie").sum()),
            "shows": int((d.type == "TV Show").sum()),
            "first_full_year": cfg.YEARS[0], "last_date": str(d.date_added.max().date()),
            "peak_year": int(peak), "peak_additions": int(y.loc[peak, ["Movie", "TV Show"]].sum()),
            "tv_share_2015": round(float(y.loc[2015, "tv_share"]) * 100, 1),
            "tv_share_2021": round(float(y.loc[2021, "tv_share"]) * 100, 1),
            "mature_2015": round(float(mat.loc[2015]) * 100, 1),
            "mature_2021": round(float(mat.loc[2021]) * 100, 1),
            "top_country": countries(d).index[0], "top_country_n": int(countries(d).iloc[0]),
            "second_country": countries(d).index[1],
            "median_movie_min": float(d.minutes.median()),
            "missing_director_pct": round(float(d.director.isna().mean()) * 100, 1)}
