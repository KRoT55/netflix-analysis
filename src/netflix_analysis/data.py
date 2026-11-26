"""Load and clean the Netflix catalog (Kaggle 'Netflix Movies and TV Shows', 8 807 titles)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import requests

from . import config as cfg


def download(force: bool = False) -> None:
    if cfg.RAW_FILE.exists() and not force:
        return
    r = requests.get(cfg.SOURCE_URL, timeout=120)
    r.raise_for_status()
    cfg.RAW_FILE.write_bytes(r.content)


def split_list(s: pd.Series) -> pd.Series:
    return s.fillna("").str.split(r"\s*,\s*").apply(lambda xs: [x for x in xs if x])


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw.copy()
    # 3 rows have the duration shifted into `rating` ("74 min")
    shifted = d["rating"].str.contains("min", na=False)
    d.loc[shifted, "duration"] = d.loc[shifted, "rating"]
    d.loc[shifted, "rating"] = np.nan
    d["date_added"] = pd.to_datetime(d["date_added"].str.strip(), format="%B %d, %Y", errors="coerce")
    d["year_added"] = d["date_added"].dt.year
    num = d["duration"].str.extract(r"(\d+)")[0].astype(float)
    d["minutes"] = np.where(d["type"] == "Movie", num, np.nan)
    d["seasons"] = np.where(d["type"] == "TV Show", num, np.nan)
    d["countries"] = split_list(d["country"])
    d["genres"] = split_list(d["listed_in"])
    d["cast_list"] = split_list(d["cast"])
    d["directors"] = split_list(d["director"])
    d["primary_country"] = d["countries"].str[0].fillna("Unknown")
    d["mature"] = d["rating"].isin(cfg.MATURE)
    d["age_at_add"] = d["year_added"] - d["release_year"]
    return d


def load() -> pd.DataFrame:
    download()
    return clean(pd.read_csv(cfg.RAW_FILE))
