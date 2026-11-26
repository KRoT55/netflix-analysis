import pandas as pd

from netflix_analysis import data, recommender


def test_clean_fixes_shifted_duration_and_dates(raw):
    d = data.clean(raw)
    r = d.set_index("title")
    assert r.loc["Comic Hour", "minutes"] == 74 and pd.isna(r.loc["Comic Hour", "rating"])
    assert r.loc["Space Wars II", "date_added"] == pd.Timestamp("2020-01-01")   # leading space
    assert pd.isna(r.loc["Comic Night", "date_added"])
    assert r.loc["Cook Off", "seasons"] == 2 and pd.isna(r.loc["Cook Off", "minutes"])
    assert r.loc["Cook Off", "countries"] == ["India", "United Kingdom"]
    assert r.loc["Comic Night", "mature"]


def test_recommender_finds_obvious_neighbours(raw):
    d = data.clean(raw)
    rec = recommender.Recommender(d)
    assert rec.similar("Space Wars", k=1)["title"].iloc[0] == "Space Wars II"
    assert rec.similar("cook off", k=1)["title"].iloc[0] == "Bake Off"     # case-insensitive


def test_unknown_title_raises(raw):
    rec = recommender.Recommender(data.clean(raw))
    try:
        rec.similar("Nope")
    except KeyError as e:
        assert "Nope" in str(e)
    else:
        raise AssertionError


def test_precision_at_k():
    d = pd.DataFrame({"genres": [["a"], ["a"], ["b"]]})
    assert recommender.precision_at_k(d, {0: [1, 2]}) == 0.5
