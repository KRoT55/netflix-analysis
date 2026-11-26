"""python -m netflix_analysis  -> trends, recommender evaluation, figures, README results."""
from __future__ import annotations

import argparse
import json

from . import analysis as A
from . import config as cfg
from . import data, recommender, viz

EXAMPLES = ["Stranger Things", "Narcos", "The Irishman"]


def update_readme(s, ev, examples) -> None:
    readme = cfg.ROOT / "README.md"
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    text = readme.read_text(encoding="utf-8")
    if start not in text:
        return
    rows = ["| Finding | Number |", "|---|---:|",
            f"| Titles in catalog | {s['titles']:,} ({s['movies']:,} movies, {s['shows']:,} shows) |",
            f"| Peak year for additions | **{s['peak_year']}** ({s['peak_additions']:,} titles) |",
            f"| TV share of additions, 2015 → 2021 | {s['tv_share_2015']}% → {s['tv_share_2021']}% |",
            f"| Mature-rated share, 2015 → 2021 | {s['mature_2015']}% → **{s['mature_2021']}%** |",
            f"| Top producing countries | {s['top_country']} ({s['top_country_n']:,}), then {s['second_country']} |",
            f"| Missing director | {s['missing_director_pct']}% of titles |"]
    ev_rows = ["| Method | precision@5 |", "|---|---:|"] + \
        [f"| {k} | {'**' if i == len(ev) - 1 else ''}{v * 100:.0f}%{'**' if i == len(ev) - 1 else ''} |"
         for i, (k, v) in enumerate(ev.items())]
    ex = []
    for t, recs in examples.items():
        ex.append(f"- **{t}** → " + ", ".join(recs["title"].head(5)))
    block = "\n".join([start, *rows, "", "**Recommender evaluation**", "", *ev_rows, "",
                       "**Examples**", "", *ex, "",
                       "![countries](reports/figures/countries.png)", "![shares](reports/figures/shares.png)",
                       "![recommender](reports/figures/recommender.png)", end])
    a, b = text.index(start), text.index(end) + len(end)
    readme.write_text(text[:a] + block + text[b:], encoding="utf-8")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="netflix_analysis")
    ap.add_argument("--no-gif", action="store_true")
    ap.add_argument("--no-readme", action="store_true")
    a, _ = ap.parse_known_args(argv)
    d = data.load()
    s = A.summary(d)
    m, y = A.monthly_additions(d), A.yearly(d)
    ev = recommender.evaluate(d)
    rec = recommender.Recommender(d)
    examples = {t: rec.similar(t) for t in EXAMPLES}

    f = cfg.FIGURES
    viz.cover_png(m, s, f / "cover.png")
    if not a.no_gif:
        viz.cover_gif(m, s, f / "cover.gif")
    viz.countries_png(A.countries(d), f / "countries.png")
    viz.shares_png(y, A.mature_share(d), s, f / "shares.png")
    viz.recommender_png(ev, f / "recommender.png")
    y.to_csv(cfg.REPORTS / "yearly.csv")
    (cfg.REPORTS / "summary.json").write_text(json.dumps({"summary": s, "evaluation": ev}, indent=2),
                                              encoding="utf-8")
    if not a.no_readme:
        update_readme(s, ev, examples)
    print(json.dumps({"summary": s, "evaluation": ev}, indent=2))


if __name__ == "__main__":
    main()
