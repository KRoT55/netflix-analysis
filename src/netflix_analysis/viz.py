"""Charts through pstyle (KRoT55 Terminal style)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import pstyle
from pstyle import palette as P

PROJECT = "netflix-analysis"
SRC = "Netflix titles catalog (Kaggle, 8,807 titles, to Sep 2021)"


def cover_gif(m: pd.DataFrame, s: dict, path: Path) -> Path:
    x = np.arange(len(m))

    def setup(ax):
        ticks = [i for i, d in enumerate(m.index) if d.month == 1]
        ax.set_xticks(ticks, [str(m.index[i].year) for i in ticks])
        ax.set_ylabel("titles added per month (3-mo avg)")
    pstyle.animate_lines(
        x, {"Movies": m["Movie"].to_numpy(), "TV shows": m["TV Show"].to_numpy()},
        "What Netflix added, month by month", "new titles per month, 3-month rolling average",
        source=SRC, project=PROJECT, path=path, fmt="{:.0f}",
        kpis=[(f"{s['titles']:,}", "titles"), (str(s["peak_year"]), "peak year")],
        setup=setup, command="python -m netflix_analysis --trend")
    return path


def cover_png(m, s, path: Path) -> Path:
    fig, ax = pstyle.figure("What Netflix added, month by month", "new titles per month, 3-month rolling average",
                            source=SRC, project=PROJECT,
                            kpis=[(f"{s['titles']:,}", "titles"), (str(s["peak_year"]), "peak year")],
                            command="python -m netflix_analysis --trend")
    x = np.arange(len(m))
    ax.plot(x, m["Movie"], label="Movies")
    ax.plot(x, m["TV Show"], label="TV shows")
    ax.set_xlim(0, len(x) + 10)
    pstyle.glow(ax)
    pstyle.label_ends(ax, fmt="{:.0f}")
    ticks = [i for i, d in enumerate(m.index) if d.month == 1]
    ax.set_xticks(ticks, [str(m.index[i].year) for i in ticks])
    ax.set_ylabel("titles added per month")
    pstyle.save(fig, path)
    return path


def countries_png(c: pd.Series, path: Path) -> Path:
    c = c.iloc[::-1]
    fig, ax = pstyle.figure("Where the catalog comes from", "titles per production country (co-productions count for each)",
                            source=SRC, project=PROJECT, command="python -m netflix_analysis --countries",
                            rect=pstyle.plot_rect(left=0.08, right=0.04, bottom=0.03))
    colors = [P.SERIES[1] if i == len(c) - 2 else P.SERIES[0] for i in range(len(c))]
    ax.barh(range(len(c)), c.values, color=colors, height=0.62, zorder=3)
    for i, v in enumerate(c.values):
        ax.text(v + c.max() * 0.01, i, f"{v:,}", va="center", fontsize=9.5, color=P.INK,
                family=P.FONT, fontweight="bold")
    ax.set_yticks(range(len(c)), c.index)
    ax.set_xlim(0, c.max() * 1.12)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("titles")
    pstyle.save(fig, path)
    return path


def shares_png(y: pd.DataFrame, mat: pd.Series, s: dict, path: Path) -> Path:
    fig, ax = pstyle.figure("More TV, more mature", "share of titles added each year, %",
                            source=SRC, project=PROJECT,
                            kpis=[(f"{s['mature_2021']:.0f}%", "mature 2021"),
                                  (f"{s['tv_share_2021']:.0f}%", "TV 2021")],
                            command="python -m netflix_analysis --shares")
    yrs = y.index.astype(int)
    ax.plot(yrs, mat.values * 100, label="Mature (TV-MA, R, NC-17)", marker="o", ms=5)
    ax.plot(yrs, y["tv_share"].values * 100, label="TV shows", marker="o", ms=5)
    ax.set_xlim(yrs.min() - 0.2, yrs.max() + 2.2)
    ax.set_ylim(0, 60)
    pstyle.glow(ax)
    pstyle.label_ends(ax, fmt="{:.0f}%")
    ax.set_xticks(yrs, [str(v) for v in yrs])
    ax.set_ylabel("% of titles added")
    pstyle.save(fig, path)
    return path


def recommender_png(ev: dict, path: Path) -> Path:
    labels = list(ev)
    vals = [ev[k] * 100 for k in labels]
    fig, ax = pstyle.figure("Does the recommender beat chance?",
                            "precision@5: share of recommendations sharing a genre with the query · 800 titles",
                            source=SRC, project=PROJECT,
                            kpis=[(f"{vals[-1]:.0f}%", "TF-IDF + meta"), (f"{vals[0]:.0f}%", "random")],
                            command="python -m netflix_analysis --evaluate",
                            rect=pstyle.plot_rect(bottom=0.05))
    pstyle.bars(ax, [l.replace("TF-IDF ", "TF-IDF\n").replace(", same type", "\nsame type") for l in labels],
                [round(v) for v in vals], fmt="{:g}%")
    ax.set_ylim(0, 110)
    ax.set_ylabel("precision@5, %")
    pstyle.save(fig, path)
    return path
