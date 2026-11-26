<p align="center"><img src="reports/figures/cover.gif" width="100%" alt="netflix-analysis cover: titles added per month"></p>

# netflix-analysis

> What has Netflix been adding since 2015 — more TV? more mature content? from where? —
> and a content-based recommender that beats chance **4×** on genre relevance.

![python](https://img.shields.io/badge/python-3.10+-0aac23?style=flat-square&labelColor=07110a) ![tests](https://img.shields.io/badge/tests-4_passing-0aac23?style=flat-square&labelColor=07110a) ![nlp](https://img.shields.io/badge/TF--IDF-recommender-0aac23?style=flat-square&labelColor=07110a) ![portfolio](https://img.shields.io/badge/%3EK55-portfolio-39ff88?style=flat-square&labelColor=07110a)

**Part of:** [KRoT55 portfolio](https://github.com/KRoT55) · **Known issues:** [ISSUES.md](ISSUES.md)

---

## 🎯 Goal
The Netflix catalog is a public record of a strategy: what the company licenses or produces, and how
that changes. The goal is to read that strategy from messy catalog data, then reuse the same data for
something practical — "liked this, watch these".

## 🧩 Task
- **Input:** 8 807 Netflix titles with type, cast, director, countries, date added, rating, duration, genres, description.
- **Output:** trend charts (additions, TV share, mature share, countries) + a recommender with an offline evaluation and a small demo app.
- **Success metric:** every trend backed by a cleaned, reproducible table; recommender clearly above random and above description-only.

## 📦 Data
| Source | Rows | Period |
|---|---|---|
| [Kaggle "Netflix Movies and TV Shows"](https://www.kaggle.com/datasets/shivamb/netflix-shows) ([GitHub copy](https://github.com/LV-Engineer/EDA-and-Clean-the-Netflix-Dataset)) | 8 807 | added 2008 → Sep 2021 |

Cleaning (`data.py`, tested): 3 stand-up specials have their **duration shifted into the rating column**;
`date_added` has leading spaces and 10 blanks; durations mix "min" and "Seasons"; countries, genres
and cast are comma lists (split, exploded per analysis); 30% of titles have no director.
Trends use 2015–2021 (fewer than 100 additions per year before 2015).

## 🛠 Implementation
```
csv ─► clean (shifted fields, dates, durations, list columns)
         ├─► trends: monthly additions, TV share, mature share, countries, age at add
         └─► TF-IDF(description + genres×2 + director + top-3 cast + type) ─► cosine top-k
                └─► evaluation: precision@5 by genre overlap vs 3 baselines on 800 titles
```

## 🤔 Why this way
| Decision | Alternatives | Why |
|---|---|---|
| Content-based TF-IDF | collaborative filtering, embeddings | no user ratings in the data; TF-IDF is fast, explainable ("shares director X") and strong on short text |
| Metadata tokens (`g_`, `d_`, `c_` prefixes) | description only | people and genres carry most of the "feel" of a title; prefixes stop "drama" in a description colliding with the genre token |
| Genre-overlap precision@k | no evaluation | gives a number to compare variants; baselines show what "chance" looks like |
| 3-month rolling average | raw monthly counts | Netflix drops titles in batches; smoothing shows the trend, not the release calendar |

**Caveat:** genre overlap rewards models that use genres, so the 94% is optimistic for the full model —
the fair comparison is description-only (42%) vs random-same-type (41%): descriptions alone barely help.
See ISSUES #1.

## 📊 Results
<!-- results:start -->
| Finding | Number |
|---|---:|
| Titles in catalog | 8,807 (6,131 movies, 2,676 shows) |
| Peak year for additions | **2019** (2,016 titles) |
| TV share of additions, 2015 → 2021 | 31.7% → 33.7% |
| Mature-rated share, 2015 → 2021 | 39.0% → **45.3%** |
| Top producing countries | United States (3,690), then India |
| Missing director | 29.9% of titles |

**Recommender evaluation**

| Method | precision@5 |
|---|---:|
| Random | 23% |
| Random, same type | 41% |
| TF-IDF description | 42% |
| TF-IDF + genres + people | **94%** |

**Examples**

- **Stranger Things** → Helix, Nightflyers, Chilling Adventures of Sabrina, Manifest, The 4400
- **Narcos** → Narcos: Mexico, Marvel's Luke Cage, Person of Interest, Altered Carbon, Gotham
- **The Irishman** → GoodFellas, The Irishman: In Conversation, Raging Bull, Rolling Thunder Revue: A Bob Dylan Story by Martin Scorsese, Righteous Kill

![countries](reports/figures/countries.png)
![shares](reports/figures/shares.png)
![recommender](reports/figures/recommender.png)
<!-- results:end -->

## 🚀 Run it
```bash
git clone https://github.com/KRoT55/netflix-analysis && cd netflix-analysis
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
python -m netflix_analysis
streamlit run app/app.py
pytest -q
```

## 🔭 Next steps
- Sentence-embedding recommender (e.g. `all-MiniLM`) vs TF-IDF on a held-out, non-genre metric.
- Netflix originals vs licensed content (age at add is a proxy; join with an originals list).

## 💡 What I learned
- Real catalogs hide shifted columns and half-filled lists — clean with tests, not by eye.
- An evaluation metric can flatter a model built on the same signal; say so.
- TV share dipped in 2017–2018 as Netflix bought movies, then recovered.

---
<sub>Charts styled with [pstyle](https://github.com/KRoT55/pstyle) · built by <a href="https://github.com/KRoT55">KRoT55</a></sub>
