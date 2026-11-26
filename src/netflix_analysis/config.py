from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
FIGURES = ROOT / "reports" / "figures"
REPORTS = ROOT / "reports"
RAW_FILE = DATA_RAW / "netflix_titles.csv"
SOURCE_URL = ("https://raw.githubusercontent.com/LV-Engineer/EDA-and-Clean-the-Netflix-Dataset/"
              "main/raw_data/netflix_titles.csv")
YEARS = (2015, 2021)          # before 2015 < 100 additions/yr; data ends Sep 2021
MATURE = {"TV-MA", "R", "NC-17"}
SEED = 42

for p in (DATA_RAW, FIGURES):
    p.mkdir(parents=True, exist_ok=True)
