"""Recommender demo: `streamlit run app/app.py`."""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from netflix_analysis import data, recommender  # noqa: E402

st.set_page_config(page_title="netflix-analysis · KRoT55", page_icon="🎬", layout="wide")
st.markdown("### `krot55@portfolio:~$` netflix-analysis")


@st.cache_resource
def model():
    return recommender.Recommender(data.load())


rec = model()
title = st.selectbox("Pick a title you liked", sorted(rec.d["title"]), index=None,
                     placeholder="Stranger Things, Narcos, …")
if title:
    st.dataframe(rec.similar(title, k=10), use_container_width=True)
st.caption("TF-IDF over description, genres, director and top cast · built by "
           "[KRoT55](https://github.com/KRoT55)")
