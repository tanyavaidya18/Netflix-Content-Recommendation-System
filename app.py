



"""
app.py - Streamlit web application
==================================
Run with:   streamlit run app.py

An independent, educational project. It is NOT an official Netflix product and
uses no Netflix logos or artwork; it only uses a public titles dataset.
"""

import html
import json

import matplotlib.pyplot as plt
import streamlit as st

from data_preprocessing import BASE_DIR
from recommendation import TitleNotFoundError, load_or_build
from visualizations import (
    genre_counts, plot_rating_distribution, plot_release_year_distribution,
    plot_similarity_scores, plot_top_genres, plot_type_distribution,
)

st.set_page_config(page_title="Netflix Content Recommendation System",
                   page_icon="🎬", layout="wide")

# --------------------------------------------------------------------------
# Styling (plain CSS). Cards use a CSS grid, so the layout adapts to the
# screen width: many columns on desktop, one column on a phone.
# --------------------------------------------------------------------------
CSS = """
<style>
.block-container {padding-top: 1.5rem; max-width: 1250px;}
.hero {
  background: linear-gradient(120deg, #2b0a0c 0%, #141414 55%, #141414 100%);
  border: 1px solid #3a1c1e; border-radius: 16px;
  padding: clamp(1.2rem, 4vw, 2.6rem); margin-bottom: 1.2rem;
}
.hero h1 {font-size: clamp(1.7rem, 4.5vw, 3rem); margin: 0 0 .4rem 0; letter-spacing: -.5px;}
.hero h1 span {color: #E5484D;}
.hero p {font-size: clamp(.95rem, 2vw, 1.12rem); color: #c3c2b7; margin: 0; max-width: 780px;}
.pill {display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: .78rem;
       margin: 0 6px 6px 0; background:#2a2a28; color:#e6e5df; border:1px solid #3a3a38;}
.pill.shared {background:#3a1416; border-color:#7a2a2e; color:#ffd9da;}
.badge {padding: 2px 9px; border-radius: 6px; font-size:.75rem; font-weight:600; color:#fff;}
.badge.movie {background:#2a6fc4;} .badge.tv {background:#c04d1d;} .badge.other {background:#555;}
.rating {border:1px solid #6b6a64; border-radius:6px; padding:1px 7px; font-size:.75rem; color:#e6e5df;}
.selected {background:#1f1f1e; border:1px solid #3a3a38; border-left:5px solid #D81F26;
           border-radius:12px; padding:1rem 1.2rem; margin: .5rem 0 1.2rem 0;}
.grid {display:grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 14px;}
.card {background:#1f1f1e; border:1px solid #333331; border-radius:14px; padding:14px 16px;
       display:flex; flex-direction:column; gap:8px; transition: transform .15s, border-color .15s;}
.card:hover {transform: translateY(-3px); border-color:#D81F26;}
.card .top {display:flex; justify-content:space-between; align-items:center;}
.card .rank {font-size:1.5rem; font-weight:800; color:#D81F26;}
.card h3 {margin:0; font-size:1.08rem; line-height:1.3;}
.meta {color:#c3c2b7; font-size:.85rem;}
.why {color:#a9a89f; font-size:.82rem; border-top:1px dashed #3a3a38; padding-top:8px;}
.bar {height:8px; background:#33332f; border-radius:99px; overflow:hidden;}
.bar > div {height:100%; background:linear-gradient(90deg,#D81F26,#ff6b6f);}
.score {display:flex; justify-content:space-between; font-size:.8rem; color:#c3c2b7;}
.footer {color:#8d8c84; font-size:.8rem; text-align:center; margin-top:2.5rem;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Load the model once (cached) - shows a friendly error if something is wrong
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading dataset and building the TF-IDF model...")
def get_recommender():
    return load_or_build()


try:
    rec = get_recommender()
except (FileNotFoundError, ValueError) as err:
    st.error(f"Could not load the dataset: {err}")
    st.stop()
except Exception as err:  # any unexpected problem is shown clearly instead of crashing
    st.error(f"Unexpected error while loading the model: {err}")
    st.stop()

data = rec.data
e = html.escape   # every dataset text is escaped before being placed in HTML


# --------------------------------------------------------------------------
# Small helpers that build HTML
# --------------------------------------------------------------------------
def type_badge(kind):
    css = {"Movie": "movie", "TV Show": "tv"}.get(kind, "other")
    return f'<span class="badge {css}">{e(kind)}</span>'


def why_text(row, selected):
    """Explain the recommendation using attributes shared with the selected title."""
    parts = []
    if row["shared_genres"]:
        parts.append("shared genres: " + ", ".join(row["shared_genres"]))
    if row["country"] != "Unknown" and row["country"] == selected["country"]:
        parts.append(f"same country ({row['country']})")
    if row["director"] != "Unknown" and row["director"] == selected["director"]:
        parts.append(f"same director ({row['director']})")
    if row["rating"] != "Not Rated" and row["rating"] == selected["rating"]:
        parts.append(f"same rating ({row['rating']})")
    return "Why: " + "; ".join(parts) if parts else "Why: similar overall feature profile"


def card_html(rank, row, selected):
    genres = "".join(
        f'<span class="pill{" shared" if g in row["shared_genres"] else ""}">{e(g)}</span>'
        for g in row["genres_list"]) or '<span class="pill">Genre unknown</span>'
    pct = row["similarity_score"] * 100
    return (
        '<div class="card">'
        f'<div class="top"><span class="rank">#{rank}</span>{type_badge(row["type"])}</div>'
        f'<h3>{e(row["title"])}</h3>'
        f'<div class="meta">{row["release_year"]} &nbsp;·&nbsp; <span class="rating">{e(row["rating"])}</span>'
        f' &nbsp;·&nbsp; {e(row["duration"])}</div>'
        f'<div>{genres}</div>'
        f'<div class="meta">Director: {e(row["director"])}<br>Country: {e(row["country"])}</div>'
        f'<div class="why">{e(why_text(row, selected))}</div>'
        f'<div class="score"><span>Match</span><b>{pct:.1f}%</b></div>'
        f'<div class="bar"><div style="width:{pct:.1f}%"></div></div>'
        '</div>'
    )


def show_recommendations(result, idx):
    selected = data.loc[idx]
    genres = "".join(f'<span class="pill">{e(g)}</span>' for g in selected["genres_list"])
    st.markdown(
        '<div class="selected">'
        f'<div class="meta">Because you picked</div>'
        f'<h3 style="margin:.1rem 0 .4rem 0">{e(selected["title"])} &nbsp;{type_badge(selected["type"])}</h3>'
        f'<div class="meta">{selected["release_year"]} &nbsp;·&nbsp; '
        f'<span class="rating">{e(selected["rating"])}</span> &nbsp;·&nbsp; {e(selected["duration"])}'
        f' &nbsp;·&nbsp; {e(selected["country"])}</div>'
        f'<div style="margin-top:.5rem">{genres}</div></div>',
        unsafe_allow_html=True)

    st.subheader(f"Top {len(result)} similar titles")
    cards = "".join(card_html(i + 1, row, selected) for i, row in result.iterrows())
    st.markdown(f'<div class="grid">{cards}</div>', unsafe_allow_html=True)

    st.subheader("Similarity scores")
    fig = plot_similarity_scores(result, selected["title"])
    st.pyplot(fig, width="content")
    plt.close(fig)

    with st.expander("Show results as a table / download CSV"):
        table = result[["title", "type", "release_year", "rating", "listed_in",
                        "director", "country", "similarity_score"]].copy()
        table["similarity_score"] = table["similarity_score"].round(4)
        st.dataframe(table, width="stretch", hide_index=True)
        st.download_button("Download CSV", table.to_csv(index=False).encode("utf-8"),
                           file_name="recommendations.csv", mime="text/csv")


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
st.markdown(
    '<div class="hero"><h1>Netflix Content <span>Recommendation</span> System</h1>'
    '<p>Pick a movie or TV show and get the 10 most similar titles. The system is '
    '<b>content-based</b>: it compares genres, director, country, rating, length and era '
    'using <b>TF-IDF</b> vectors and <b>cosine similarity</b>.</p></div>',
    unsafe_allow_html=True)

tab_reco, tab_insights, tab_about = st.tabs(["🎬 Recommend", "📊 Dataset insights", "ℹ️ How it works"])

# ---- Tab 1: recommendations -------------------------------------------------
with tab_reco:
    left, right = st.columns([1, 3])
    with left:
        kind = st.radio("Filter the list", ["All", "Movie", "TV Show"], horizontal=True)
    options = data if kind == "All" else data[data["type"] == kind]
    labels = sorted(options["display_label"].tolist(), key=str.lower)

    with right:
        chosen = st.selectbox(f"Search and select a title ({len(labels):,} available)",
                              labels, index=None, key=f"select_{kind}",
                              placeholder="Start typing a movie or TV show name...")
    typed = st.text_input("Or type an exact title (optional)",
                          placeholder="e.g. Stranger Things",
                          help="If you type a title here it is used instead of the list above.")

    go = st.button("Recommend 🎯", type="primary")

    if go:
        query = typed.strip() if typed.strip() else chosen
        try:
            with st.spinner("Finding similar titles..."):
                idx = rec.find_index(query)
                if idx is None:                     # raises TitleNotFoundError with suggestions
                    rec.recommend(query)
                result = rec.recommend_by_index(idx, top_n=10)
            show_recommendations(result, idx)
        except TitleNotFoundError as err:
            st.error(str(err))
            if err.suggestions:
                st.info("Did you mean: " + " · ".join(err.suggestions))
        except Exception as err:
            st.error(f"Something went wrong while creating recommendations: {err}")
    else:
        st.info("Choose a title above and press **Recommend**. Tip: click the drop-down and start "
                "typing to search.")
        st.markdown("**Popular genres to explore:** " + " ".join(
            f'<span class="pill">{e(g)}</span>' for g in
            genre_counts(data).head(8).index), unsafe_allow_html=True)

# ---- Tab 2: dataset insights ------------------------------------------------
with tab_insights:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Titles", f"{len(data):,}")
    c2.metric("Movies", f"{(data['type'] == 'Movie').sum():,}")
    c3.metric("TV Shows", f"{(data['type'] == 'TV Show').sum():,}")
    c4.metric("Release years", f"{data['release_year'].min()} - {data['release_year'].max()}")
    col_a, col_b = st.columns(2)
    for col, plot in [(col_a, plot_type_distribution), (col_b, plot_top_genres),
                      (col_a, plot_release_year_distribution), (col_b, plot_rating_distribution)]:
        with col:
            fig = plot(data)
            st.pyplot(fig, width="stretch")
            plt.close(fig)

# ---- Tab 3: how it works ----------------------------------------------------
with tab_about:
    st.markdown("""
### How the recommendations are made
1. **Clean the data** - remove duplicates, treat placeholders such as *Not Given* as missing.
2. **Combine attributes into one text** per title: genres (weighted most), director, country, rating,
   length and decade of release.
3. **TF-IDF** turns each text into a vector. Rare, specific tokens (a particular director or a niche
   genre) get higher weight than tokens that appear everywhere.
4. **Cosine similarity** measures the angle between the selected title's vector and every other
   title's vector (1 = same direction, 0 = nothing in common).
5. The **10 highest scores** are shown (the selected title itself is never included).

### Honest notes
* The dataset file has **no description or cast column**, so those are not used (and not shown).
* Similarity here means *similar metadata*, not similar story or plot.
* There is no user-rating data, so no accuracy percentage is claimed.
""")
    results_file = BASE_DIR / "reports" / "evaluation_results.json"
    if results_file.exists():
        try:
            ev = json.loads(results_file.read_text(encoding="utf-8"))
            ho = ev["genre_holdout_test"]
            st.markdown(
                f"**Evaluation (genre hold-out test, {ho['queries']:,} queries):** precision@10 = "
                f"{ho['precision_at_10_model']:.3f} vs {ho['precision_at_10_random_baseline']:.3f} "
                f"for random recommendations ({ho['lift_over_random']}x). See the project report for details.")
        except (KeyError, ValueError):
            pass

st.markdown('<div class="footer">Independent educational project - not affiliated with, endorsed by, '
            'or an official product of Netflix. Built with Python, scikit-learn and Streamlit.</div>',
            unsafe_allow_html=True)
