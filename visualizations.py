"""
visualizations.py
=================
All charts of the project. Every function takes the cleaned dataframe (real
dataset values) and RETURNS a matplotlib Figure, so the same code is used by
  * the Streamlit app (st.pyplot), and
  * this file when run as a script (saves PNG files to reports/figures/).

Run:  python visualizations.py

Colour choices: Movie = blue, TV Show = orange (two colours that stay
distinguishable for colour-blind readers; checked with a palette validator),
single-series charts use the same blue. Dark chart surface to match the app.
"""

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from data_preprocessing import BASE_DIR, load_and_preprocess

FIGURES_DIR = BASE_DIR / "reports" / "figures"

# ---- colours ---------------------------------------------------------------
SURFACE = "#1a1a19"      # chart background
TEXT = "#f0efec"         # main text
TEXT_SOFT = "#c3c2b7"    # axis labels / secondary text
GRID = "#3a3a38"         # faint grid lines
BLUE = "#3987e5"         # Movie / single series
ORANGE = "#d95926"       # TV Show
TYPE_COLORS = {"Movie": BLUE, "TV Show": ORANGE}


def _style(fig, ax):
    """Apply the same dark, minimal style to every chart."""
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=TEXT_SOFT, labelsize=10, length=0)
    ax.xaxis.label.set_color(TEXT_SOFT)
    ax.yaxis.label.set_color(TEXT_SOFT)
    ax.title.set_color(TEXT)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.grid(False)


def _title(fig, text, size=14):
    """Left-aligned, light-coloured chart title placed at the top of the figure."""
    fig.suptitle(text, x=0.02, y=0.98, ha="left", va="top", color=TEXT, fontsize=size)


def _legend(ax, **kw):
    leg = ax.legend(frameon=False, labelcolor=TEXT, fontsize=10, **kw)
    return leg


# ---- 1. Movies vs TV Shows -------------------------------------------------
def plot_type_distribution(data):
    """Number of Movies and TV Shows (bar chart with counts and percentages)."""
    counts = data["type"].value_counts()
    order = [t for t in ["Movie", "TV Show"] if t in counts.index] + \
            [t for t in counts.index if t not in ("Movie", "TV Show")]
    counts = counts.reindex(order)
    fig, ax = plt.subplots(figsize=(6, 4))
    _style(fig, ax)
    colors = [TYPE_COLORS.get(t, BLUE) for t in counts.index]
    bars = ax.bar(counts.index, counts.values, color=colors, width=0.5)
    total = counts.sum()
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:,}\n({value / total:.1%})",
                ha="center", va="bottom", color=TEXT, fontsize=11)
    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_yticks([])
    _title(fig, "Movies vs TV Shows", 14)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


# ---- 2. Top 10 genres ------------------------------------------------------
def genre_counts(data):
    """Count how many titles carry each genre (a title can have several)."""
    counter = Counter(g for genres in data["genres_list"] for g in genres)
    return pd.Series(counter).sort_values(ascending=False)


def plot_top_genres(data, n=10):
    """Horizontal bar chart of the n most common genres."""
    top = genre_counts(data).head(n)[::-1]          # reversed so the biggest is on top
    fig, ax = plt.subplots(figsize=(7, 4.6))
    _style(fig, ax)
    bars = ax.barh(top.index, top.values, color=BLUE, height=0.62)
    for bar, value in zip(bars, top.values):
        ax.text(value + top.max() * 0.012, bar.get_y() + bar.get_height() / 2, f"{value:,}",
                va="center", color=TEXT, fontsize=10)
    ax.set_xlim(0, top.max() * 1.12)
    ax.set_xticks([])
    _title(fig, f"Top {n} genres (a title can have several genres)", 14)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


# ---- 3. Release-year distribution ------------------------------------------
def plot_release_year_distribution(data):
    """Stacked histogram of release years, 5-year bins, split by Movie / TV Show."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    _style(fig, ax)
    start = int(data["release_year"].min()) // 5 * 5
    end = int(data["release_year"].max()) // 5 * 5 + 5
    bins = np.arange(start, end + 1, 5)
    bottom = np.zeros(len(bins) - 1)
    for kind in [t for t in ["Movie", "TV Show"] if t in set(data["type"])]:
        counts, _ = np.histogram(data.loc[data["type"] == kind, "release_year"], bins=bins)
        ax.bar(bins[:-1], counts, width=5, bottom=bottom, align="edge", label=kind,
               color=TYPE_COLORS[kind], edgecolor=SURFACE, linewidth=1.5)
        bottom += counts
    ax.set_xlabel("Release year (5-year bins)")
    ax.set_ylabel("Number of titles")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    _title(fig, "Content release-year distribution", 14)
    _legend(ax, loc="upper left")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


# ---- 4. Content type distribution (maturity rating, split by type) ----------
def plot_rating_distribution(data):
    """Titles per maturity rating (TV-MA, PG ...), split by Movie / TV Show."""
    table = pd.crosstab(data["rating"], data["type"])
    table = table.loc[table.sum(axis=1).sort_values(ascending=False).index]
    table = table.loc[table.sum(axis=1) > 0].head(10)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    _style(fig, ax)
    x = np.arange(len(table))
    kinds = [t for t in ["Movie", "TV Show"] if t in table.columns]
    width = 0.38
    for i, kind in enumerate(kinds):
        ax.bar(x + (i - (len(kinds) - 1) / 2) * width, table[kind].values, width=width * 0.92,
               label=kind, color=TYPE_COLORS[kind])
    ax.set_xticks(x)
    ax.set_xticklabels(table.index)
    ax.set_ylabel("Number of titles")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    _title(fig, "Content type distribution: maturity rating by type (top 10 ratings)", 13)
    _legend(ax, loc="upper right")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


# ---- 5. Similarity scores of one recommendation list ------------------------
def plot_similarity_scores(result, selected_title):
    """Bar chart of the cosine-similarity scores of the recommended titles."""
    shown = result.iloc[::-1]                         # rank 1 at the top
    labels = [f"{t[:34]}{'...' if len(t) > 34 else ''}" for t in shown["title"]]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    _style(fig, ax)
    bars = ax.barh(labels, shown["similarity_score"], color=BLUE, height=0.62)
    for bar, value in zip(bars, shown["similarity_score"]):
        ax.text(value + 0.01, bar.get_y() + bar.get_height() / 2, f"{value:.3f}",
                va="center", color=TEXT, fontsize=10)
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("Cosine similarity (0 = nothing in common, 1 = identical features)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    _title(fig, f"Similarity scores - recommendations for '{selected_title[:40]}'", 13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


def plot_score_distribution(top1_scores, top10_scores):
    """Histogram of the best (rank 1) and 10th-best (rank 10) similarity scores
    over many different query titles. Used in the model evaluation."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    _style(fig, ax)
    bins = np.linspace(0, 1, 26)
    ax.hist(top1_scores, bins=bins, color=BLUE, label="Rank 1 score", edgecolor=SURFACE, linewidth=1)
    ax.hist(top10_scores, bins=bins, color=ORANGE, label="Rank 10 score", edgecolor=SURFACE,
            linewidth=1, alpha=0.9)
    ax.set_xlabel("Cosine similarity score")
    ax.set_ylabel("Number of query titles")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    _title(fig, "Distribution of similarity scores across all titles", 13)
    _legend(ax, loc="upper left")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


# ---- Run as a script: save all PNG files -------------------------------------
def save_all_figures(data, recommender=None, example_title="Ganglands"):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    jobs = {
        "01_movies_vs_tv_shows.png": plot_type_distribution(data),
        "02_top_10_genres.png": plot_top_genres(data),
        "03_release_year_distribution.png": plot_release_year_distribution(data),
        "04_rating_distribution_by_type.png": plot_rating_distribution(data),
    }
    if recommender is not None:
        jobs["05_similarity_scores_example.png"] = plot_similarity_scores(
            recommender.recommend(example_title), example_title)
    for name, fig in jobs.items():
        fig.savefig(FIGURES_DIR / name, dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)
        print("saved", (FIGURES_DIR / name).relative_to(BASE_DIR))


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")                  # no window needed when saving files
    from recommendation import load_or_build
    rec = load_or_build()
    save_all_figures(rec.data, rec)
