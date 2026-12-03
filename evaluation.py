"""
evaluation.py
=============
Evaluation of the content-based recommender.

WHY NOT "ACCURACY"?
    This dataset has no user ratings and no "correct answer" list, so a classic
    accuracy percentage cannot be computed. We use methods that fit
    content-based systems and compare every result with a RANDOM BASELINE,
    so the numbers can be interpreted honestly.

Methods
    1. Similarity-score analysis (all titles): distribution of the rank-1 and
       rank-10 scores, score range check, number of tied scores.
    2. Attribute consistency (sample): do recommendations have the same type
       (Movie / TV Show) and overlapping genres? Compared with 10 random titles.
       (Genres are model inputs, so this shows the model is internally
       consistent - it is NOT independent proof of quality.)
    3. Genre hold-out test (sample)  <- the most meaningful test.
       For a title with >= 2 genres we HIDE one genre from the query, ask the
       model for 10 recommendations, and measure how many recommendations
       carry the hidden genre (precision@10). Random chance = share of the
       catalogue having that genre. The query title itself is excluded.
    4. Catalogue coverage: how many different titles ever appear in a top-10 list.

Run:  python evaluation.py      (about 30-60 seconds)
Outputs: reports/evaluation_results.json, reports/evaluation_examples.md,
         reports/figures/06_score_distribution.png
"""

import json
import time

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from data_preprocessing import BASE_DIR, build_content_features, split_list
from recommendation import ContentRecommender, load_or_build

REPORTS_DIR = BASE_DIR / "reports"
TOP_N = 10
SEED = 42


def _top_for_all_titles(rec, top_n=TOP_N, batch=500):
    """Top-n recommendations (row positions) and scores for EVERY title.
    Done in batches so we never hold the full N x N matrix in memory."""
    n = len(rec.data)
    years = rec.data["release_year"].to_numpy()
    all_idx = np.zeros((n, top_n), dtype=int)
    all_scores = np.zeros((n, top_n))
    for start in range(0, n, batch):
        stop = min(start + batch, n)
        sims = cosine_similarity(rec.tfidf_matrix[start:stop], rec.tfidf_matrix)
        for row, q in enumerate(range(start, stop)):
            order, sc = rec._rank(sims[row], q, years[q], top_n)
            all_idx[q] = order
            all_scores[q] = np.clip(sc, 0, 1)
    return all_idx, all_scores


def similarity_analysis(rec, all_idx, all_scores):
    """Method 1 + coverage."""
    top1, top10 = all_scores[:, 0], all_scores[:, -1]
    n = len(rec.data)
    self_recommended = int(sum(q in all_idx[q] for q in range(n)))
    tied_lists = int(np.sum(np.isclose(top1, top10, atol=1e-9)))
    return {
        "titles_evaluated": n,
        "score_min": float(all_scores.min()),
        "score_max": float(all_scores.max()),
        "all_scores_between_0_and_1": bool(all_scores.min() >= 0 and all_scores.max() <= 1),
        "self_recommended_count": self_recommended,
        "rank1_score_mean": float(top1.mean()),
        "rank1_score_median": float(np.median(top1)),
        "rank10_score_mean": float(top10.mean()),
        "rank10_score_median": float(np.median(top10)),
        "rank10_score_min": float(top10.min()),
        "lists_where_all_10_scores_identical": tied_lists,
        "lists_where_all_10_scores_identical_pct": round(100 * tied_lists / n, 2),
        "catalogue_coverage_titles": int(len(np.unique(all_idx))),
        "catalogue_coverage_pct": round(100 * len(np.unique(all_idx)) / n, 2),
    }


def consistency_analysis(rec, all_idx, sample_size=2000, seed=SEED):
    """Method 2: same-type rate and genre overlap (Jaccard) vs random titles."""
    rng = np.random.default_rng(seed)
    n = len(rec.data)
    sample = rng.choice(n, size=min(sample_size, n), replace=False)
    types = rec.data["type"].to_numpy()
    genres = [set(g) for g in rec.data["genres_list"]]

    def jaccard(a, b):
        return len(a & b) / len(a | b) if (a | b) else 0.0

    rec_same_type, rnd_same_type, rec_jac, rnd_jac = [], [], [], []
    for q in sample:
        random_ids = rng.choice(np.delete(np.arange(n), q), size=TOP_N, replace=False)
        rec_same_type.append(np.mean(types[all_idx[q]] == types[q]))
        rnd_same_type.append(np.mean(types[random_ids] == types[q]))
        rec_jac.append(np.mean([jaccard(genres[q], genres[i]) for i in all_idx[q]]))
        rnd_jac.append(np.mean([jaccard(genres[q], genres[i]) for i in random_ids]))
    return {
        "sample_size": int(len(sample)),
        "same_type_rate_model": round(float(np.mean(rec_same_type)), 4),
        "same_type_rate_random": round(float(np.mean(rnd_same_type)), 4),
        "genre_jaccard_model": round(float(np.mean(rec_jac)), 4),
        "genre_jaccard_random": round(float(np.mean(rnd_jac)), 4),
    }


def genre_holdout_test(rec, sample_size=2000, seed=SEED):
    """Method 3: hide one genre of the query, check it is recovered in the top 10."""
    rng = np.random.default_rng(seed)
    data = rec.data
    n = len(data)
    years = data["release_year"].to_numpy()
    genre_sets = [set(g) for g in data["genres_list"]]

    # how common is each genre -> random-chance baseline
    from collections import Counter
    freq = Counter(g for s in genre_sets for g in s)

    candidates = [i for i in range(n) if len(data.loc[i, "genres_list"]) >= 2]
    chosen = rng.choice(candidates, size=min(sample_size, len(candidates)), replace=False)

    precisions, baselines, hits, random_hits = [], [], [], []
    for q in chosen:
        row = data.loc[q]
        hidden = rng.choice(row["genres_list"])
        remaining = [g for g in row["genres_list"] if g != hidden]
        # display placeholders ("Unknown", "Not Rated") must not become features
        text = build_content_features(
            row["type"], remaining,
            "" if row["director"] == "Unknown" else row["director"],
            "" if row["country"] == "Unknown" else row["country"],
            "" if row["rating"] == "Not Rated" else row["rating"],
            "" if row["duration"] == "Unknown" else row["duration"],
            row["release_year"])
        sims = rec.similarity_to_all(rec.vectorizer.transform([text]))
        order, _ = rec._rank(sims, q, years[q], TOP_N)
        has_hidden = [hidden in genre_sets[i] for i in order]
        precisions.append(np.mean(has_hidden))
        hits.append(any(has_hidden))
        p = (freq[hidden] - 1) / (n - 1)               # chance a random OTHER title has it
        baselines.append(p)
        random_hits.append(1 - (1 - p) ** TOP_N)       # chance >=1 of 10 random titles has it
    prec, base = float(np.mean(precisions)), float(np.mean(baselines))

    # Breakdown by how common the hidden genre is (rare genres are the real test:
    # for very common genres even random lists almost always contain them).
    precisions, baselines = np.array(precisions), np.array(baselines)
    hits, random_hits = np.array(hits, dtype=float), np.array(random_hits)
    buckets = {"rare_genre_under_2pct": baselines < 0.02,
               "medium_genre_2_to_10pct": (baselines >= 0.02) & (baselines < 0.10),
               "common_genre_over_10pct": baselines >= 0.10}
    by_prevalence = {}
    for name, mask in buckets.items():
        if mask.sum() == 0:
            continue
        by_prevalence[name] = {
            "queries": int(mask.sum()),
            "precision_at_10_model": round(float(precisions[mask].mean()), 4),
            "precision_at_10_random_baseline": round(float(baselines[mask].mean()), 4),
            "lift_over_random": round(float(precisions[mask].mean() / baselines[mask].mean()), 2),
            "hit_rate_at_10_model": round(float(hits[mask].mean()), 4),
            "hit_rate_at_10_random_baseline": round(float(random_hits[mask].mean()), 4),
        }
    return {
        "queries": int(len(chosen)),
        "precision_at_10_model": round(prec, 4),
        "precision_at_10_random_baseline": round(base, 4),
        "lift_over_random": round(prec / base, 2) if base else None,
        "hit_rate_at_10_model": round(float(np.mean(hits)), 4),
        "hit_rate_at_10_random_baseline": round(float(np.mean(random_hits)), 4),
        "by_hidden_genre_prevalence": by_prevalence,
    }


def example_tables(rec, titles):
    """Markdown tables with real recommendations for a few titles."""
    out = []
    for name in titles:
        idx = rec.find_index(name)
        if idx is None:
            continue
        sel = rec.data.loc[idx]
        res = rec.recommend_by_index(idx)
        out.append(f"### {sel['title']}  ({sel['type']}, {sel['release_year']}, {sel['rating']})")
        out.append(f"Genres: {sel['listed_in']}  |  Director: {sel['director']}  |  Country: {sel['country']}\n")
        out.append("| # | Title | Type | Year | Genres | Score |")
        out.append("|---|-------|------|------|--------|-------|")
        for i, r in res.iterrows():
            out.append(f"| {i + 1} | {r['title']} | {r['type']} | {r['release_year']} | "
                       f"{r['listed_in']} | {r['similarity_score']:.3f} |")
        out.append("")
    return "\n".join(out)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from visualizations import FIGURES_DIR, plot_score_distribution

    start = time.time()
    rec = load_or_build()
    print(f"Model loaded: {len(rec.data)} titles")

    all_idx, all_scores = _top_for_all_titles(rec)
    results = {
        "similarity_analysis": similarity_analysis(rec, all_idx, all_scores),
        "consistency_vs_random": consistency_analysis(rec, all_idx),
        "genre_holdout_test": genre_holdout_test(rec),
    }
    results["runtime_seconds"] = round(time.time() - start, 1)

    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "evaluation_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig = plot_score_distribution(all_scores[:, 0], all_scores[:, -1])
    fig.savefig(FIGURES_DIR / "06_score_distribution.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    examples = ["Ganglands", "Stranger Things", "Dick Johnson Is Dead", "Child's Play", "Naruto"]
    (REPORTS_DIR / "evaluation_examples.md").write_text(
        "# Example recommendations (real output of the model)\n\n" + example_tables(rec, examples),
        encoding="utf-8")

    print(json.dumps(results, indent=2))
    print("Saved: reports/evaluation_results.json, reports/evaluation_examples.md, "
          "reports/figures/06_score_distribution.png")


if __name__ == "__main__":
    main()
