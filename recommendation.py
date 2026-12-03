"""
recommendation.py
=================
Content-based recommendation engine.

Idea in one sentence:
    Turn every title into a TF-IDF vector (from its genres, director, country,
    rating ...) and recommend the titles whose vectors point in the most
    similar direction (highest cosine similarity).

Memory note:
    We NEVER build the full 8783 x 8783 similarity matrix. For one selected
    title we compute just ONE row of similarities (1 x 8783). The TF-IDF
    matrix itself is sparse, so it is small.
"""

import difflib
import hashlib
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from data_preprocessing import (
    DATASET_PATH, BASE_DIR, FEATURE_WEIGHTS,
    load_and_preprocess, clean_text,
)

MODELS_DIR = BASE_DIR / "models"
MODEL_FILE = MODELS_DIR / "tfidf_model.joblib"
MODEL_VERSION = 1   # change this number if the feature-building code changes


class TitleNotFoundError(ValueError):
    """Raised when the requested title is not in the dataset.
    The error carries a list of similar title names to show to the user."""

    def __init__(self, message, suggestions=None):
        super().__init__(message)
        self.suggestions = suggestions or []


def _file_fingerprint(path) -> str:
    """SHA-256 of the dataset file; used to know if the saved model is outdated."""
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


class ContentRecommender:
    """TF-IDF + cosine-similarity recommender."""

    def __init__(self, data, vectorizer, tfidf_matrix):
        self.data = data.reset_index(drop=True)      # cleaned dataframe
        self.vectorizer = vectorizer                  # fitted TfidfVectorizer
        self.tfidf_matrix = tfidf_matrix              # sparse (n_titles x n_terms)
        # lowercase title -> row positions (for case-insensitive search)
        self._title_lookup = {}
        for pos, title in enumerate(self.data["title"]):
            self._title_lookup.setdefault(title.lower(), []).append(pos)
        self._label_lookup = {lab.lower(): i for i, lab in enumerate(self.data["display_label"])}

    # ------------------------------------------------------------------
    # Building the model
    # ------------------------------------------------------------------
    @classmethod
    def build(cls, data):
        """Fit TF-IDF on the 'content_features' column."""
        vectorizer = TfidfVectorizer(
            token_pattern=r"\S+",     # tokens are already clean, split on spaces
            lowercase=False,          # tokens are already lowercase
            sublinear_tf=True,        # 1 + log(tf): repeating a token has diminishing effect
            norm="l2",                # unit-length vectors -> dot product == cosine similarity
        )
        matrix = vectorizer.fit_transform(data["content_features"])
        return cls(data, vectorizer, matrix)

    # ------------------------------------------------------------------
    # Searching for a title
    # ------------------------------------------------------------------
    def find_index(self, name):
        """Return the row number of a title, or None. Case-insensitive.
        Accepts a plain title or the app's 'Title  (Type, Year)' label."""
        if not isinstance(name, str) or not clean_text(name):
            return None
        key = clean_text(name).lower()
        if key in self._title_lookup:
            return self._title_lookup[key][0]
        label_key = " ".join(name.lower().split())
        for lab, idx in self._label_lookup.items():
            if " ".join(lab.split()) == label_key:
                return idx
        return None

    def suggest_titles(self, name, n=5):
        """Titles that look like the (mistyped) name: contains-match first, then fuzzy."""
        if not isinstance(name, str) or not clean_text(name):
            return []
        key = clean_text(name).lower()
        titles = list(self._title_lookup.keys())
        contains = [t for t in titles if key in t][:n]
        fuzzy = difflib.get_close_matches(key, titles, n=n, cutoff=0.6)
        out = []
        for t in contains + fuzzy:
            real = self.data.loc[self._title_lookup[t][0], "title"]
            if real not in out:
                out.append(real)
        return out[:n]

    # ------------------------------------------------------------------
    # Similarity + ranking
    # ------------------------------------------------------------------
    def similarity_to_all(self, query_vector):
        """Cosine similarity between ONE vector and every title -> 1-D array."""
        return cosine_similarity(query_vector, self.tfidf_matrix).ravel()

    def _rank(self, scores, exclude_idx, query_year, top_n):
        """
        Sort by similarity (high -> low). Many titles have IDENTICAL feature
        vectors, so ties are common. Tie-break: release year closest to the
        selected title, then row order (so results are always repeatable).
        """
        scores = np.asarray(scores, dtype=float).copy()
        if exclude_idx is not None:
            scores[exclude_idx] = -np.inf             # never recommend the title itself
        year_gap = np.abs(self.data["release_year"].to_numpy() - query_year)
        order = np.lexsort((np.arange(len(scores)), year_gap, -np.round(scores, 10)))
        order = [i for i in order if np.isfinite(scores[i])][:top_n]
        return order, scores[order]

    def recommend_by_index(self, idx, top_n=10):
        """Recommend for the title at row position `idx`."""
        scores = self.similarity_to_all(self.tfidf_matrix[idx])
        order, top_scores = self._rank(scores, idx, self.data.loc[idx, "release_year"], top_n)
        result = self.data.iloc[order].copy()
        result["similarity_score"] = np.clip(top_scores, 0.0, 1.0)  # guard against 1.0000000002
        # genres shared with the selected title (easy to explain why it was recommended)
        query_genres = set(self.data.loc[idx, "genres_list"])
        result["shared_genres"] = result["genres_list"].map(
            lambda g: [x for x in g if x in query_genres])
        return result.reset_index(drop=True)

    def recommend(self, title, top_n=10):
        """
        Main public function.
        Returns a dataframe of the `top_n` most similar titles.
        Raises TitleNotFoundError (with suggestions) for unknown/invalid names.
        """
        idx = self.find_index(title)
        if idx is None:
            if not isinstance(title, str) or not clean_text(title):
                raise TitleNotFoundError("Please enter or select a title.")
            raise TitleNotFoundError(
                f"'{clean_text(title)}' was not found in the dataset.",
                self.suggest_titles(title))
        return self.recommend_by_index(idx, top_n)

    # ------------------------------------------------------------------
    # Saving / loading the fitted model (so the app starts fast)
    # ------------------------------------------------------------------
    def save(self, path=MODEL_FILE, dataset_path=DATASET_PATH):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "version": MODEL_VERSION,
            "dataset_hash": _file_fingerprint(dataset_path),
            "weights": FEATURE_WEIGHTS,
            "data": self.data,
            "vectorizer": self.vectorizer,
            "tfidf_matrix": self.tfidf_matrix,
        }, path, compress=3)


def load_or_build(dataset_path=DATASET_PATH, model_path=MODEL_FILE, force_rebuild=False):
    """
    Load the saved model if it matches the current dataset file and settings,
    otherwise rebuild it from the CSV and save it again.
    """
    dataset_path, model_path = Path(dataset_path), Path(model_path)
    if not force_rebuild and model_path.exists():
        try:
            saved = joblib.load(model_path)
            if (saved.get("version") == MODEL_VERSION
                    and saved.get("weights") == FEATURE_WEIGHTS
                    and saved.get("dataset_hash") == _file_fingerprint(dataset_path)):
                return ContentRecommender(saved["data"], saved["vectorizer"], saved["tfidf_matrix"])
        except Exception:
            pass   # corrupted / incompatible file -> just rebuild below
    recommender = ContentRecommender.build(load_and_preprocess(dataset_path))
    try:
        recommender.save(model_path, dataset_path)
    except OSError:
        pass       # read-only folder: the model still works, it just is not cached
    return recommender


if __name__ == "__main__":
    rec = load_or_build()
    print(f"Model ready: {len(rec.data)} titles, {rec.tfidf_matrix.shape[1]} TF-IDF terms.")
    for name in ["Ganglands", "Stranger Things"]:
        out = rec.recommend(name)
        print(f"\nTop 10 for '{name}':")
        print(out[["title", "type", "release_year", "similarity_score"]].to_string())
