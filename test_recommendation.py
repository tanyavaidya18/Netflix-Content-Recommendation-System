"""
test_recommendation.py
======================
Automated tests for the whole project. Run:   python test_recommendation.py

Every check really runs; the final summary shows PASS / FAIL counts.
Exit code is 0 when everything passes, 1 otherwise.
"""

import subprocess
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

from data_preprocessing import BASE_DIR, load_raw_dataset, preprocess_dataset
from recommendation import ContentRecommender, TitleNotFoundError, load_or_build

RESULTS = []


def check(name, condition, detail=""):
    """Record and print one test result."""
    RESULTS.append(bool(condition))
    print(f"[{'PASS' if condition else 'FAIL'}] {name}" + (f"  -> {detail}" if detail else ""))


def ascii_safe(text):
    """Windows consoles can fail on accented characters; make printing safe."""
    return str(text).encode("ascii", "replace").decode("ascii")


# Real titles taken from the dataset (all verified to exist in the file)
TEST_TITLES = [
    "Ganglands", "Stranger Things", "Dick Johnson Is Dead", "Child's Play",
    "Naruto", "Bird Box", "The Great British Baking Show",
    "Unknown",                                   # regression test for the placeholder bug
    "Pokémon the Movie: I Choose You!",
]


def main():
    print("=" * 72)
    print("TEST 1 - Data preprocessing")
    print("=" * 72)
    raw = load_raw_dataset()
    data, report = preprocess_dataset(raw, return_report=True)
    check("Raw dataset loads", len(raw) > 0, f"{len(raw)} rows, columns={list(raw.columns)}")
    check("No exact duplicates remain", not data.drop(columns=["genres_list"]).duplicated().any())
    check("No duplicate title+type+year remain",
          not data.assign(t=data.title.str.lower()).duplicated(["t", "type", "release_year"]).any(),
          f"removed {report['same_title_type_year_duplicates_removed']} duplicates")
    check("Feature column has no NaN / empty values",
          data["content_features"].notna().all() and (data["content_features"] != "").all())
    check("Placeholder 'Not Given' no longer present in director/country",
          not (data["director"] == "Not Given").any() and not (data["country"] == "Not Given").any())
    check("Title 'Unknown' (a real film) was NOT deleted", (data["title"] == "Unknown").any())
    check("Raw dataset file is present (cleaning never overwrites it; the cleaned copy "
          "is saved separately as netflix_cleaned.csv)",
          (BASE_DIR / "dataset" / "netflix_titles.csv").exists())

    print("\n" + "=" * 72)
    print("TEST 2 - Model build, save and load")
    print("=" * 72)
    rec = load_or_build(force_rebuild=True)
    check("TF-IDF matrix has one row per title", rec.tfidf_matrix.shape[0] == len(rec.data),
          f"shape={rec.tfidf_matrix.shape}")
    row_norms = np.sqrt(rec.tfidf_matrix.multiply(rec.tfidf_matrix).sum(axis=1)).A1
    check("TF-IDF rows are unit length (so dot product = cosine)", np.allclose(row_norms, 1.0))
    reloaded = load_or_build()
    a = rec.recommend("Ganglands")["title"].tolist()
    b = reloaded.recommend("Ganglands")["title"].tolist()
    check("Saved model reloads and gives identical recommendations", a == b)
    check("Recommendations are repeatable (same input -> same output)",
          a == rec.recommend("Ganglands")["title"].tolist())

    print("\n" + "=" * 72)
    print("TEST 3 - Recommendations for 9 real titles")
    print("=" * 72)
    for name in TEST_TITLES:
        idx = rec.find_index(name)
        if idx is None:
            check(f"'{ascii_safe(name)}' exists in dataset", False)
            continue
        res = rec.recommend(name)
        sc = res["similarity_score"].to_numpy()
        selected_row = rec.data.loc[idx]
        ok = (len(res) == 10
              and not (res["show_id"] == selected_row["show_id"]).any()
              and not (res["title"] == selected_row["title"]).any()
              and res["title"].is_unique
              and np.all((sc >= 0) & (sc <= 1)) and np.all(np.isfinite(sc))
              and np.all(np.diff(sc) <= 1e-9))
        check(f"'{ascii_safe(name)}': 10 unique results, not itself, scores in [0,1], sorted", ok)
        print(f"        selected: {ascii_safe(selected_row['type'])}, {selected_row['release_year']}, "
              f"{ascii_safe(selected_row['listed_in'])}")
        for i, r in res.head(3).iterrows():
            print(f"        #{i + 1} {ascii_safe(r['title'])} ({r['type']}, {r['release_year']}) "
                  f"score={r['similarity_score']:.3f}")

    print("\n" + "=" * 72)
    print("TEST 4 - Lookup and error handling")
    print("=" * 72)
    check("Lookup is case-insensitive", rec.find_index("gANGLANDS") == rec.find_index("Ganglands"))
    check("Lookup ignores extra spaces", rec.find_index("  Ganglands  ") == rec.find_index("Ganglands"))
    check("App drop-down label works as a lookup key",
          rec.find_index("Ganglands  (TV Show, 2021)") == rec.find_index("Ganglands"))
    for bad in ["This Movie Does Not Exist 12345", "", "   ", None, 123]:
        try:
            rec.recommend(bad)
            check(f"Invalid name {bad!r} raises TitleNotFoundError", False)
        except TitleNotFoundError as err:
            check(f"Invalid name {bad!r} handled gracefully", True, f"message='{err}'")
        except Exception as err:   # any other exception type is a failure
            check(f"Invalid name {bad!r} handled gracefully", False, f"{type(err).__name__}: {err}")
    try:
        rec.recommend("Ganglandz")
    except TitleNotFoundError as err:
        check("Typo 'Ganglandz' suggests 'Ganglands'", "Ganglands" in err.suggestions,
              f"suggestions={err.suggestions}")

    print("\n" + "=" * 72)
    print("TEST 5 - Missing values must not crash anything")
    print("=" * 72)
    rng = np.random.default_rng(0)
    broken = raw.copy()
    for col in ["director", "country", "rating", "duration", "listed_in", "type", "release_year", "date_added"]:
        broken.loc[rng.choice(len(broken), 400, replace=False), col] = np.nan
    broken.loc[rng.choice(len(broken), 20, replace=False), "title"] = np.nan
    broken.loc[rng.choice(len(broken), 100, replace=False), "director"] = "Not Given"
    try:
        cleaned = preprocess_dataset(broken)
        model = ContentRecommender.build(cleaned)
        check("Preprocessing + model build survive heavy missing data", True,
              f"{len(raw)} -> {len(cleaned)} rows (rows without a title are dropped)")
        check("No NaN in cleaned display columns",
              cleaned[["director", "country", "rating", "duration", "listed_in", "type",
                       "release_year"]].notna().all().all())
        ok = True
        sample = rng.choice(len(cleaned), 100, replace=False)
        for q in sample:
            r = model.recommend_by_index(int(q))
            ok &= (len(r) == 10 and np.isfinite(r["similarity_score"]).all()
                   and r["similarity_score"].between(0, 1).all())
        check("100 random titles (many with missing values) all give valid recommendations", ok)
    except Exception as err:
        check("Pipeline survives missing values", False, f"{type(err).__name__}: {err}")

    print("\n" + "=" * 72)
    print("TEST 6 - Similarity scores across the whole catalogue (500 random titles)")
    print("=" * 72)
    ids = np.random.default_rng(1).choice(len(rec.data), 500, replace=False)
    all_ok, self_seen, lo, hi = True, False, 1.0, 0.0
    for q in ids:
        r = rec.recommend_by_index(int(q))
        s = r["similarity_score"].to_numpy()
        lo, hi = min(lo, s.min()), max(hi, s.max())
        all_ok &= bool(len(r) == 10 and np.all((s >= 0) & (s <= 1)))
        self_seen |= bool((r["show_id"] == rec.data.loc[q, "show_id"]).any())
    check("All scores valid (0..1) and 10 results each", all_ok, f"min={lo:.4f}, max={hi:.4f}")
    check("Selected title never recommended to itself", not self_seen)

    print("\n" + "=" * 72)
    print("TEST 7 - Streamlit application")
    print("=" * 72)
    try:
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=120).run()
        check("App script runs without exceptions", len(at.exception) == 0,
              ascii_safe([str(x.value) for x in at.exception]))
        at.selectbox[0].select("Ganglands  (TV Show, 2021)")
        at.button[0].click().run()
        grids = [m.value for m in at.markdown if 'class="grid"' in m.value]
        check("Clicking 'Recommend' renders 10 recommendation cards",
              len(at.exception) == 0 and bool(grids) and grids[0].count('<div class="card">') == 10)
        at.text_input[0].set_value("Ganglandz")
        at.button[0].click().run()
        check("Misspelt title shows an error message in the app (no crash)",
              len(at.exception) == 0 and len(at.error) == 1, ascii_safe([e.value for e in at.error]))
    except ImportError:
        check("Streamlit installed", False, "pip install streamlit")

    server = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(BASE_DIR / "app.py"),
         "--server.headless", "true", "--server.port", "8597"],
        cwd=str(BASE_DIR), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        status = None
        for _ in range(40):
            time.sleep(1)
            try:
                with urllib.request.urlopen("http://localhost:8597/_stcore/health", timeout=2) as resp:
                    status = resp.read().decode()
                    break
            except Exception:
                continue
        check("Real Streamlit server starts and health check answers 'ok'", status == "ok", f"health={status}")
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()

    print("\n" + "=" * 72)
    passed = sum(RESULTS)
    print(f"SUMMARY: {passed} passed, {len(RESULTS) - passed} failed, {len(RESULTS)} checks in total")
    print("=" * 72)
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
