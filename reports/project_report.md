# Project Report - Netflix Content Recommendation System

Machine Learning Internship, Task 1 - Auspify Technologies
Independent educational project. Not affiliated with Netflix; no Netflix logos or artwork are used.

All numbers in this report were produced by running the code in this repository
(`evaluation.py`, `test_recommendation.py`, `data_preprocessing.py`). Raw outputs are in
`reports/evaluation_results.json` and `reports/testing_results.txt`.

---

## 1. Problem statement
Given one Netflix movie or TV show, recommend the 10 most similar titles using only the
content attributes in the dataset (a content-based recommender).

## 2. Dataset inspection (actual file)
File used: `dataset/netflix_titles.csv` (your uploaded `Dataset.csv`, copied byte-for-byte; never modified).

| Item | Finding |
|---|---|
| Rows x columns | 8,790 x 10 |
| Columns | `show_id, type, title, director, country, date_added, release_year, rating, duration, listed_in` |
| Types | Movie 6,126 - TV Show 2,664 |
| Release years | 1925 to 2021 (median 2017) |
| Real NaN values | 0 in every column |
| Hidden missing values | Missing data is stored as the text **"Not Given"**: `director` 2,588 (29.4 %), `country` 287 |
| Exact duplicate rows | 0 |
| Same title + type + year | 7 duplicates (kept the first) |
| **Columns NOT present** | **`cast` and `description`** |

**Important:** the task brief mentions cast and descriptions, but this file has neither. They were
not invented. The model uses the attributes that really exist: type, genres (`listed_in`), director,
country, rating, duration and release year. If you later obtain the full Kaggle version of the file
(which includes `cast` and `description`), the system would need a small code extension to use them.

## 3. Preprocessing (`data_preprocessing.py`)
| Decision | Reason |
|---|---|
| Treat "Not Given" as missing | It is not a real director/country; otherwise all such titles would look "similar" |
| Missing values get no feature token and show as "Unknown" / "Not Rated" in the app | Avoids false similarity; app never shows NaN |
| Clean text (odd/extra spaces) | Consistent tokens |
| Remove 7 same title+type+year duplicates | Prevents the same title being recommended twice |
| Do NOT treat placeholder words as missing in `title` | A real film is called *Unknown* (2011) and must stay searchable |
| Build one text column `content_features` | TF-IDF needs one document per title |

Each attribute becomes a prefixed token (e.g. `genre_tv_horror`, `director_mike_flanagan`,
`country_united_states`, `rating_tv_14`, `audience_teen`, `length_medium_60_99`, `era_2010s`).
Prefixes stop different attributes colliding. Genres are repeated 3 times (weight 3) because
genre is the strongest signal of "similar content". Example for *Dick Johnson Is Dead*:

`type_movie genre_documentaries genre_documentaries genre_documentaries gw_documentaries director_kirsten_johnson country_united_states rating_pg_13 audience_teen length_medium_60_99 era_2020s`

Result: 8,790 rows in -> **8,783 rows out**, 5,191 distinct TF-IDF terms.

## 4. Feature extraction - TF-IDF
`TfidfVectorizer(token_pattern=r"\S+", lowercase=False, sublinear_tf=True, norm="l2")`

* **TF** (term frequency): how often a token appears in a title's text.
* **IDF** (inverse document frequency): rare tokens get a higher weight than common ones.
  Sharing the rare token `genre_anime_series` says more about similarity than sharing
  `type_movie`, which almost everything has.
* `sublinear_tf` dampens repeated tokens; `l2` makes each vector length 1.

Why it suits this project: our data is a bag of categorical tokens, rare tokens should count more,
and TF-IDF gives sparse vectors (small in memory) with no training labels needed.

## 5. Recommendation engine - cosine similarity (`recommendation.py`)
`cosine(A, B) = (A . B) / (|A| |B|)`. Because TF-IDF vectors are already length 1, this equals the dot product.
Scores are between 0 (nothing in common) and 1 (identical vectors).

* **Memory:** the full 8,783 x 8,783 matrix is never built. For one selected title only one row
  (1 x 8,783) is computed, so memory stays small and the app is fast.
* The selected title is excluded before ranking.
* **Ties:** many titles have identical metadata, so many scores tie. Ties are broken by closest release
  year, then row order, so results are always repeatable.
* **Bad input:** an unknown, empty, whitespace or non-text name raises `TitleNotFoundError`
  with fuzzy "did you mean" suggestions; the app shows a friendly message instead of crashing.
* The fitted model is saved to `models/tfidf_model.joblib` and reused only if the dataset file
  hash and settings have not changed.

## 6. Web application (`app.py`)
Streamlit app with a dark Netflix-inspired theme (original design, no logos): hero section, tabs
(Recommend / Dataset insights / How it works), searchable drop-down plus exact-title box,
Recommend button with spinner, 10 responsive cards (title, type, year, rating, duration, genres,
director, country, "why recommended", match bar), and clear error messages.
Descriptions are not shown because the dataset has none. Screenshots: `screenshots/`.

## 7. Visualizations (`visualizations.py`, real dataset values)
Saved in `reports/figures/`: Movies vs TV Shows, top 10 genres, release-year distribution,
rating (content type) distribution by type, similarity scores for an example title, and the
distribution of top-10 scores across the catalogue.

## 8. Evaluation
The dataset has no user ratings or relevance labels, so **accuracy / precision against ground truth
cannot be computed and no accuracy percentage is claimed.** The following label-free methods were used
(`evaluation.py`, fixed random seed, all results regenerated in this session).

### 8.1 Similarity score analysis (all 8,783 titles)
| Measure | Value |
|---|---|
| Scores always within 0 to 1 | Yes |
| Selected title recommended to itself | 0 times |
| Rank-1 score, mean / median | 0.800 / 0.794 |
| Rank-10 score, mean / median | 0.675 / 0.636 |
| Lowest rank-10 score anywhere | 0.219 |
| Lists where all 10 scores are identical | 198 (2.25 %) |
| Catalogue coverage (titles appearing in >= 1 top-10 list) | 7,532 of 8,783 (85.8 %) |

### 8.2 Consistency vs random (2,000 sampled titles)
| Measure | Model | Random picks |
|---|---|---|
| Same type (Movie/TV Show) as the selected title | 99.98 % | 57.7 % |
| Genre overlap (Jaccard) with the selected title | 0.919 | 0.092 |

This is **partly circular**: genres are inputs to the model, so high overlap is expected. It shows the
model behaves as designed, not that users would like the results.

### 8.3 Genre hold-out test (less circular)
For 2,000 titles, one genre was hidden from the query, and we checked whether recommendations still
contain that hidden genre (compared with random picks).

| Measure | Model | Random |
|---|---|---|
| Precision@10 | **0.313** | 0.146 |
| Lift over random | **2.14x** | 1.0x |
| Rare hidden genres (<2 % of titles): precision@10 | 0.061 | 0.013 (4.7x) |
| Medium genres (2-10 %) | 0.186 | 0.066 (2.8x) |
| Common genres (>10 %) | 0.484 | 0.248 (1.95x) |
| Hit-rate@10 (at least one hit in the 10) | 0.636 | 0.654 |

**Honest reading:** the model finds the hidden genre about twice as often as random picks, so the
non-genre signals (director, country, rating, length, era) carry some genuine information. However,
the hit-rate is **not better than random** for common genres: the model's 10 results are very similar to
each other (a hit tends to bring several hits, a miss brings none), whereas random lists spread their chances.

### 8.4 Example results (full tables in `reports/evaluation_examples.md`)
* *Ganglands* (French crime TV show) -> Crime Time, Lupin, Fatal Destiny, Smoking, Agent Raghav ... (all crime / international TV).
* *Stranger Things* -> Nightflyers, Helix, Chilling Adventures of Sabrina, Manifest, The OA, The Messengers, The Vampire Diaries, The 4400, Anjaan: Special Crimes Unit, The Umbrella Academy.
* *Naruto* -> Bleach, Hunter X Hunter (2011), The Seven Deadly Sins ... (anime series).
* *Bird Box* -> In the Shadow of the Moon, Anon, See You Yesterday ... (sci-fi/thriller films).

### 8.5 Relevance discussion
Recommendations are sensible when genre defines the content (anime, crime, horror). They are weaker
when the plot is what matters: two titles can share genres yet be unrelated stories, and a title with a
distinctive plot cannot be matched on plot at all because no description exists in the data.
Whether a person would find these useful would need user feedback (not available here).

## 9. Testing (actually executed: `python test_recommendation.py`)
**38 checks, 38 passed, 0 failed** (log: `reports/testing_results.txt`). Covered:

| Area | Result |
|---|---|
| Preprocessing: no duplicates, no empty feature text, "Not Given" removed, title "Unknown" kept | Pass |
| TF-IDF: one row per title, unit-length vectors, saved model reloads with identical output | Pass |
| 9 real titles (Ganglands, Stranger Things, Dick Johnson Is Dead, Child's Play, Naruto, Bird Box, The Great British Baking Show, Unknown, Pokémon the Movie: I Choose You!): 10 unique results, not itself, scores in 0-1, sorted | Pass |
| Case-insensitive/space-tolerant lookup; invalid names (nonexistent, empty, spaces, None, number) handled; typo "Ganglandz" suggests "Ganglands" | Pass |
| Heavy artificial missing data (copy of the dataset with values blanked): 8,790 -> 8,763 rows, no crash, 100 random titles still recommend | Pass |
| 500 random titles: scores valid, 10 results each, never itself (min 0.3185, max 1.0) | Pass |
| Streamlit: app runs without exceptions, Recommend shows 10 cards, misspelt title shows an error message, real server starts and health check = ok | Pass |

Not covered: tests were executed on Linux (Python 3.13); the code is written to be Windows-compatible
(pathlib, UTF-8) but was not run on Windows here.

## 10. Limitations
1. No `description` or `cast` in this file: similarity is based on metadata, not on story or actors.
2. Genre-dominated; Movies and TV Shows almost never mix (99.98 % same type).
3. About 20.5 % of titles share identical metadata with another title (score 1.0 means identical metadata, not identical content).
4. Low diversity within a list; no popularity, ratings or user history (no personalization).
5. Dataset quirks kept as provided: 29.4 % of directors unknown; some country values look wrong
   (e.g. *The Great British Baking Show: Holidays* is listed under Pakistan).
6. The dataset ends at 2021, so newer titles are absent.
7. No ground-truth labels, so no accuracy figure; evaluation is indirect.
8. Feature weights (e.g. genre x3) were chosen by judgement, not tuned against user feedback.

## 11. Possible future work
Add `description` and `cast` with TF-IDF text features if the full dataset is obtained; tune weights using
user feedback; add diversity re-ranking; combine with popularity or collaborative filtering if user data exists.

## 12. Viva quick answers
* **Why content-based?** No user data exists, only title attributes.
* **Why TF-IDF?** Rare shared attributes should count more than common ones.
* **Why cosine similarity?** It compares direction, not length, and is fast on sparse vectors.
* **Why not a full similarity matrix?** 8,783 x 8,783 floats is ~600 MB; one row per query is enough.
* **Why no accuracy %?** There are no relevance labels; claiming one would be invalid.
