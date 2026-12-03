# 🎬 Netflix Content Recommendation System

A **content-based recommendation system** that suggests the 10 most similar Netflix movies and TV shows for any title, using **TF-IDF** vectors and **cosine similarity**, with a Streamlit web interface.

> Machine Learning Internship project (Task 1) - Auspify Technologies.
> This is an independent educational project. It is **not** affiliated with, endorsed by, or an official product of Netflix, and uses no Netflix logos or artwork.

![Recommendations](screenshots/02_recommendations_stranger_things.png)

---

## Table of contents
1. [Project overview](#1-project-overview)
2. [Objectives](#2-objectives)
3. [Dataset](#3-dataset)
4. [Technologies used](#4-technologies-used)
5. [How the algorithm works](#5-how-the-algorithm-works)
6. [Project structure](#6-project-structure)
7. [Installation](#7-installation)
8. [How to run](#8-how-to-run)
9. [Screenshots](#9-screenshots)
10. [Results](#10-results)
11. [Limitations](#11-limitations)

---

## 1. Project overview
Given a title chosen by the user, the system finds other titles with a similar **content profile** (genres, director, country, rating, length, era) and ranks them by similarity. No user data is needed: this is *content-based filtering*.

## 2. Objectives
- Clean and prepare the real Netflix titles dataset.
- Convert each title's attributes into numerical vectors with TF-IDF.
- Compute cosine similarity and recommend the top 10 similar titles (never the selected title itself).
- Handle unknown or misspelt titles and missing data without crashing.
- Provide a clean, responsive web app and an honest evaluation.

## 3. Dataset
| Item | Details |
|---|---|
| File | `dataset/netflix_titles.csv` (unmodified copy of the file provided for the task) |
| Size | 8,790 rows x 10 columns (8,783 titles after cleaning) |
| Columns | `show_id, type, title, director, country, date_added, release_year, rating, duration, listed_in` |
| Content | 6,121 Movies and 2,662 TV Shows (after cleaning); release years 1925-2021; 42 distinct genres; 14 rating labels |
| Source | The structure matches the public *"Netflix Movies and TV Shows"* dataset on Kaggle (https://www.kaggle.com/datasets/shivamb/netflix-shows), but **this file is a variant**: it has no `cast` or `description` columns and uses `Not Given` as a placeholder. |

**Findings from inspecting the real file**
- No literal NaN values, but **`Not Given` stands for a missing value** in `director` (2,588 rows, 29.4 %) and `country` (287 rows, 3.3 %).
- No exact duplicate rows, but **7 duplicate records** (same title, type and year; different capitalisation, a hidden trailing space, or a repeated `show_id`).
- **No `description` and no `cast` column**, so these cannot be used. The brief mentioned them, but they are not in this file. Features come from the columns that do exist.

`python data_preprocessing.py` prints this inspection again and saves a cleaned copy to `dataset/netflix_cleaned.csv`. The original CSV is never changed.

## 4. Technologies used
Python · Pandas · NumPy · Scikit-learn (`TfidfVectorizer`, `cosine_similarity`) · Streamlit · Matplotlib · Seaborn · Joblib

## 5. How the algorithm works
```
CSV -> clean -> one text per title -> TF-IDF vectors -> cosine similarity -> top 10
```

**Step 1 - Preprocessing (`data_preprocessing.py`).** Text is cleaned, `Not Given` is treated as missing, duplicates are removed, and a single column `content_features` is built from: type, genres (`listed_in`), director, country, rating (and a kids/family/teen/adult group), length bucket (minutes or seasons) and release decade. Every token has a prefix (`genre_`, `country_`, ...) so different fields never get mixed up. Genres are written 3 times in the text so they count more than other fields.

Example for *Dick Johnson Is Dead*:
`type_movie genre_documentaries genre_documentaries genre_documentaries gw_documentaries director_kirsten_johnson country_united_states rating_pg_13 audience_teen length_medium_60_99 era_2020s`

### TF-IDF explained
**TF-IDF = Term Frequency x Inverse Document Frequency.** It gives every token a weight:
- **TF** - how often the token appears in this title's text.
- **IDF** - how *rare* the token is across all titles. Rare tokens get a high weight; tokens present everywhere get a low weight.

Why it suits this project: a shared niche token (e.g. the genre *Anime Features*, or a specific director) says much more about similarity than a very common one (e.g. *International Movies*, found in about 31 % of titles). TF-IDF captures this automatically, produces **sparse** vectors (only about 11.6 non-zero values per title, 5,191 possible terms), and is fast, simple and easy to explain. Vectors are L2-normalised, so a dot product equals cosine similarity.

### Cosine similarity explained
Cosine similarity measures the **angle** between two vectors:

```
cos(A, B) = (A . B) / (|A| x |B|)        range 0 (nothing in common) .. 1 (identical)
```

For the selected title we compute one row of 8,783 similarities, sort it, skip the title itself, and return the top 10. We **never build the full 8,783 x 8,783 matrix**, so memory stays small. Many titles have identical feature vectors, so ties are common; ties are broken by the release year closest to the selected title, which keeps results repeatable.

## 6. Project structure
```
Netflix_Content_Recommendation/
├── app.py                    # Streamlit web application
├── recommendation.py         # TF-IDF model + cosine-similarity recommender
├── data_preprocessing.py     # loading, cleaning, feature-text building
├── visualizations.py         # all charts (used by app and as a script)
├── evaluation.py             # model evaluation -> reports/evaluation_results.json
├── test_recommendation.py    # automated tests (38 checks)
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/config.toml    # dark theme
├── dataset/
│   ├── netflix_titles.csv    # original data (unchanged)
│   └── netflix_cleaned.csv   # output of preprocessing
├── models/                   # saved TF-IDF model (created on first run)
├── screenshots/              # real screenshots of the app
└── reports/
    ├── project_report.md     # full written report
    ├── testing_results.txt   # real output of test_recommendation.py
    ├── evaluation_results.json
    ├── evaluation_examples.md
    └── figures/              # PNG charts
```

## 7. Installation
Requires Python 3.9 or newer (developed and tested with Python 3.13).

**Windows (Command Prompt or PowerShell)**
```bat
cd Netflix_Content_Recommendation
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
(PowerShell may need `Set-ExecutionPolicy -Scope Process RemoteSigned` before activating the venv.)

**macOS / Linux**
```bash
cd Netflix_Content_Recommendation
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 8. How to run
```bash
streamlit run app.py
```
Open http://localhost:8501 (it opens automatically). The first start builds and saves the model in about 2 seconds; later starts load it from `models/`.

Other commands:
```bash
python data_preprocessing.py     # dataset inspection + cleaning summary
python recommendation.py         # quick console demo
python visualizations.py         # regenerate charts in reports/figures/
python evaluation.py             # evaluation (about 1 minute)
python test_recommendation.py    # run all tests
```
If Streamlit asks for an e-mail on first launch, just press Enter.

## 9. Screenshots
| Home page | Dataset insights |
|---|---|
| ![Home](screenshots/01_home_page.png) | ![Insights](screenshots/03_dataset_insights.png) |

| Mobile view (responsive layout) | Similarity chart |
|---|---|
| ![Mobile](screenshots/04_mobile_view.png) | ![Scores](reports/figures/05_similarity_scores_example.png) |

## 10. Results
There are no user ratings and no ground-truth labels in this dataset, so **no accuracy percentage is claimed**. Instead (details in `reports/project_report.md`):

| Check | Result |
|---|---|
| Titles tested for score validity | all 8,783 titles: scores always within 0-1; the selected title was never recommended to itself |
| Rank-1 score (mean / median) | 0.800 / 0.794 |
| Rank-10 score (mean / median) | 0.675 / 0.636 |
| Genre hold-out test (2,000 queries): precision@10 | **0.313 vs 0.146 for random** (2.1x better) |
| ...for rare genres (<2 % of titles) | 0.061 vs 0.013 random (4.7x) |
| Catalogue coverage | 7,532 of 8,783 titles (85.8 %) appear in at least one top-10 list |
| Automated tests | 38 / 38 passed (`reports/testing_results.txt`) |

Example - *Stranger Things* -> Nightflyers, Helix, Chilling Adventures of Sabrina, Manifest, The OA, The Messengers, The Vampire Diaries, The 4400, Anjaan: Special Crimes Unit, The Umbrella Academy.

## 11. Limitations
- **No plot information:** the dataset has no `description` or `cast`, so "similar" means *similar metadata*, not similar story.
- **Genre-driven:** results are dominated by shared genre labels. Movies and TV shows rarely mix (99.98 % of recommendations have the same type as the selected title).
- **Ties / "perfect" scores:** about 20.5 % of titles have another title with identical metadata, giving a score of 1.0. That means identical metadata, not identical content.
- **Lower diversity:** the 10 results are often very alike, so for common genres the hold-out hit-rate is not better than random.
- **No personalisation or popularity:** it uses no user history, ratings or popularity.
- **Dataset quirks:** about 29 % of directors are unknown; some records look inconsistent (e.g. *The Great British Baking Show: Holidays* is labelled as Pakistan). The data was kept as provided.
- **Platform:** tests were executed on Linux. The code uses `pathlib`, UTF-8 and no OS-specific calls, so it is designed to run on Windows, but it was not executed on Windows here.
