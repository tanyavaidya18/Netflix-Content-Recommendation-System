"""
data_preprocessing.py
=====================
Loads the Netflix titles dataset, cleans it, and builds ONE text column
("content_features") that the TF-IDF model will turn into numbers.

IMPORTANT - what the real dataset contains
------------------------------------------
Columns (checked on the uploaded file, not assumed):
    show_id, type, title, director, country, date_added,
    release_year, rating, duration, listed_in

There is NO 'cast' column and NO 'description' column in this file, so the
recommender is built from: type, listed_in (genres), director, country,
rating, duration and release_year.

How to run this file on its own:
    python data_preprocessing.py
It prints a preprocessing summary and writes dataset/netflix_cleaned.csv.
The original dataset/netflix_titles.csv is NEVER modified.
"""

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Paths (relative to this file, so the project works on Windows/Mac/Linux)
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "netflix_titles.csv"
CLEANED_PATH = BASE_DIR / "dataset" / "netflix_cleaned.csv"

# Columns the code needs. If one is missing we stop with a clear message.
REQUIRED_COLUMNS = ["title", "type", "listed_in", "release_year"]
OPTIONAL_COLUMNS = ["show_id", "director", "country", "date_added", "rating", "duration"]

# Values that really mean "missing" (the dataset uses 'Not Given').
PLACEHOLDER_VALUES = {"", "not given", "unknown", "n/a", "na", "nan", "none", "null", "-"}

# --------------------------------------------------------------------------
# How much each kind of information counts in the TF-IDF text.
# A weight of 3 simply writes that token 3 times in the text.
# Genres matter most for "similar content", so they get the highest weight.
# --------------------------------------------------------------------------
FEATURE_WEIGHTS = {
    "type": 1,
    "genre": 3,        # full genre label, e.g. genre_tv_horror
    "genre_word": 1,   # single words of a genre, e.g. horror, dramas
    "director": 1,
    "country": 1,
    "rating": 1,       # exact rating, e.g. rating_tv_ma
    "audience": 1,     # grouped rating: kids / family / teen / adult
    "length": 1,       # movie length or number of seasons bucket
    "era": 1,          # decade of release, e.g. era_2010s
}

# Words that appear in many genre names and carry no meaning on their own.
GENRE_STOP_WORDS = {"tv", "movies", "movie", "shows", "show", "and", "series"}

# Rating -> audience group (used to compare kids content with kids content, etc.)
AUDIENCE_GROUPS = {
    "TV-Y": "kids", "TV-Y7": "kids", "TV-Y7-FV": "kids", "TV-G": "kids", "G": "kids",
    "TV-PG": "family", "PG": "family",
    "TV-14": "teen", "PG-13": "teen",
    "TV-MA": "adult", "R": "adult", "NC-17": "adult",
    "NR": "unrated", "UR": "unrated",
}


# ==========================================================================
# 1. Loading
# ==========================================================================
def load_raw_dataset(path=DATASET_PATH) -> pd.DataFrame:
    """Read the real CSV file. Raises a clear error if it is missing/invalid."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {path}\n"
            "Place the Netflix CSV file at dataset/netflix_titles.csv"
        )
    df = pd.read_csv(path, encoding="utf-8")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"The dataset is missing required column(s): {missing}. "
            f"Columns found: {list(df.columns)}"
        )
    return df


# ==========================================================================
# 2. Small text helpers
# ==========================================================================
def clean_text(value) -> str:
    """Tidy one text value: handle NaN, fix odd spaces, remove extra spaces."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).replace("\xa0", " ")        # non-breaking space -> normal space
    return re.sub(r"\s+", " ", text).strip()


def is_missing(value) -> bool:
    """True for NaN/None and for placeholder strings such as 'Not Given'."""
    return clean_text(value).lower() in PLACEHOLDER_VALUES


def slugify(text: str) -> str:
    """'Raul Campos' / 'TV Sci-Fi & Fantasy' -> 'raul_campos' / 'tv_sci_fi_and_fantasy'."""
    text = unicodedata.normalize("NFKD", clean_text(text))
    text = text.encode("ascii", "ignore").decode("ascii").lower()  # remove accents
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def split_list(value) -> list:
    """'Dramas, Comedies' -> ['Dramas', 'Comedies'] (missing -> [])."""
    if is_missing(value):
        return []
    return [clean_text(p) for p in str(value).split(",") if clean_text(p)
            and not is_missing(p)]


def length_bucket(duration, content_type) -> str:
    """Turn '90 min' / '3 Seasons' into a small category such as 'movie_medium'."""
    text = clean_text(duration)
    match = re.search(r"\d+", text)
    if not match:
        return ""
    number = int(match.group())
    if "season" in text.lower():
        if number == 1:
            return "show_1_season"
        return "show_2_3_seasons" if number <= 3 else "show_4plus_seasons"
    # otherwise assume minutes
    if number < 60:
        return "short_under_60"
    if number < 100:
        return "medium_60_99"
    if number < 140:
        return "long_100_139"
    return "very_long_140plus"


# ==========================================================================
# 3. Build the combined feature text for ONE title
# ==========================================================================
def build_content_features(type_="", genres=None, director="", country="",
                           rating="", duration="", release_year=None,
                           weights=FEATURE_WEIGHTS) -> str:
    """
    Combine the attributes of one title into one string of tokens.

    Example output (shortened):
        'type_tv_show genre_tv_horror genre_tv_horror genre_tv_horror horror
         country_united_states director_mike_flanagan audience_adult era_2020s'

    Each token has a prefix (genre_, country_ ...) so a director called
    'Hajime' can never be confused with a genre called 'Hajime'.
    """
    tokens = []

    def add(token, weight):
        if token:
            tokens.extend([token] * weight)

    # type
    add(f"type_{slugify(type_)}" if not is_missing(type_) else "", weights["type"])

    # genres: the full label AND its individual meaningful words
    for genre in (genres or []):
        slug = slugify(genre)
        add(f"genre_{slug}", weights["genre"])
        for word in slug.split("_"):
            if word and word not in GENRE_STOP_WORDS:
                add(f"gw_{word}", weights["genre_word"])

    # director(s) - one token per person
    for person in split_list(director):
        add(f"director_{slugify(person)}", weights["director"])

    # country (the dataset has one country per row)
    for place in split_list(country):
        add(f"country_{slugify(place)}", weights["country"])

    # rating + audience group
    rating_text = clean_text(rating)
    if not is_missing(rating_text):
        add(f"rating_{slugify(rating_text)}", weights["rating"])
        group = AUDIENCE_GROUPS.get(rating_text.upper())
        add(f"audience_{group}" if group else "", weights["audience"])

    # length bucket
    bucket = length_bucket(duration, type_)
    add(f"length_{bucket}" if bucket else "", weights["length"])

    # decade of release
    try:
        year = int(release_year)
        add(f"era_{(year // 10) * 10}s", weights["era"])
    except (TypeError, ValueError):
        pass

    return " ".join(tokens)


# ==========================================================================
# 4. Full preprocessing pipeline
# ==========================================================================
def preprocess_dataset(df: pd.DataFrame, return_report: bool = False):
    """
    Clean the raw dataframe and add the 'content_features' column.

    Decisions (also explained in README / report):
      * Text columns are cleaned (extra/odd spaces removed).
      * Placeholders such as 'Not Given' are treated as MISSING values.
      * Rows without a title are dropped (cannot be recommended/searched).
      * Missing director/country  -> 'Unknown' for display; no feature token.
      * Missing rating           -> 'Not Rated'; missing duration -> 'Unknown'.
      * Missing genres           -> 'Unknown' for display; no genre tokens.
      * Missing release_year     -> median year of the dataset.
      * Missing type             -> inferred from duration ('Season' => TV Show).
      * Exact duplicate rows removed, then duplicates of the same
        title + type + release_year removed (keeping the first one).
    """
    report = {"rows_in": int(len(df))}
    data = df.copy()

    # --- clean all text columns -------------------------------------------
    text_cols = [c for c in data.columns if c != "release_year"]
    for col in text_cols:
        data[col] = data[col].map(clean_text)

    # --- treat placeholders as missing ------------------------------------
    placeholders_found = {}
    for col in ["director", "country", "rating", "duration", "listed_in", "date_added"]:
        if col in data.columns:
            mask = data[col].map(is_missing)
            placeholders_found[col] = int(mask.sum())
            data.loc[mask, col] = ""
    report["missing_or_placeholder_values"] = placeholders_found

    # make sure optional columns exist so the rest of the code never crashes
    for col in OPTIONAL_COLUMNS:
        if col not in data.columns:
            data[col] = ""

    # --- rows without a title cannot be used ------------------------------
    # NOTE: only a truly empty title counts as missing. Placeholder words must
    # NOT be applied to titles, because real titles such as the 2011 film
    # "Unknown" would be deleted by mistake.
    no_title = data["title"] == ""
    report["dropped_no_title"] = int(no_title.sum())
    data = data.loc[~no_title].copy()

    # --- release year ------------------------------------------------------
    data["release_year"] = pd.to_numeric(data["release_year"], errors="coerce")
    median_year = int(data["release_year"].median()) if data["release_year"].notna().any() else 2000
    report["release_year_filled"] = int(data["release_year"].isna().sum())
    data["release_year"] = data["release_year"].fillna(median_year).astype(int)

    # --- type: infer from duration when missing ---------------------------
    missing_type = data["type"].map(is_missing)
    inferred = np.where(data["duration"].str.contains("season", case=False), "TV Show", "Movie")
    data.loc[missing_type, "type"] = np.where(
        data.loc[missing_type, "duration"] == "", "Unknown", inferred[missing_type.values]
    )

    # --- remove duplicates -------------------------------------------------
    before = len(data)
    data = data.drop_duplicates()
    report["exact_duplicates_removed"] = int(before - len(data))

    before = len(data)
    key = pd.DataFrame({
        "t": data["title"].str.lower(), "ty": data["type"], "y": data["release_year"]
    })
    data = data.loc[~key.duplicated(keep="first").values].copy()
    report["same_title_type_year_duplicates_removed"] = int(before - len(data))

    # --- build the feature text (BEFORE we fill display placeholders) ------
    data["content_features"] = [
        build_content_features(r.type, split_list(r.listed_in), r.director, r.country,
                               r.rating, r.duration, r.release_year)
        for r in data.itertuples(index=False)
    ]

    # --- friendly values for display --------------------------------------
    for col, fill in [("director", "Unknown"), ("country", "Unknown"),
                      ("rating", "Not Rated"), ("duration", "Unknown"),
                      ("listed_in", "Unknown")]:
        data[col] = data[col].replace("", fill)

    data["genres_list"] = data["listed_in"].map(
        lambda s: [] if s == "Unknown" else split_list(s))

    # a unique, searchable label used by the web app drop-down
    data["display_label"] = (data["title"] + "  (" + data["type"] + ", "
                             + data["release_year"].astype(str) + ")")

    data = data.reset_index(drop=True)
    report["rows_out"] = int(len(data))
    report["rows_without_any_feature_token"] = int((data["content_features"] == "").sum())

    return (data, report) if return_report else data


def load_and_preprocess(path=DATASET_PATH, return_report: bool = False):
    """Convenience: load the CSV and preprocess it in one call."""
    return preprocess_dataset(load_raw_dataset(path), return_report=return_report)


# ==========================================================================
# 5. Run as a script: inspection + preprocessing summary
# ==========================================================================
if __name__ == "__main__":
    raw = load_raw_dataset()
    print("=" * 70)
    print("RAW DATASET INSPECTION:", DATASET_PATH.name)
    print("=" * 70)
    print("Shape (rows, columns):", raw.shape)
    print("\nColumn names and data types:")
    print(raw.dtypes.to_string())
    print("\nMissing values (real NaN):")
    print(raw.isna().sum().to_string())
    print("\n'Not Given' placeholder counts:")
    print({c: int((raw[c].astype(str).str.strip() == "Not Given").sum())
           for c in raw.columns if (raw[c].astype(str).str.strip() == "Not Given").any()})
    print("\nExact duplicate rows:", int(raw.duplicated().sum()))
    print("\nFirst 5 records:")
    print(raw.head().to_string())

    cleaned, rep = load_and_preprocess(return_report=True)
    print("\n" + "=" * 70)
    print("PREPROCESSING REPORT")
    print("=" * 70)
    for k, v in rep.items():
        print(f"{k}: {v}")
    print("\nExample content_features text for the first title:")
    print(cleaned.loc[0, "title"], "->", cleaned.loc[0, "content_features"])

    cleaned.drop(columns=["genres_list"]).to_csv(CLEANED_PATH, index=False, encoding="utf-8")
    print(f"\nCleaned copy saved to: {CLEANED_PATH.relative_to(BASE_DIR)}")
