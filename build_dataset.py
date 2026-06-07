

import argparse
import ast
import os
import time
from pathlib import Path

import pandas as pd
import numpy as np
import requests
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR    = Path("data")
ML1M_DIR    = DATA_DIR / "ml1m"
KAGGLE_DIR  = DATA_DIR / "kaggle"
POSTER_DIR  = DATA_DIR / "posters"
OUT_CSV     = DATA_DIR / "mmimdb_dataset.csv"

# ML-1M files (DAT format, :: separator)
ML_RATINGS  = ML1M_DIR / "ratings.dat"
ML_MOVIES   = ML1M_DIR / "movies.dat"
ML_USERS    = ML1M_DIR / "users.dat"

# Kaggle files (for plot text + TMDB poster URLs)
KAGGLE_META  = KAGGLE_DIR / "movies_metadata.csv"
KAGGLE_LINKS = KAGGLE_DIR / "links_small.csv"    # movieId -> imdbId -> tmdbId

TMDB_IMG_BASE = "https://image.tmdb.org/t/p/w185"

GENRE_MAP = {
    "Action": 0, "Adventure": 1, "Animation": 2, "Comedy": 3,
    "Crime":  4, "Drama":     5, "Horror":    6, "Romance": 7,
    "Science Fiction": 8, "Sci-Fi": 8, "Thriller": 9,
}

ML_GENRE_MAP = {
    "Action": "Action", "Adventure": "Adventure", "Animation": "Animation",
    "Children's": "Animation", "Comedy": "Comedy", "Crime": "Crime",
    "Documentary": "Drama", "Drama": "Drama", "Fantasy": "Adventure",
    "Film-Noir": "Thriller", "Horror": "Horror", "Musical": "Comedy",
    "Mystery": "Thriller", "Romance": "Romance", "Sci-Fi": "Sci-Fi",
    "Thriller": "Thriller", "War": "Drama", "Western": "Action",
}


# ── Step 1: Check files ───────────────────────────────────────────────────────
def step1_check_files():
    print("\n[Step 1] Checking input files")
    ml_missing = []
    for f in [ML_RATINGS, ML_MOVIES, ML_USERS]:
        if not f.exists():
            ml_missing.append(str(f))

    if ml_missing:
        print("\n  MovieLens 1M files missing:")
        for m in ml_missing:
            print(f"    ✗  {m}")
        print("""
  How to get MovieLens 1M:
    1. Go to: https://grouplens.org/datasets/movielens/1m/
    2. Click Download ml-1m.zip (FREE, no account needed)
    3. Unzip it → you get folder called ml-1m/
    4. Create folder:  data/ml1m/
    5. Copy these 3 files into data/ml1m/:
         ratings.dat
         movies.dat
         users.dat
    6. Run this script again
        """)
        raise SystemExit(1)

    kaggle_ok = KAGGLE_META.exists() and KAGGLE_LINKS.exists()
    if not kaggle_ok:
        print("\n  WARNING: Kaggle files missing — plot text will use ML genre names only")
        print("  For full plot text, copy movies_metadata.csv and links_small.csv to data/kaggle/")

    print("  ✓ ratings.dat found")
    print("  ✓ movies.dat  found")
    print("  ✓ users.dat   found")
    if kaggle_ok:
        print("  ✓ Kaggle metadata found (real plot text will be used)")
    return kaggle_ok


# ── Step 2: Load MovieLens 1M ─────────────────────────────────────────────────
def step2_load_ml1m():
    print("\n[Step 2] Loading MovieLens 1M")

    # ratings.dat: UserID::MovieID::Rating::Timestamp
    ratings = pd.read_csv(
        ML_RATINGS, sep="::", engine="python",
        names=["userId", "movieId", "rating", "timestamp"],
        dtype={"userId": int, "movieId": int, "rating": float, "timestamp": int},
    )
    print(f"  Ratings: {len(ratings):,} | "
          f"Users: {ratings['userId'].nunique():,} | "
          f"Movies: {ratings['movieId'].nunique():,}")
    print(f"  Rating distribution (1-5 stars):")
    for r, cnt in ratings["rating"].value_counts().sort_index().items():
        print(f"    {r:.1f}★  {cnt:,}  ({cnt/len(ratings)*100:.1f}%)")

    # movies.dat: MovieID::Title::Genres
    movies_ml = pd.read_csv(
        ML_MOVIES, sep="::", engine="python",
        names=["movieId", "title", "genres"],
        encoding="latin-1",
    )
    # Parse first genre from pipe-separated list
    movies_ml["genre_raw"] = movies_ml["genres"].str.split("|").str[0]
    movies_ml["genre"]     = movies_ml["genre_raw"].map(ML_GENRE_MAP).fillna("Drama")
    movies_ml["genre_id"]  = movies_ml["genre"].map(GENRE_MAP).fillna(5).astype(int)

    # users.dat: UserID::Gender::Age::Occupation::Zip
    users = pd.read_csv(
        ML_USERS, sep="::", engine="python",
        names=["userId", "gender", "age", "occupation", "zip"],
        encoding="latin-1",
    )

    # Merge ratings with movie genres
    merged = ratings.merge(
        movies_ml[["movieId", "title", "genre", "genre_id"]],
        on="movieId", how="inner"
    )
    print(f"\n  After merge with movies: {len(merged):,} rows")
    return merged, users, movies_ml


# ── Step 3: Load Kaggle metadata for plot text ────────────────────────────────
def step3_load_kaggle_text(movies_ml):
    """
    Load plot text and TMDB poster paths from Kaggle movies_metadata.csv.
    Join is done via imdb_id which is shared between Kaggle and ML-1M.
    ML-1M movies have titles like 'Toy Story (1995)' — we extract the year
    as a secondary join key when imdb_id is not available.
    """
    print("\n[Step 3] Loading Kaggle plot text and poster paths")

    if not KAGGLE_META.exists() or not KAGGLE_LINKS.exists():
        print("  Kaggle files not found — using ML-1M title as text fallback")
        movies_ml["text"]             = movies_ml["title"].fillna("Movie")
        movies_ml["tmdb_poster_path"] = ""
        movies_ml["tmdb_id"]          = None
        return movies_ml

    # Load Kaggle metadata
    meta = pd.read_csv(KAGGLE_META, low_memory=False)
    meta = meta[pd.to_numeric(meta["id"], errors="coerce").notna()].copy()
    meta["tmdb_id"]           = pd.to_numeric(meta["id"], errors="coerce").astype("Int64")
    meta["text"]              = meta["overview"].fillna("").astype(str)
    meta.loc[meta["text"].str.strip() == "", "text"] = ""
    meta["tmdb_poster_path"]  = meta["poster_path"].fillna("").astype(str)
    meta.loc[meta["tmdb_poster_path"] == "nan", "tmdb_poster_path"] = ""

    # Extract imdb_id for joining
    meta["imdb_id_clean"] = meta["imdb_id"].fillna("").astype(str).str.strip()

    # Load links: movieId (ML) → tmdbId
    links = pd.read_csv(KAGGLE_LINKS,
                        dtype={"movieId": int, "tmdbId": "Int64"})
    links = links.dropna(subset=["tmdbId"])
    links["tmdbId"] = links["tmdbId"].astype(int)

    # Join: ML movieId → tmdbId → Kaggle metadata
    ml_with_tmdb = movies_ml.merge(links[["movieId", "tmdbId"]], on="movieId", how="left")
    meta_slim = meta[["tmdb_id", "text", "tmdb_poster_path", "imdb_id_clean"]].copy()
    result = ml_with_tmdb.merge(
        meta_slim, left_on="tmdbId", right_on="tmdb_id", how="left"
    )

    # Fill missing text with movie title (graceful fallback)
    result["text"] = result["text"].fillna("")
    result.loc[result["text"] == "", "text"] = result["title"].fillna("Movie")
    result["tmdb_poster_path"] = result["tmdb_poster_path"].fillna("")

    text_coverage = (result["text"].str.len() > 20).mean()
    poster_coverage = (result["tmdb_poster_path"] != "").mean()
    print(f"  Plot text coverage : {text_coverage:.1%} of movies")
    print(f"  Poster URL coverage: {poster_coverage:.1%} of movies")
    print(f"  Joined {len(result):,} movies")
    return result


# ── Step 4: Download posters ──────────────────────────────────────────────────
def step4_download_posters(movies_with_meta):
    print("\n[Step 4] Downloading posters from image.tmdb.org")
    POSTER_DIR.mkdir(parents=True, exist_ok=True)

    poster_map = {}
    has_poster = movies_with_meta[
        movies_with_meta["tmdb_poster_path"].fillna("") != ""
    ].copy()
    print(f"  {len(has_poster):,} movies have poster URLs")

    for _, row in tqdm(has_poster.iterrows(),
                       total=len(has_poster), desc="  Posters"):
        tmdb_id     = row.get("tmdb_id") or row.get("tmdbId")
        poster_path = str(row.get("tmdb_poster_path", ""))
        if not poster_path or poster_path == "nan" or pd.isna(tmdb_id):
            continue
        tmdb_id = int(tmdb_id)
        dest = POSTER_DIR / f"{tmdb_id}.jpg"
        if dest.exists():
            poster_map[tmdb_id] = str(dest)
            continue
        url = f"{TMDB_IMG_BASE}{poster_path}"
        try:
            r = requests.get(url, timeout=15)
            if r.status_code == 200 and len(r.content) > 500:
                dest.write_bytes(r.content)
                poster_map[tmdb_id] = str(dest)
        except requests.RequestException:
            pass
        time.sleep(0.02)

    print(f"  {len(poster_map):,} posters saved → {POSTER_DIR}/")
    return poster_map


# ── Step 5: Join, balance, save ───────────────────────────────────────────────
def step5_build_and_save(ratings, movies_with_meta, poster_map):
    print("\n[Step 5] Building final balanced dataset")

    # Build a clean metadata table — drop duplicates on movieId
    meta_cols = ["movieId"]
    for col in ["genre", "genre_id", "text", "tmdb_poster_path", "tmdb_id"]:
        if col in movies_with_meta.columns:
            meta_cols.append(col)
    meta_slim = movies_with_meta[meta_cols].drop_duplicates(subset=["movieId"])

    # ratings may already have genre/genre_id from Step 2 merge
    # Drop them to avoid _x/_y duplicate columns after join
    ratings_clean = ratings.copy()
    for col in ["genre", "genre_id"]:
        if col in ratings_clean.columns:
            ratings_clean = ratings_clean.drop(columns=[col])

    merged = ratings_clean.merge(meta_slim, on="movieId", how="inner")

    # Restore genre columns if missing after join
    if "genre" not in merged.columns:
        merged["genre"]    = "Drama"
        merged["genre_id"] = 5
    if "genre_id" not in merged.columns:
        merged["genre_id"] = merged["genre"].map(GENRE_MAP).fillna(5).astype(int)

    # Ensure text column exists
    if "text" not in merged.columns:
        merged["text"] = "Movie"

    print(f"  After join: {len(merged):,} rows")
    print(f"  Columns   : {merged.columns.tolist()}")

    # Binary label: 1 = liked (4-5 stars), 0 = not liked (1-3 stars)
    merged["label"]        = (merged["rating"] >= 4).astype(int)
    merged["rating_int"]   = merged["rating"].astype(int)
    merged["rating_score"] = merged["rating"] / 5.0

    # Add poster local path
    def get_poster(row):
        tid = row.get("tmdb_id")
        if pd.isna(tid):
            return ""
        return poster_map.get(int(tid), "")
    merged["poster_path"] = merged.apply(get_poster, axis=1)

    pos = (merged["label"] == 1).sum()
    neg = (merged["label"] == 0).sum()
    print(f"\n  Before balancing:")
    print(f"    Positive (4-5★): {pos:,}  ({pos/len(merged)*100:.1f}%)")
    print(f"    Negative (1-3★): {neg:,}  ({neg/len(merged)*100:.1f}%)")

    # ── SMART BALANCE ─────────────────────────────────────────────────────────
    # Keep ALL negatives (rare signal) + sample equal positives
    # This preserves more data than strict 50/50 while staying balanced
    pos_rows = merged[merged["label"] == 1]
    neg_rows = merged[merged["label"] == 0]
    n_each   = min(len(pos_rows), len(neg_rows))

    balanced = pd.concat([
        pos_rows.sample(n=n_each, random_state=42),
        neg_rows.sample(n=n_each, random_state=42),
    ]).sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"\n  After balancing:")
    print(f"    Total rows : {len(balanced):,}")
    print(f"    Positive   : {(balanced['label']==1).sum():,}  "
          f"({balanced['label'].mean()*100:.1f}%)")

    # Re-index user/item IDs to contiguous 0-based
    uid_map   = {v: k for k, v in enumerate(sorted(balanced["userId"].unique()))}
    iid_map   = {v: k for k, v in enumerate(sorted(balanced["movieId"].unique()))}
    balanced["user_id"] = balanced["userId"].map(uid_map)
    balanced["item_id"] = balanced["movieId"].map(iid_map)

    num_users = balanced["user_id"].max() + 1
    num_items = balanced["item_id"].max() + 1

    # Select and save final columns
    final = balanced[[
        "user_id", "item_id", "genre", "genre_id",
        "rating", "rating_score", "label", "text", "poster_path"
    ]]
    final.to_csv(OUT_CSV, index=False)

    print(f"\n  ✓ Saved → {OUT_CSV}")
    print(f"    Rows         : {len(final):,}")
    print(f"    Positive rate: {final['label'].mean():.1%}  ✓ balanced")
    print(f"    Has text     : {(final['text'].str.len() > 20).mean():.1%}")
    print(f"    Has poster   : {(final['poster_path'] != '').mean():.1%}")
    print(f"""
  ── IMPORTANT — Update configs/config.py with these values ─────
    NUM_USERS = {num_users}
    NUM_ITEMS = {num_items}
  ───────────────────────────────────────────────────────────────
    """)


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Build mmimdb_dataset.csv from MovieLens 1M + Kaggle Movies")
    parser.add_argument("--no-posters", action="store_true",
                        help="Skip poster download (text + ratings only)")
    args = parser.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    ML1M_DIR.mkdir(exist_ok=True)

    kaggle_ok                 = step1_check_files()
    ratings, users, movies_ml = step2_load_ml1m()
    movies_with_meta          = step3_load_kaggle_text(movies_ml)

    if args.no_posters:
        print("\n[Step 4] Skipping poster download (--no-posters)")
        poster_map = {}
    else:
        poster_map = step4_download_posters(movies_with_meta)

    step5_build_and_save(ratings, movies_with_meta, poster_map)
    print("\n[Done] Next: update configs/config.py then run:  python main.py")


if __name__ == "__main__":
    main()