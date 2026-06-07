
import numpy as np
from configs.config import MIN_CLUSTER_SIZE, CLUSTER_STRATEGY, NUM_GENRES

_GENRE_MAP = {
    "Action": 0, "Adventure": 1, "Animation": 2, "Comedy": 3,
    "Crime":  4, "Drama":     5, "Horror":    6, "Romance": 7,
    "Sci-Fi": 8, "Thriller":  9,
}


def cluster_users(df, num_users, num_items, num_clusters=10, random_state=42):
    """Assign users to FL clients. df should be the TRAINING split."""
    print(f"\n[Clustering] Strategy: {CLUSTER_STRATEGY}  ({NUM_GENRES} clients)")
    return _cluster_by_genre(df, num_users)


def _cluster_by_genre(df, num_users):
    genre_col = "genre" if "genre" in df.columns else "genre_id"

    user_genre = (df.groupby("user_id")[genre_col]
                    .agg(lambda x: x.mode().iloc[0])
                    .reset_index())
    user_genre.columns = ["user_id", "primary_genre"]

    if genre_col == "genre":
        user_genre["gid"] = user_genre["primary_genre"].map(_GENRE_MAP).fillna(5).astype(int)
    else:
        user_genre["gid"] = user_genre["primary_genre"].astype(int)

    uc = np.full(num_users, 5, dtype=int)
    for _, row in user_genre.iterrows():
        uid = int(row["user_id"])
        if uid < num_users:
            uc[uid] = int(row["gid"])

    cmap = {c: [] for c in range(NUM_GENRES)}
    for uid, cid in enumerate(uc):
        cmap[cid].append(uid)

    sample_counts = df[genre_col].map(_GENRE_MAP).fillna(5).astype(int).value_counts().sort_index() \
                    if genre_col == "genre" else df[genre_col].value_counts().sort_index()
    print(f"[Clustering] Training samples per client: {sample_counts.to_dict()}")

    return cmap, uc


def get_cluster_sample_indices(df, user_cluster, cluster_id):
    users = set(int(i) for i, c in enumerate(user_cluster) if c == cluster_id)
    return [i for i, r in df.iterrows() if int(r["user_id"]) in users]
