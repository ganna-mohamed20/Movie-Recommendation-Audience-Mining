"""Audience segment helpers shared by app_data.py and app.py."""


def signature_movies(ratings, user_cluster, n=10, min_mean=3.8):
    """Per segment: movies the segment rates well (mean >= min_mean) and watches far more often than all users.
    Returns {segment: [(movieId, lift), ...]} where lift = share of segment users who rated it / share of all users."""
    R = ratings.assign(seg=ratings.userId.map(user_cluster))
    overall = R.groupby("movieId").size() / R.userId.nunique()
    out = {}
    for k, S in R.groupby("seg"):
        nu = S.userId.nunique()
        g = S.groupby("movieId").rating.agg(["size", "mean"])
        g = g[(g["size"] >= max(8, 0.12 * nu)) & (g["mean"] >= min_mean)]
        lift = (g["size"] / nu) / overall.loc[g.index]
        out[int(k)] = [(int(m), float(v)) for m, v in lift.sort_values(ascending=False).head(n).items()]
    return out
