"""What-if analysis (bonus task 2): run the real recommender under changed inputs and compare with the original."""
from __future__ import annotations

import copy
import numpy as np
import pandas as pd

_K_CACHE = {}


def model_with_k(model, k: int):
    """Item-based CF with a different neighbourhood size (cached, never mutates the shared model)."""
    key = (id(model), int(k))
    if key not in _K_CACHE:
        m = copy.copy(model); m.set_k(int(k)); _K_CACHE[key] = m
    return _K_CACHE[key]


def recommend_list(D, ratings: dict, model_name: str = "Item-based CF", n: int = 10, k: int | None = None,
                   diversity: float = 0.0, genre_boost: dict | None = None, min_ratings: int = 0,
                   exclude_top_popular: int = 0, year_range: tuple | None = None, genres_only: list | None = None,
                   taste_match: float = 0.0) -> pd.DataFrame:
    """Score every movie with the chosen trained model, then apply the user's settings:
    genre boosts (added to the standardised score), filters, and MMR diversity re-ranking
    (lambda = diversity: 0 = pure relevance, 1 = maximum genre variety).
    taste_match in [0, 1] re-ranks the model's top candidates by (1 - taste_match) * model score + taste_match *
    genre match with the visitor's liked-genre profile (ratings above 2.5, weighted by how far above)."""
    mdl = D.models[model_name]
    if model_name == "Item-based CF" and k:
        mdl = model_with_k(mdl, k)
    s = mdl.score_items(ratings).astype(float).copy()
    ids = mdl.movie_ids
    mv = D.movies.reindex(ids)
    ok = np.isfinite(s)
    rated = np.isin(ids, list(ratings))
    ok &= ~rated
    if min_ratings:
        ok &= mv.n.fillna(0).values >= min_ratings
    if exclude_top_popular:
        top = set(D.movies.sort_values("n", ascending=False).index[:exclude_top_popular])
        ok &= ~np.isin(ids, list(top))
    if year_range:
        y = mv.year.values
        ok &= (y >= year_range[0]) & (y <= year_range[1])
    if genres_only:
        ok &= mv[genres_only].fillna(0).values.sum(1) > 0
    if not ok.any():
        return pd.DataFrame()
    z = (s - s[ok].mean()) / (s[ok].std() + 1e-9)
    G = mv[D.genres].fillna(0).values.astype(float)
    Gn = G / np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-9)
    if genre_boost:
        w = np.array([genre_boost.get(g, 0.0) for g in D.genres])
        z = z + Gn @ w
    z[~ok] = -np.inf
    pool = np.argsort(-z)[: max(200, n * 10)]
    pool = pool[np.isfinite(z[pool])]
    if taste_match and len(pool):
        rid = [m for m in ratings if m in D.movies.index]
        wts = np.array([max(ratings[m] - 2.5, 0.0) for m in rid])
        prof = (D.movies.loc[rid, D.genres].fillna(0).values.astype(float) * wts[:, None]).sum(0)
        if prof.sum() > 0:
            prof = prof / np.linalg.norm(prof)
            rel = (z[pool] - z[pool].min()) / (z[pool].max() - z[pool].min() + 1e-9)
            mix = (1 - taste_match) * rel + taste_match * (Gn[pool] @ prof)
            order = np.argsort(-mix)
            pool = pool[order]
            z = z.copy(); z[pool] = mix[order]
    chosen = []
    if diversity > 0 and len(pool) > n:
        rel = (z[pool] - z[pool].min()) / (z[pool].max() - z[pool].min() + 1e-9)
        cand = list(range(len(pool)))
        while len(chosen) < n and cand:
            if chosen:
                sim = (Gn[pool[cand]] @ Gn[pool[chosen]].T).max(1)
            else:
                sim = np.zeros(len(cand))
            mmr = (1 - diversity) * rel[cand] - diversity * sim
            j = cand[int(np.argmax(mmr))]; chosen.append(j); cand.remove(j)
        sel = pool[chosen]
    else:
        sel = pool[:n]
    out = mv.iloc[sel][["label", "genres", "year", "n", "mean", "imdbId"]].copy()
    out.insert(0, "rank", range(1, len(out) + 1))
    out["score"] = z[sel]
    out["movieId"] = ids[sel]
    return out.reset_index(drop=True)


def list_stats(D, df: pd.DataFrame) -> dict:
    if df.empty:
        return {}
    G = D.movies.loc[df.movieId, D.genres].values.astype(float)
    Gn = G / np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-9)
    sim = Gn @ Gn.T; n = len(df)
    div = 1 - (sim.sum() - np.trace(sim)) / (n * (n - 1)) if n > 1 else 0
    return {"distinct genres": int((G.sum(0) > 0).sum()), "diversity": round(float(div), 3),
            "median ratings per movie": int(df.n.median()), "median release year": int(df.year.median()) if df.year.notna().any() else None}


def compare(orig: pd.DataFrame, new: pd.DataFrame) -> dict:
    a, b = set(orig.movieId), set(new.movieId)
    return {"kept": len(a & b), "new": len(b - a), "dropped": len(a - b),
            "overlap %": round(100 * len(a & b) / max(len(a), 1), 0)}
