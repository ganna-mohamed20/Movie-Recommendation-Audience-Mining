"""Recommender models and evaluation used by notebook 2 and the Streamlit app.

All models share one interface:
    fit(train_df)                      -> self
    predict(user_id, movie_ids)        -> predicted ratings (np.ndarray)
    score_items(user_ratings)          -> ranking score for every known movie (np.ndarray, len = n_items)
`user_ratings` is a dict {movieId: rating}. Passing it explicitly (instead of a userId) is what lets the
app recommend for a brand-new visitor who has just rated a few movies, and lets the what-if simulator
change a rating and re-run the same model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse


# --------------------------------------------------------------------------- helpers
class _Base:
    name = "base"

    def _index(self, train: pd.DataFrame):
        self.movie_ids = np.sort(train.movieId.unique())
        self.user_ids = np.sort(train.userId.unique())
        self.midx = {m: j for j, m in enumerate(self.movie_ids)}
        self.uidx = {u: i for i, u in enumerate(self.user_ids)}
        self.global_mean = float(train.rating.mean())
        rows = train.userId.map(self.uidx).values
        cols = train.movieId.map(self.midx).values
        self.R = sparse.csr_matrix((train.rating.values.astype(np.float32), (rows, cols)),
                                   shape=(len(self.user_ids), len(self.movie_ids)))
        self.user_hist = {u: dict(zip(g.movieId.values, g.rating.values)) for u, g in train.groupby("userId")}

    def history(self, user_id) -> dict:
        return self.user_hist.get(user_id, {})

    CENTRE_PRIOR = 5  # pseudo-ratings at the global mean used when centring a user's ratings

    def _centre(self, r):
        """Shrunk user mean: with few ratings (a new visitor who rated 5 favourites) centring on their own mean
        would turn a 4.5 into a 'dislike'; shrinking towards the global mean avoids that. Negligible for users
        with many ratings."""
        return float((r.sum() + self.CENTRE_PRIOR * self.global_mean) / (len(r) + self.CENTRE_PRIOR))

    def _vec(self, user_ratings: dict):
        """Turn {movieId: rating} into (indices, ratings) restricted to known movies."""
        items = [(self.midx[m], r) for m, r in user_ratings.items() if m in self.midx]
        if not items:
            return np.array([], dtype=int), np.array([], dtype=np.float32)
        idx, r = zip(*items)
        return np.array(idx), np.array(r, dtype=np.float32)

    def recommend(self, user_ratings: dict, n: int = 10, exclude=None, candidate_mask=None):
        s = self.score_items(user_ratings).astype(float).copy()
        idx, _ = self._vec(user_ratings)
        s[idx] = -np.inf
        if exclude is not None:
            for m in exclude:
                if m in self.midx:
                    s[self.midx[m]] = -np.inf
        if candidate_mask is not None:
            s[~candidate_mask] = -np.inf
        top = np.argpartition(-s, min(n, len(s) - 1))[:n]
        top = top[np.argsort(-s[top])]
        top = top[np.isfinite(s[top])]
        return self.movie_ids[top], s[top]

    def predict_for(self, user_ratings: dict, movie_ids) -> np.ndarray:
        raise NotImplementedError

    def predict(self, user_id, movie_ids):
        return self.predict_for(self.history(user_id), movie_ids)


# --------------------------------------------------------------------------- 1. popularity baseline
class Popularity(_Base):
    """Non-personalised baseline: Bayesian-average rating (IMDb-style shrinkage)."""
    name = "Popularity"

    def __init__(self, m_quantile: float = 0.9):
        self.m_quantile = m_quantile

    def fit(self, train):
        self._index(train)
        g = train.groupby("movieId").rating.agg(["count", "mean"]).reindex(self.movie_ids)
        self.m = float(g["count"].quantile(self.m_quantile))
        self.n = g["count"].values
        self.mean = g["mean"].values
        self.bayes = (g["count"] * g["mean"] + self.m * self.global_mean) / (g["count"] + self.m)
        self.bayes = self.bayes.values
        return self

    def score_items(self, user_ratings):
        return self.bayes

    def predict_for(self, user_ratings, movie_ids):
        return np.array([self.bayes[self.midx[m]] if m in self.midx else self.global_mean for m in movie_ids])


# --------------------------------------------------------------------------- bias baseline (for RMSE)
class Bias(_Base):
    """r_ui = mu + b_u + b_i with L2-regularised biases (alternating closed form)."""
    name = "Bias (mu + b_u + b_i)"

    def __init__(self, reg_u: float = 10.0, reg_i: float = 10.0, iters: int = 10):
        self.reg_u, self.reg_i, self.iters = reg_u, reg_i, iters

    def fit(self, train):
        self._index(train)
        R = self.R.tocoo()
        mu = self.global_mean
        bu = np.zeros(R.shape[0]); bi = np.zeros(R.shape[1])
        for _ in range(self.iters):
            res = R.data - mu - bu[R.row]
            bi = np.bincount(R.col, res, R.shape[1]) / (np.bincount(R.col, minlength=R.shape[1]) + self.reg_i)
            res = R.data - mu - bi[R.col]
            bu = np.bincount(R.row, res, R.shape[0]) / (np.bincount(R.row, minlength=R.shape[0]) + self.reg_u)
        self.bu, self.bi = bu, bi
        return self

    def _user_bias(self, user_ratings):
        idx, r = self._vec(user_ratings)
        if len(idx) == 0:
            return 0.0
        return float((r - self.global_mean - self.bi[idx]).sum() / (len(idx) + self.reg_u))

    def score_items(self, user_ratings):
        return self.global_mean + self._user_bias(user_ratings) + self.bi

    def predict_for(self, user_ratings, movie_ids):
        b = self._user_bias(user_ratings)
        out = np.array([self.global_mean + b + (self.bi[self.midx[m]] if m in self.midx else 0.0) for m in movie_ids])
        return np.clip(out, 0.5, 5.0)


# --------------------------------------------------------------------------- 2. genre content-based
class GenreContent(_Base):
    """Content-based baseline on genre vectors.

    User profile = sum of (rating - user mean) * genre vector over the user's rated movies, i.e. genres of
    movies they liked pull the profile towards them and genres of movies they disliked push it away.
    Ranking score = cosine(profile, movie genre vector) blended with a small popularity prior so that
    among movies with identical genres the better-rated one comes first.
    Rating prediction = user mean + similarity-weighted average of the user's centred ratings over the k most
    genre-similar movies they rated.
    Works for every movie in the catalogue, including movies with no ratings (item cold start).
    """
    name = "Genre content"

    def __init__(self, movie_features: pd.DataFrame, genres: list[str], k: int = 30, pop_weight: float = 0.1):
        self.mf, self.genres, self.k, self.pop_weight = movie_features, genres, k, pop_weight

    def fit(self, train):
        self._index(train)
        # use the full catalogue so unrated movies can be recommended too
        self.movie_ids = np.sort(self.mf.index.values)
        self.midx = {m: j for j, m in enumerate(self.movie_ids)}
        G = self.mf.reindex(self.movie_ids)[self.genres].fillna(0).values.astype(np.float32)
        norms = np.linalg.norm(G, axis=1, keepdims=True)
        self.G = np.divide(G, norms, out=np.zeros_like(G), where=norms > 0)
        pop = Popularity().fit(train)
        prior = np.full(len(self.movie_ids), pop.global_mean, dtype=float)
        for m, j in pop.midx.items():
            prior[self.midx[m]] = pop.bayes[j]
        self.prior = (prior - prior.min()) / (prior.max() - prior.min())
        return self

    def profile(self, user_ratings):
        idx, r = self._vec(user_ratings)
        if len(idx) == 0:
            return np.zeros(self.G.shape[1])
        w = r - self._centre(r)
        p = (w[:, None] * self.G[idx]).sum(0)
        return p

    def score_items(self, user_ratings):
        p = self.profile(user_ratings)
        n = np.linalg.norm(p)
        sim = self.G @ (p / n) if n > 0 else np.zeros(len(self.movie_ids))
        return (1 - self.pop_weight) * sim + self.pop_weight * self.prior

    def predict_for(self, user_ratings, movie_ids):
        idx, r = self._vec(user_ratings)
        mu_u = self._centre(r) if len(r) else self.global_mean
        if len(idx) == 0:
            return np.full(len(movie_ids), mu_u)
        c = r - mu_u
        out = []
        for m in movie_ids:
            if m not in self.midx:
                out.append(mu_u); continue
            s = self.G[idx] @ self.G[self.midx[m]]
            top = np.argsort(-s)[: self.k]
            w = s[top]
            out.append(mu_u + (w @ c[top]) / w.sum() if w.sum() > 1e-9 else mu_u)
        return np.clip(np.array(out), 0.5, 5.0)


# --------------------------------------------------------------------------- 3. user-based CF
class UserKNN(_Base):
    """User-based collaborative filtering on mean-centred ratings.

    sim(u,v) = cosine of centred rating vectors (= Pearson on co-rated items with zero fill),
    multiplied by n_common / (n_common + shrink) so that similarities built from few shared movies count less.
    """
    name = "User-based CF"

    def __init__(self, k: int = 40, shrink: float = 10.0, min_sim: float = 0.0):
        self.k, self.shrink, self.min_sim = k, shrink, min_sim

    def fit(self, train):
        self._index(train)
        R = self.R
        self.user_mean = np.asarray(R.sum(1)).ravel() / np.diff(R.indptr)
        C = R.copy(); C.data = C.data - np.repeat(self.user_mean, np.diff(R.indptr)).astype(np.float32)
        self.C = C.tocsr()
        self.Cn = self._normalise(self.C)
        self.B = (R > 0).astype(np.float32).tocsr()
        return self

    @staticmethod
    def _normalise(M):
        n = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel()); n[n == 0] = 1
        return sparse.diags(1 / n) @ M

    def _sims(self, user_ratings):
        idx, r = self._vec(user_ratings)
        n_items = len(self.movie_ids)
        if len(idx) == 0:
            return None, None, None
        mu = self._centre(r)
        c = np.zeros(n_items, dtype=np.float32); c[idx] = r - mu
        b = np.zeros(n_items, dtype=np.float32); b[idx] = 1
        nrm = np.linalg.norm(c) or 1.0
        sim = self.Cn @ (c / nrm)
        common = self.B @ b
        sim = sim * np.divide(common, common + self.shrink, out=np.zeros_like(common), where=(common + self.shrink) > 0)
        return sim, mu, idx

    def _neighbours(self, sim, exclude_self=None):
        s = sim.copy()
        if exclude_self is not None:
            s[exclude_self] = -np.inf
        k = min(self.k, len(s) - 1)
        nb = np.argpartition(-s, k)[:k]
        nb = nb[s[nb] > self.min_sim]
        return nb, s[nb]

    def score_items(self, user_ratings, _self_idx=None):
        sim, mu, idx = self._sims(user_ratings)
        if sim is None:
            return np.zeros(len(self.movie_ids))
        nb, w = self._neighbours(sim, _self_idx)
        if len(nb) == 0:
            return np.zeros(len(self.movie_ids))
        return np.asarray(self.C[nb].T @ w).ravel()

    def predict_for(self, user_ratings, movie_ids, _self_idx=None):
        sim, mu, idx = self._sims(user_ratings)
        if sim is None:
            return np.full(len(movie_ids), self.global_mean)
        nb, w = self._neighbours(sim, _self_idx)
        cols = np.array([self.midx.get(m, -1) for m in movie_ids])
        out = np.full(len(movie_ids), mu, dtype=float)
        ok = cols >= 0
        if len(nb) and ok.any():
            Cs = self.C[nb][:, cols[ok]].toarray()
            Bs = self.B[nb][:, cols[ok]].toarray()
            num = w @ Cs; den = np.abs(w) @ Bs
            out[ok] = mu + np.divide(num, den, out=np.zeros_like(num), where=den > 1e-9)
        return np.clip(out, 0.5, 5.0)

    # training users: exclude themselves from their neighbourhood
    def predict(self, user_id, movie_ids):
        return self.predict_for(self.history(user_id), movie_ids, _self_idx=self.uidx.get(user_id))

    def score_user(self, user_id):
        return self.score_items(self.history(user_id), _self_idx=self.uidx.get(user_id))


# --------------------------------------------------------------------------- 4. item-based CF
class ItemKNN(_Base):
    """Item-based collaborative filtering with adjusted cosine similarity (ratings centred per user),
    shrunk by co-rating counts, keeping only the top-k neighbours of every movie."""
    name = "Item-based CF"

    def __init__(self, k: int = 30, shrink: float = 10.0, min_support: int = 1):
        self.k, self.shrink, self.min_support = k, shrink, min_support

    def fit(self, train):
        self._index(train)
        R = self.R
        self.user_mean = np.asarray(R.sum(1)).ravel() / np.diff(R.indptr)
        C = R.copy(); C.data = C.data - np.repeat(self.user_mean, np.diff(R.indptr)).astype(np.float32)
        C = C.tocsc()
        n = np.sqrt(np.asarray(C.multiply(C).sum(0)).ravel()); n[n == 0] = 1
        Cn = C @ sparse.diags(1 / n)
        S = (Cn.T @ Cn).toarray().astype(np.float32)
        B = (R > 0).astype(np.float32)
        common = (B.T @ B).toarray().astype(np.float32)
        S *= np.divide(common, common + self.shrink, out=np.zeros_like(common), where=(common + self.shrink) > 0)
        S[common < self.min_support] = 0
        np.fill_diagonal(S, 0)
        self.full_sim = S
        self.set_k(self.k)
        self.item_count = np.diff(R.tocsc().indptr)
        return self

    def set_k(self, k):
        """Keep the k most similar neighbours per item (rows). Cheap to change after fitting."""
        self.k = k
        if not hasattr(self, "full_sim"):  # compacted model (deployed app): re-select from the stored top neighbours
            Sx = self.Sx.tocsr(); rows, cols, vals = [], [], []
            for i in range(Sx.shape[0]):
                s, e = Sx.indptr[i], Sx.indptr[i + 1]
                v, c = Sx.data[s:e], Sx.indices[s:e]
                top = np.argsort(-v)[:k]; top = top[v[top] > 0]
                rows.append(np.full(len(top), i)); cols.append(c[top]); vals.append(v[top])
            self.S = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=Sx.shape)
            return self
        S = self.full_sim
        kk = min(k, S.shape[1] - 1)
        top = np.argpartition(-S, kk, axis=1)[:, :kk]
        rows = np.repeat(np.arange(S.shape[0]), kk)
        vals = S[rows, top.ravel()]
        keep = vals > 0
        self.S = sparse.csr_matrix((vals[keep], (rows[keep], top.ravel()[keep])), shape=S.shape)
        return self

    def score_items(self, user_ratings):
        idx, r = self._vec(user_ratings)
        if len(idx) == 0:
            return np.zeros(len(self.movie_ids))
        c = np.zeros(len(self.movie_ids), dtype=np.float32); c[idx] = r - self._centre(r)
        return np.asarray(self.S @ c).ravel()

    def predict_for(self, user_ratings, movie_ids):
        idx, r = self._vec(user_ratings)
        mu = self._centre(r) if len(r) else self.global_mean
        out = np.full(len(movie_ids), mu, dtype=float)
        if len(idx) == 0:
            return out
        c = np.zeros(len(self.movie_ids), dtype=np.float32); c[idx] = r - mu
        b = np.zeros(len(self.movie_ids), dtype=np.float32); b[idx] = 1
        cols = np.array([self.midx.get(m, -1) for m in movie_ids]); ok = cols >= 0
        if ok.any():
            Ssub = self.S[cols[ok]]
            num = np.asarray(Ssub @ c).ravel(); den = np.asarray(abs(Ssub) @ b).ravel()
            out[ok] = mu + np.divide(num, den, out=np.zeros_like(num), where=den > 1e-9)
        return np.clip(out, 0.5, 5.0)

    def compact(self, keep: int = 200):
        """Drop the dense similarity matrix (too large to ship) and keep the top `keep` neighbours per movie
        for 'similar movies' and explanations."""
        S = self.full_sim
        kk = min(keep, S.shape[1] - 1)
        top = np.argpartition(-S, kk, axis=1)[:, :kk]
        rows = np.repeat(np.arange(S.shape[0]), kk)
        vals = S[rows, top.ravel()]
        self.Sx = sparse.csr_matrix((vals, (rows, top.ravel())), shape=S.shape)
        del self.full_sim
        return self

    def _simrow(self, i):
        if hasattr(self, "full_sim"):
            return self.full_sim[i]
        return np.asarray(self.Sx[i].todense()).ravel()

    def similar_movies(self, movie_id, n=10):
        if movie_id not in self.midx:
            return np.array([]), np.array([])
        row = self._simrow(self.midx[movie_id])
        top = np.argsort(-row)[:n]
        top = top[row[top] > 0]
        return self.movie_ids[top], row[top]

    def explain(self, user_ratings, movie_id, n=3):
        """Which of the user's rated movies contributed most to recommending movie_id."""
        if movie_id not in self.midx:
            return []
        idx, r = self._vec(user_ratings)
        c = r - self._centre(r)
        s = self._simrow(self.midx[movie_id])[idx]
        contrib = s * c
        order = np.argsort(-contrib)[:n]
        return [(self.movie_ids[idx[o]], float(s[o]), float(r[o])) for o in order if contrib[o] > 0]


# --------------------------------------------------------------------------- 5. matrix factorisation
class BiasedMF(_Base):
    """Biased matrix factorisation (Funk-SVD style) trained with alternating least squares:
    r_ui ~ mu + b_u + b_i + p_u . q_i, with L2 regularisation. Used as the stronger CF comparison."""
    name = "Matrix factorisation (SVD)"

    def __init__(self, factors: int = 30, reg: float = 10.0, iters: int = 12, seed: int = 42):
        self.factors, self.reg, self.iters, self.seed = factors, reg, iters, seed

    def fit(self, train):
        self._index(train)
        rng = np.random.default_rng(self.seed)
        nu, ni = self.R.shape; f = self.factors
        mu = self.global_mean
        self.P = rng.normal(0, 0.1, (nu, f)); self.Q = rng.normal(0, 0.1, (ni, f))
        self.bu = np.zeros(nu); self.bi = np.zeros(ni)
        Ru, Ri = self.R.tocsr(), self.R.tocsc()
        I = np.eye(f + 1)
        for _ in range(self.iters):
            # users: solve for [b_u, p_u] with items fixed
            Xi = np.hstack([np.ones((ni, 1)), self.Q])
            for u in range(nu):
                s, e = Ru.indptr[u], Ru.indptr[u + 1]
                j = Ru.indices[s:e]; y = Ru.data[s:e] - mu - self.bi[j]
                X = Xi[j]; A = X.T @ X + self.reg * I
                sol = np.linalg.solve(A, X.T @ y); self.bu[u], self.P[u] = sol[0], sol[1:]
            Xu = np.hstack([np.ones((nu, 1)), self.P])
            for i in range(ni):
                s, e = Ri.indptr[i], Ri.indptr[i + 1]
                if s == e:
                    continue
                u = Ri.indices[s:e]; y = Ri.data[s:e] - mu - self.bu[u]
                X = Xu[u]; A = X.T @ X + self.reg * I
                sol = np.linalg.solve(A, X.T @ y); self.bi[i], self.Q[i] = sol[0], sol[1:]
        return self

    def fold_in(self, user_ratings):
        """Compute b_u and p_u for any user (new or existing) from their ratings, with items fixed."""
        idx, r = self._vec(user_ratings)
        f = self.factors
        if len(idx) == 0:
            return 0.0, np.zeros(f)
        X = np.hstack([np.ones((len(idx), 1)), self.Q[idx]])
        A = X.T @ X + self.reg * np.eye(f + 1)
        sol = np.linalg.solve(A, X.T @ (r - self.global_mean - self.bi[idx]))
        return sol[0], sol[1:]

    def _user(self, user_ratings, user_id=None):
        if user_id is not None and user_id in self.uidx and user_ratings is self.user_hist.get(user_id):
            u = self.uidx[user_id]; return self.bu[u], self.P[u]
        return self.fold_in(user_ratings)

    def score_items(self, user_ratings):
        bu, p = self._user(user_ratings)
        return self.global_mean + bu + self.bi + self.Q @ p

    def predict_for(self, user_ratings, movie_ids, user_id=None):
        bu, p = self._user(user_ratings, user_id)
        out = np.array([self.global_mean + bu + (self.bi[self.midx[m]] + self.Q[self.midx[m]] @ p if m in self.midx else 0.0)
                        for m in movie_ids])
        return np.clip(out, 0.5, 5.0)

    def predict(self, user_id, movie_ids):
        return self.predict_for(self.history(user_id), movie_ids, user_id=user_id)


# --------------------------------------------------------------------------- evaluation
def rating_metrics(model, test: pd.DataFrame) -> dict:
    preds = np.empty(len(test))
    for u, g in test.groupby("userId"):
        preds[test.index.get_indexer(g.index)] = model.predict(u, g.movieId.values)
    err = preds - test.rating.values
    return {"RMSE": float(np.sqrt(np.mean(err ** 2))), "MAE": float(np.mean(np.abs(err)))}, preds


def _dcg(rel):
    return float((rel / np.log2(np.arange(2, len(rel) + 2))).sum())


def ranking_metrics(model, train, test, genre_matrix: pd.DataFrame, n: int = 10, threshold: float = 4.0,
                    users=None, return_lists=False) -> dict:
    """Top-N evaluation on held-out interactions.

    For each test user: rank every movie the model knows that the user did not rate in training, take the top n,
    and compare with the user's held-out movies rated >= threshold (relevant). Users with no relevant test
    movie are skipped for precision/recall/NDCG. Metrics are averaged per user.
    Also reports catalogue coverage (share of trainable movies recommended to anyone), intra-list diversity
    (1 - mean pairwise genre cosine inside a list) and novelty (mean -log2 popularity of recommended movies).
    """
    rel = test[test.rating >= threshold].groupby("userId").movieId.apply(set)
    users = users if users is not None else rel.index
    pop = train.movieId.value_counts(normalize=True)
    G = genre_matrix.values.astype(float); Gn = G / np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-9)
    gidx = {m: i for i, m in enumerate(genre_matrix.index)}
    P, Rc, N, H, D, NOV = [], [], [], [], [], []
    recommended = set(); lists = {}
    for u in users:
        hist = model.history(u)
        s = model.score_user(u) if hasattr(model, "score_user") else model.score_items(hist)
        s = s.astype(float).copy()
        idx, _ = model._vec(hist); s[idx] = -np.inf
        top = np.argpartition(-s, n)[:n]; top = top[np.argsort(-s[top])]
        recs = model.movie_ids[top]
        lists[u] = recs
        recommended.update(recs)
        hits = np.array([m in rel.get(u, set()) for m in recs], dtype=float)
        R_u = rel.get(u, set())
        if R_u:
            P.append(hits.mean()); Rc.append(hits.sum() / len(R_u)); H.append(float(hits.any()))
            ideal = np.ones(min(len(R_u), n)); N.append(_dcg(hits) / _dcg(ideal))
        V = Gn[[gidx[m] for m in recs if m in gidx]]
        if len(V) > 1:
            sim = V @ V.T; D.append(1 - (sim.sum() - np.trace(sim)) / (len(V) * (len(V) - 1)))
        NOV.append(np.mean([-np.log2(pop.get(m, 1 / len(train))) for m in recs]))
    out = {f"Precision@{n}": np.mean(P), f"Recall@{n}": np.mean(Rc), f"NDCG@{n}": np.mean(N), f"HitRate@{n}": np.mean(H),
           "Coverage": len(recommended) / train.movieId.nunique(), "Diversity": np.mean(D), "Novelty": np.mean(NOV)}
    return (out, lists) if return_lists else out


def temporal_split(df: pd.DataFrame, frac: float = 0.2, min_test: int = 2):
    """Per-user temporal split: each user's latest `frac` ratings (at least min_test) go to the second part."""
    df = df.sort_values(["userId", "timestamp", "movieId"])
    rank = df.groupby("userId").cumcount(); size = df.groupby("userId").movieId.transform("size")
    k = np.maximum(min_test, np.round(size * frac)).astype(int)
    m = rank >= size - k
    return df[~m].copy(), df[m].copy()
