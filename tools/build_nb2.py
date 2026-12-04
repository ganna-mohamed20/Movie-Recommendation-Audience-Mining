"""Builds notebooks/02_models_evaluation.ipynb. Interpretation text is filled from tools/nb2_text.json if present."""
import sys, json, os
import nbformat as nbf

out = sys.argv[1]
text_path = os.path.join(os.path.dirname(__file__), "nb2_text.json")
T = json.load(open(text_path)) if os.path.exists(text_path) else {}
t = lambda k: T.get(k, f"_{k}_")

nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Movie Recommendation & Audience Mining
## Notebook 2: Recommendation models, audience clustering and evaluation

Inputs: the leakage-safe split and features produced in Notebook 1 (`data/processed/`).
All model code lives in `src/recsys.py`, so **the deployed app runs exactly the same models** as this notebook.

| # | Approach | Type | Role |
|---|---|---|---|
| 1 | Popularity (Bayesian average) | non-personalised | baseline everyone must beat |
| 2 | Bias model, mu + b_u + b_i | non-personalised + user bias | rating-prediction baseline |
| 3 | Genre content-based | content-based | required genre baseline; only model that handles new movies |
| 4 | User-based CF (kNN) | collaborative filtering | required |
| 5 | Item-based CF (kNN) | collaborative filtering | required; powers "because you liked X" explanations |
| 6 | Biased matrix factorisation (SVD-style, ALS) | latent-factor CF | stronger comparison that handles sparsity |
| 7 | K-Means on user genre profiles | clustering | audience mining |

**Justification.** Neighbourhood CF is the classic, explainable approach and is required by the brief. Because the matrix is 98.3% empty (Notebook 1, Chart 10), we add matrix factorisation, which generalises through latent factors instead of direct overlaps. The content model uses only genres, so it can rank movies nobody has rated yet (8.4% of test ratings are on such movies).
""")

code("""
import sys, json, time, pickle, os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
sys.path.insert(0, "../src")
from recsys import Popularity, Bias, GenreContent, UserKNN, ItemKNN, BiasedMF, rating_metrics, ranking_metrics, temporal_split

sns.set_theme(style="whitegrid"); plt.rcParams["figure.dpi"] = 110
P = "../data/processed"; MODELS = "../models"; os.makedirs(MODELS, exist_ok=True)
train = pd.read_csv(f"{P}/train.csv"); test = pd.read_csv(f"{P}/test.csv")
mf = pd.read_csv(f"{P}/movie_features.csv", index_col=0); meta = json.load(open(f"{P}/meta.json"))
GENRES = meta["genres"]; Gmat = mf[GENRES]
title = mf.clean_title.to_dict()
print(f"train {len(train):,} | test {len(test):,} | users {train.userId.nunique()} | movies in train {train.movieId.nunique()}")
""")

md("""
## 1. Evaluation protocol

* **Held-out interactions:** each user's latest 20% of ratings (temporal split from Notebook 1).
* **Rating accuracy:** RMSE and MAE of the predicted rating on every test rating.
* **Ranking quality (top-10):** for each user, the model ranks every movie they did not rate in training. A test movie rated **4.0 or higher is relevant** (Notebook 1, Chart 1: 4 is the most common rating, so 3 is a lukewarm rating). We report Precision@10, Recall@10, NDCG@10 (rewards hits near the top) and HitRate@10 (at least one hit). Metrics are averaged per user, so heavy users do not dominate.
* **Beyond accuracy:** Coverage (share of the catalogue recommended to at least one user), intra-list Diversity (1 minus the mean genre cosine similarity between movies inside a list) and Novelty (mean -log2 popularity; higher = less mainstream).

**Tuning without touching the test set:** the training set is split again in the same temporal way (latest 20% of each user's training ratings = validation). Hyperparameters are chosen on validation NDCG@10, then the model is refit on the full training set and evaluated once on the test set.
""")

code("""
fit_part, val_part = temporal_split(train, 0.2)
print(f"tuning: fit {len(fit_part):,} ratings, validation {len(val_part):,} ratings")

def evaluate(model, tr, te):
    rm, _ = rating_metrics(model, te)
    return {**rm, **ranking_metrics(model, tr, te, Gmat)}
""")

md("## 2. Hyperparameter tuning (validation set)")

code("""
rows = []
for k in [10, 20, 40, 80, 160]:
    for shrink in [0, 10, 50]:
        m = UserKNN(k=k, shrink=shrink).fit(fit_part)
        rows.append({"model": "User-based CF", "k": k, "shrink": shrink, **evaluate(m, fit_part, val_part)})
for shrink in [0, 10, 50]:
    m = ItemKNN(shrink=shrink).fit(fit_part)
    for k in [10, 20, 30, 50, 100, 200]:
        m.set_k(k)
        rows.append({"model": "Item-based CF", "k": k, "shrink": shrink, **evaluate(m, fit_part, val_part)})
for f in [10, 20, 30, 50]:
    for reg in [5, 10, 20]:
        m = BiasedMF(factors=f, reg=reg).fit(fit_part)
        rows.append({"model": "Matrix factorisation (SVD)", "factors": f, "reg": reg, **evaluate(m, fit_part, val_part)})
for w in [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]:
    m = GenreContent(mf, GENRES, pop_weight=w).fit(fit_part)
    rows.append({"model": "Genre content", "pop_weight": w, **evaluate(m, fit_part, val_part)})
tuning = pd.DataFrame(rows)
tuning.to_csv(f"{MODELS}/tuning_results.csv", index=False)
best = tuning.loc[tuning.groupby("model")["NDCG@10"].idxmax()]
# Genre content: validation NDCG keeps rising as pop_weight -> 0.9, but at 0.9 the model is ~90% the popularity
# baseline (coverage 0.9%) and stops being a genre model. We cap the weight at 0.5, the largest value where the
# genre signal still carries at least half the score (see the interpretation below).
gc = tuning[(tuning.model == "Genre content") & (tuning.pop_weight <= 0.5)]
best = pd.concat([best[best.model != "Genre content"], gc.loc[[gc["NDCG@10"].idxmax()]]])
best.round(4)
""")

code("""
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, x, hue) in zip(axes, [("User-based CF", "k", "shrink"), ("Item-based CF", "k", "shrink"), ("Matrix factorisation (SVD)", "factors", "reg")]):
    d = tuning[tuning.model == name]
    sns.lineplot(data=d, x=x, y="NDCG@10", hue=hue, marker="o", palette="viridis", ax=ax)
    ax.set(title=f"{name}: validation NDCG@10", xscale="log" if x == "k" else "linear")
plt.tight_layout(); plt.show()
fig, ax = plt.subplots(figsize=(6, 4))
d = tuning[tuning.model == "Matrix factorisation (SVD)"]
sns.lineplot(data=d, x="factors", y="RMSE", hue="reg", marker="o", palette="viridis", ax=ax); ax.set(title="Matrix factorisation: validation RMSE")
plt.show()
""")
md(f"**Interpretation (tuning):** {t('TUNING')}")

md("## 3. Final comparison on the test set")

code("""
def P_(name, key, cast=float):
    r = best[best.model == name].iloc[0]; return cast(r[key])

final_models = {
    "Popularity": Popularity(),
    "Bias (mu + b_u + b_i)": Bias(),
    "Genre content": GenreContent(mf, GENRES, pop_weight=P_("Genre content", "pop_weight")),
    "User-based CF": UserKNN(k=P_("User-based CF", "k", int), shrink=P_("User-based CF", "shrink")),
    "Item-based CF": ItemKNN(k=P_("Item-based CF", "k", int), shrink=P_("Item-based CF", "shrink")),
    "Matrix factorisation (SVD)": BiasedMF(factors=P_("Matrix factorisation (SVD)", "factors", int), reg=P_("Matrix factorisation (SVD)", "reg")),
}
def clone(m):
    # unfitted copy of a model with the same hyperparameters
    if isinstance(m, GenreContent): return GenreContent(mf, GENRES, pop_weight=m.pop_weight)
    if isinstance(m, UserKNN): return UserKNN(k=m.k, shrink=m.shrink)
    if isinstance(m, ItemKNN): return ItemKNN(k=m.k, shrink=m.shrink)
    if isinstance(m, BiasedMF): return BiasedMF(factors=m.factors, reg=m.reg)
    return type(m)()

results, preds, lists = {}, {}, {}
for name, m in final_models.items():
    t0 = time.time(); m.fit(train)
    rm, preds[name] = rating_metrics(m, test)
    rk, lists[name] = ranking_metrics(m, train, test, Gmat, return_lists=True)
    results[name] = {**rm, **rk, "fit+eval seconds": time.time() - t0}
results = pd.DataFrame(results).T
results.to_csv(f"{MODELS}/test_results.csv")
results.style.format("{:.4f}").highlight_max(subset=["Precision@10", "Recall@10", "NDCG@10", "HitRate@10", "Coverage", "Diversity", "Novelty"], color="#c6efce").highlight_min(subset=["RMSE", "MAE"], color="#c6efce")
""")

code("""
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
order = results.index
results["RMSE"].plot.barh(ax=axes[0], color="#4C72B0"); axes[0].set(title="RMSE (lower is better)", xlim=(0.8, results.RMSE.max() * 1.03))
results[["Precision@10", "Recall@10", "NDCG@10"]].plot.barh(ax=axes[1]); axes[1].set(title="Top-10 ranking quality (higher is better)")
results[["Coverage", "Diversity"]].plot.barh(ax=axes[2], color=["#55A868", "#C44E52"]); axes[2].set(title="Beyond accuracy")
for ax in axes[1:]: ax.set_yticklabels([])
plt.tight_layout(); plt.show()
""")
md(f"**Interpretation (test results):** {t('RESULTS')}")

md("""
### 3.1 Is the ranking difference real? (bootstrap over users)

Per-user NDCG@10 is resampled 1,000 times to get 95% confidence intervals, so we do not over-read small differences.
""")
code("""
def per_user_ndcg(lst, n=10):
    rel = test[test.rating >= 4].groupby("userId").movieId.apply(set); out = {}
    for u, recs in lst.items():
        if u not in rel: continue
        hits = np.array([m in rel[u] for m in recs[:n]], float)
        ideal = np.ones(min(len(rel[u]), n))
        out[u] = (hits / np.log2(np.arange(2, n + 2))).sum() / (ideal / np.log2(np.arange(2, len(ideal) + 2))).sum()
    return pd.Series(out)
pu = pd.DataFrame({k: per_user_ndcg(v) for k, v in lists.items()})
rng = np.random.default_rng(0)
boot = np.array([pu.sample(frac=1, replace=True, random_state=rng.integers(1e9)).mean() for _ in range(1000)])
ci = pd.DataFrame({"NDCG@10": pu.mean(), "CI low": np.percentile(boot, 2.5, axis=0), "CI high": np.percentile(boot, 97.5, axis=0)}).sort_values("NDCG@10")
ax = ci["NDCG@10"].plot.barh(xerr=[ci["NDCG@10"] - ci["CI low"], ci["CI high"] - ci["NDCG@10"]], color="#8172B2", figsize=(8, 4), capsize=3)
ax.set(title="Test NDCG@10 with 95% bootstrap CI"); plt.show(); ci.round(4)
""")
md(f"**Interpretation:** {t('BOOT')}")

md("""
### 3.2 What do the recommendations look like? (one example user)
""")
code("""
u = 414 if 414 in train.userId.values else train.userId.value_counts().index[10]
hist = train[train.userId == u].sort_values("rating", ascending=False)
print(f"User {u}: {len(hist)} training ratings, mean {hist.rating.mean():.2f}. Top-rated in training:")
print(", ".join(title[m] for m in hist.movieId.head(8)))
ex = pd.DataFrame({k: [title.get(m, m) for m in v[:10]] for k, v in ((k, lists[k][u]) for k in ["Popularity", "Genre content", "User-based CF", "Item-based CF", "Matrix factorisation (SVD)"])})
relevant = set(test[(test.userId == u) & (test.rating >= 4)].movieId)
print(f"Held-out movies this user rated >= 4: {len(relevant)}; hits per model:",
      {k: int(sum(m in relevant for m in lists[k][u])) for k in ex.columns})
ex
""")

md("## 4. Audience mining: clustering users by genre taste")
md("""
Each user is described (training data only) by two 19-dimensional genre vectors from Notebook 1:
* `share_*`: what share of their ratings fall in each genre (**what they watch**);
* `like_*`: their mean-centred rating within each genre (**what they like**, after removing personal generosity).

We first compare three feature sets (a feature-selection step) and keep the one with the best-separated clusters. Features are standardised so that big genres (Drama) do not dominate distances. We choose k with the elbow (inertia) and silhouette score, and check robustness with Ward hierarchical clustering.
""")
code("""
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.decomposition import PCA

uf = pd.read_csv(f"{P}/user_features.csv", index_col=0)
# Feature-set comparison: which description of a user gives better-separated clusters?
sets = {"share + like (38 features)": [c for c in uf.columns if c.startswith(("share_", "like_"))],
        "share only (19 features)": [c for c in uf.columns if c.startswith("share_")],
        "like only (19 features)": [c for c in uf.columns if c.startswith("like_")]}
cmp_rows = []
for name, cols in sets.items():
    Xs = StandardScaler().fit_transform(uf[cols])
    for k in range(2, 9):
        cmp_rows.append({"features": name, "k": k, "silhouette": silhouette_score(Xs, KMeans(k, n_init=10, random_state=42).fit(Xs).labels_)})
cmp_df = pd.DataFrame(cmp_rows)
display(cmp_df.pivot(index="features", columns="k", values="silhouette").round(3))

feat_cols = sets["share only (19 features)"]
scaler = StandardScaler().fit(uf[feat_cols]); X = scaler.transform(uf[feat_cols])
scan = []
for k in range(2, 11):
    km = KMeans(k, n_init=20, random_state=42).fit(X)
    hc = AgglomerativeClustering(k, linkage="ward").fit(X)
    scan.append({"k": k, "inertia": km.inertia_, "silhouette KMeans": silhouette_score(X, km.labels_),
                 "silhouette Ward": silhouette_score(X, hc.labels_), "ARI KMeans vs Ward": adjusted_rand_score(km.labels_, hc.labels_)})
scan = pd.DataFrame(scan).set_index("k")
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
scan.inertia.plot(marker="o", ax=axes[0], title="Elbow: K-Means inertia")
scan[["silhouette KMeans", "silhouette Ward"]].plot(marker="o", ax=axes[1], title="Silhouette score")
plt.tight_layout(); plt.show(); scan.round(3)
""")
md(f"**Choosing k:** {t('KCHOICE')}")

code("""
K = int(os.environ.get("N_CLUSTERS", _K_DEFAULT_))
km = KMeans(K, n_init=50, random_state=42).fit(X)
uf["cluster"] = km.labels_
share_cols = [f"share_{g}" for g in GENRES]; like_cols = [f"like_{g}" for g in GENRES]
prof_share = uf.groupby("cluster")[share_cols].mean(); prof_share.columns = GENRES
lift = prof_share / uf[share_cols].mean().values           # >1 = cluster watches this genre more than average
prof_like = uf.groupby("cluster")[like_cols].mean(); prof_like.columns = GENRES

def auto_name(c):
    top = lift.loc[c].sort_values(ascending=False).index[:3]
    return " / ".join(top)
summary = pd.DataFrame({"users": uf.cluster.value_counts().sort_index(),
                        "avg ratings per user": uf.groupby("cluster").user_n.mean().round(0),
                        "avg rating": uf.groupby("cluster").user_mean.mean().round(2),
                        "over-represented genres": [auto_name(c) for c in range(K)]})
fig, axes = plt.subplots(1, 2, figsize=(16, 4 + 0.3 * K))
sns.heatmap(np.log2(lift), cmap="vlag", center=0, ax=axes[0], cbar_kws={"label": "log2 lift vs all users"})
axes[0].set(title="What each cluster watches (genre share lift)", ylabel="cluster")
sns.heatmap(prof_like, cmap="vlag", center=0, ax=axes[1], cbar_kws={"label": "mean-centred rating"})
axes[1].set(title="What each cluster likes (rating vs own average)", ylabel="")
plt.tight_layout(); plt.show()
summary
""")

code("""
pca = PCA(2, random_state=42).fit(X); Z = pca.transform(X)
fig, ax = plt.subplots(figsize=(8, 6))
sns.scatterplot(x=Z[:, 0], y=Z[:, 1], hue=uf.cluster.astype(str), palette="tab10", s=25, ax=ax)
ax.set(title=f"Users in PCA space ({pca.explained_variance_ratio_.sum():.0%} of variance), coloured by cluster", xlabel="PC1", ylabel="PC2")
load = pd.DataFrame(pca.components_.T, index=feat_cols, columns=["PC1", "PC2"])
plt.show()
print("Strongest loadings PC1:", load.PC1.abs().sort_values(ascending=False).index[:5].tolist())
print("Strongest loadings PC2:", load.PC2.abs().sort_values(ascending=False).index[:5].tolist())
""")

code("""
# Top movies per cluster (Bayesian average within the cluster, min 10 ratings) - used by the app
tc = train.merge(uf[["cluster"]], left_on="userId", right_index=True)
top_by_cluster = {}
for c, g in tc.groupby("cluster"):
    s = g.groupby("movieId").rating.agg(["count", "mean"]); s = s[s["count"] >= 10]
    s["score"] = (s["count"] * s["mean"] + 10 * g.rating.mean()) / (s["count"] + 10)
    top_by_cluster[c] = s.sort_values("score", ascending=False).head(10).index.tolist()
pd.DataFrame({f"cluster {c}: {summary.loc[c, 'over-represented genres']}": [title[m] for m in v] for c, v in top_by_cluster.items()})
""")

code("""
# Does recommendation quality differ by audience segment?
best_rank_model = results["NDCG@10"].idxmax()
seg = pu[[best_rank_model, "Popularity", "Genre content"]].join(uf.cluster).groupby("cluster").mean()
seg.join(summary[["users", "over-represented genres"]]).round(3)
""")
md(f"**Interpretation (clusters):** {t('CLUSTERS')}")

md("## 5. Cold start")
md("""
### 5.1 New users
We simulate visitors who arrive and rate only a handful of movies, which is exactly what happens in the app. 100 random users are removed from the training data entirely, the models are refit on the remaining users, and each held-out user then gives the model only their **first n training ratings** (n = 3, 5, 10, 20). We score the model's top-10 against that user's test ratings.
""")
code("""
rng = np.random.default_rng(7)
cold_users = rng.choice(train.userId.unique(), 100, replace=False)
warm = train[~train.userId.isin(cold_users)]
rel = test[test.rating >= 4].groupby("userId").movieId.apply(set)
cold_models = {k: clone(v) for k, v in final_models.items() if k != "Bias (mu + b_u + b_i)"}
for m in cold_models.values(): m.fit(warm)
rows = []
for n in [3, 5, 10, 20]:
    for name, m in cold_models.items():
        nd = []
        for u in cold_users:
            if u not in rel: continue
            h = train[train.userId == u].sort_values("timestamp").head(n)
            recs, _ = m.recommend(dict(zip(h.movieId, h.rating)), n=10)
            hits = np.array([x in rel[u] for x in recs], float)
            ideal = np.ones(min(len(rel[u]), 10))
            nd.append((hits / np.log2(np.arange(2, len(hits) + 2))).sum() / (ideal / np.log2(np.arange(2, len(ideal) + 2))).sum())
        rows.append({"ratings given": n, "model": name, "NDCG@10": np.mean(nd)})
cold = pd.DataFrame(rows)
ax = sns.lineplot(data=cold, x="ratings given", y="NDCG@10", hue="model", marker="o")
ax.set(title="New-user cold start: quality vs number of ratings given", xticks=[3, 5, 10, 20]); plt.show()
cold.pivot(index="model", columns="ratings given", values="NDCG@10").round(4)
""")

code("""
# Existing users: quality by activity level
act = train.groupby("userId").size()
buckets = pd.cut(act, [0, 30, 60, 120, 300, 5000], labels=["16-30", "31-60", "61-120", "121-300", "300+"])
by_act = pu.join(buckets.rename("training ratings")).groupby("training ratings", observed=True).mean()
by_act.plot(marker="o", figsize=(9, 4), title="NDCG@10 by user activity (test set)"); plt.ylabel("NDCG@10"); plt.show()
by_act.round(3)
""")

md("### 5.2 New movies")
code("""
seen = set(train.movieId)
new_items = test[~test.movieId.isin(seen)]
print(f"{len(new_items)} test ratings ({len(new_items)/len(test):.1%}) are on {new_items.movieId.nunique()} movies with no training ratings; "
      f"{(new_items.rating >= 4).sum()} of them are relevant (>= 4).")
reach = {name: np.mean([m in set(final_models[name].movie_ids) for m in new_items.movieId]) for name in final_models}
pd.Series(reach, name="share of new-movie test ratings the model can rank at all").round(3).to_frame()
""")
md(f"**Interpretation (cold start):** {t('COLD')}")

md("## 6. Diversity and popularity bias")
code("""
pop_rank = train.movieId.value_counts().rank(ascending=False)
pb = {k: pd.Series([pop_rank.get(m, len(pop_rank)) for v in L.values() for m in v]) for k, L in lists.items()}
fig, ax = plt.subplots(figsize=(10, 4))
sns.boxplot(data=pd.DataFrame(pb), orient="h", ax=ax, showfliers=False)
ax.set(xscale="log", title="Popularity rank of recommended movies (1 = most rated)", xlabel="popularity rank (log)"); plt.show()
genre_mix = {k: pd.Series([g for v in L.values() for m in v for g in GENRES if mf.at[m, g] == 1]).value_counts(normalize=True) for k, L in lists.items()}
genre_mix["Users' test ratings"] = test.merge(mf[GENRES], left_on="movieId", right_index=True)[GENRES].sum().pipe(lambda s: s / s.sum())
gm = pd.DataFrame(genre_mix).fillna(0)
fig, ax = plt.subplots(figsize=(14, 4)); sns.heatmap(gm.loc[gm.mean(axis=1).sort_values(ascending=False).index].T, cmap="Blues", ax=ax)
ax.set(title="Genre mix of recommendations vs what users actually rated"); plt.show()
""")
md(f"**Interpretation (diversity):** {t('DIVERSITY')}")

md("## 7. Error analysis (rating prediction)")
code("""
best_rmse_model = results["RMSE"].idxmin()
e = test.assign(pred=preds[best_rmse_model]); e["abs_err"] = (e.pred - e.rating).abs(); e["err"] = e.pred - e.rating
e["movie_train_ratings"] = e.movieId.map(train.movieId.value_counts()).fillna(0)
e["pop_bucket"] = pd.cut(e.movie_train_ratings, [-1, 0, 5, 20, 50, 1000], labels=["0 (new)", "1-5", "6-20", "21-50", "50+"])
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
e.groupby("rating").err.mean().plot.bar(ax=axes[0], color="#C44E52"); axes[0].set(title=f"{best_rmse_model}: mean error by true rating", ylabel="pred - true")
e.groupby("pop_bucket", observed=True).abs_err.mean().plot.bar(ax=axes[1], color="#4C72B0"); axes[1].set(title="Mean absolute error by movie popularity in training", ylabel="MAE")
plt.tight_layout(); plt.show()
print(e.groupby("pop_bucket", observed=True).abs_err.agg(["mean", "count"]).round(3))
worst = e.sort_values("abs_err", ascending=False).head(8)
worst.assign(title=worst.movieId.map(title))[["userId", "title", "rating", "pred", "movie_train_ratings"]].round(2)
""")
md(f"**Interpretation (errors):** {t('ERRORS')}")

md("## 8. Save the models for the app")
md("""
For deployment the chosen models are **refit on all ratings (train + test)** so the app uses every available rating; the evaluation above is what tells us how well they work. The dense item-item similarity matrix is reduced to each movie's top 200 neighbours so the files are small enough to host.
""")
code("""
all_r = pd.concat([train, test])
app_models = {}
for name in ["Popularity", "Genre content", "User-based CF", "Item-based CF", "Matrix factorisation (SVD)"]:
    app_models[name] = clone(final_models[name]).fit(all_r)
app_models["Item-based CF"].compact(200)
for name, m in app_models.items():
    m.user_hist = {}  # the app only serves visitors' own ratings; drop per-user histories from the artifact
with open(f"{MODELS}/recommenders.pkl", "wb") as f: pickle.dump(app_models, f, protocol=4)
uf_all = uf.copy()
with open(f"{MODELS}/clustering.pkl", "wb") as f:
    pickle.dump({"scaler": scaler, "kmeans": km, "feature_cols": feat_cols, "genres": GENRES,
                 "summary": summary, "lift": lift, "like": prof_like, "top_by_cluster": top_by_cluster,
                 "user_cluster": uf.cluster.to_dict(), "pca": pca, "pca_coords": pd.DataFrame(Z, index=uf.index, columns=["PC1", "PC2"])}, f, protocol=4)
json.dump({"best_params": best.drop(columns=[c for c in best.columns if c not in ("model", "k", "shrink", "factors", "reg", "pop_weight")]).to_dict("records"),
           "n_clusters": K}, open(f"{MODELS}/model_card.json", "w"), default=float, indent=1)
for f in sorted(os.listdir(MODELS)): print(f, f"{os.path.getsize(f'{MODELS}/{f}')/1e6:.1f} MB")
""")

md(f"""
## 9. Summary of findings
{t('SUMMARY')}
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
s = nbf.writes(nb).replace("_K_DEFAULT_", str(T.get("K", 4)))
open(out, "w").write(s)
print("wrote", out)
