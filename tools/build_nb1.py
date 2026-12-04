"""Builds notebooks/01_data_eda_preparation.ipynb for the MovieLens project."""
import sys
import nbformat as nbf

out = sys.argv[1]
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Movie Recommendation & Audience Mining
## Notebook 1: Dataset understanding, EDA and data preparation

**Course:** AIE323 Data Mining, Project 5

This notebook covers the first part of the project:
1. **Dataset understanding**: source, files, attributes, data types and target.
2. **Exploratory data analysis**: 12 visualisations, each followed by an interpretation.
3. **Data preparation**: quality checks, cleaning decisions, feature engineering, a leakage-safe train/test split and the user-item interaction matrix.

The outputs saved at the end (`data/processed/`) are the inputs for Notebook 2 (models and evaluation) and for the Streamlit app.
""")

code("""
import os, re, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import sparse

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (10, 4.5)
plt.rcParams["figure.dpi"] = 110
pd.set_option("display.max_columns", 30)

RAW = "../data/raw/ml-latest-small"
OUT = "../data/processed"
os.makedirs(OUT, exist_ok=True)
RANDOM_STATE = 42
""")

md("""
## 1. Dataset understanding

**Source:** MovieLens *ml-latest-small*, published by GroupLens Research (University of Minnesota), https://grouplens.org/datasets/movielens/.
Ratings were collected on the MovieLens website (movielens.org), a non-commercial movie recommendation service. Every user in this release rated **at least 20 movies**, and users are anonymous (only an id).

**Why this version:** it is the version GroupLens recommends for education and prototyping. It is small enough to train neighbourhood models in memory and to host the deployed app for free, but still large and sparse enough to show the real problems of recommender systems (sparsity, long tail, cold start).

| File | Rows (one per) | Attributes |
|---|---|---|
| `ratings.csv` | user-movie rating | `userId` (int, id), `movieId` (int, id), `rating` (float, 0.5 to 5.0 in half-stars, ordinal), `timestamp` (int, Unix seconds) |
| `movies.csv` | movie | `movieId` (int, id), `title` (text, includes release year in brackets), `genres` (pipe-separated multi-label categorical) |
| `tags.csv` | user-movie free-text tag | `userId`, `movieId`, `tag` (text), `timestamp` |
| `links.csv` | movie | `movieId`, `imdbId`, `tmdbId` (external ids, used later for posters/links) |

**Target variable:** this is not a classic supervised table. The quantity we predict is the **rating** a user would give a movie they have not rated yet; for top-N recommendation the "target" is whether a held-out movie appears in the user's recommended list.
""")

code("""
ratings = pd.read_csv(f"{RAW}/ratings.csv")
movies  = pd.read_csv(f"{RAW}/movies.csv")
tags    = pd.read_csv(f"{RAW}/tags.csv")
links   = pd.read_csv(f"{RAW}/links.csv")

for name, df in [("ratings", ratings), ("movies", movies), ("tags", tags), ("links", links)]:
    print(f"{name:8s} shape={df.shape}")
    display(df.head(3))
    display(df.dtypes.to_frame("dtype").T)
""")

code("""
n_users  = ratings.userId.nunique()
n_movies_rated = ratings.movieId.nunique()
n_movies = movies.movieId.nunique()
density = len(ratings) / (n_users * n_movies_rated)
summary = pd.Series({
    "ratings": len(ratings),
    "users": n_users,
    "movies in catalogue": n_movies,
    "movies with >=1 rating": n_movies_rated,
    "tags": len(tags),
    "matrix density (%)": round(100 * density, 3),
    "sparsity (%)": round(100 * (1 - density), 3),
    "first rating": pd.to_datetime(ratings.timestamp.min(), unit="s").date(),
    "last rating":  pd.to_datetime(ratings.timestamp.max(), unit="s").date(),
})
summary.to_frame("value")
""")

md("""
## 2. Data quality checks

Before plotting anything we check missing values, duplicates, value ranges, referential integrity between files and the format of titles and genres.
""")

code("""
print("Missing values per file:")
for name, df in [("ratings", ratings), ("movies", movies), ("tags", tags), ("links", links)]:
    print(f"  {name:8s}", df.isna().sum().to_dict())

print("\\nExact duplicate rows in ratings:", ratings.duplicated().sum())
print("Duplicate (userId, movieId) pairs:", ratings.duplicated(["userId", "movieId"]).sum())
print("Duplicate movieIds in movies:", movies.movieId.duplicated().sum())
print("Duplicate titles in movies:", movies.title.duplicated().sum())
display(movies[movies.title.duplicated(keep=False)].sort_values("title"))

print("Rating values:", sorted(ratings.rating.unique()))
print("Ratings for movieIds not in movies.csv:", (~ratings.movieId.isin(movies.movieId)).sum())
print("Movies never rated:", (~movies.movieId.isin(ratings.movieId)).sum())
print("Movies with '(no genres listed)':", (movies.genres == "(no genres listed)").sum())
print("Tags with missing text / whitespace only:", tags.tag.isna().sum() + tags.tag.astype(str).str.strip().eq("").sum())
""")

md("""
### Feature extraction from titles and genres

The release year is embedded in the title, e.g. `Toy Story (1995)`. We extract it into its own column, keep a clean title for display, and turn the pipe-separated genres into a list and later into one-hot columns.
""")

code("""
year_pat = re.compile(r"\\((\\d{4})\\)\\s*$")
movies["year"] = movies.title.str.strip().str.extract(year_pat, expand=False).astype("float")
movies["clean_title"] = movies.title.str.strip().str.replace(year_pat, "", regex=True).str.strip()
movies["genre_list"] = movies.genres.replace("(no genres listed)", "").str.split("|").apply(lambda g: [x for x in g if x])
print("Movies without a parsable year:", movies.year.isna().sum())
display(movies[movies.year.isna()].head(10))

ALL_GENRES = sorted({g for gs in movies.genre_list for g in gs})
print(len(ALL_GENRES), "genres:", ALL_GENRES)

ratings["datetime"] = pd.to_datetime(ratings.timestamp, unit="s")
r = ratings.merge(movies[["movieId", "clean_title", "year", "genre_list"]], on="movieId", how="left")
user_stats  = ratings.groupby("userId").rating.agg(n="count", mean="mean", std="std")
movie_stats = ratings.groupby("movieId").rating.agg(n="count", mean="mean", std="std")
""")

md("## 3. Exploratory data analysis")

# ---- Chart 1
code("""
# Chart 1: distribution of rating values
fig, ax = plt.subplots()
counts = ratings.rating.value_counts().sort_index()
ax.bar(counts.index.astype(str), counts.values, color="#4C72B0")
ax.set(title="Chart 1. How often each rating value is used", xlabel="Rating", ylabel="Number of ratings")
for x, v in zip(counts.index.astype(str), counts.values):
    ax.text(x, v, f"{v/len(ratings):.1%}", ha="center", va="bottom", fontsize=8)
plt.show()
print(f"Mean rating {ratings.rating.mean():.2f}, median {ratings.rating.median()}, "
      f"share of whole-star ratings {(ratings.rating % 1 == 0).mean():.1%}, "
      f"share >= 4: {(ratings.rating >= 4).mean():.1%}")
""")
md("**Interpretation (Chart 1):** Users rate generously: the mean is 3.50 and 48% of all ratings are 4 or higher, while ratings below 2 are rare. Whole stars (70% of ratings) are used much more than half stars, so 4.0 and 3.0 are the most common values. **For modelling:** the scale is skewed towards positive values, so a rating of 3 is effectively a mild dislike for many users. For top-N evaluation we will treat ratings of 4 or more as 'relevant'.")

# ---- Chart 2
code("""
# Chart 2: how many ratings each user gave
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(user_stats.n, bins=50, ax=axes[0], color="#55A868")
axes[0].set(title="Chart 2a. Ratings per user", xlabel="Ratings given", ylabel="Users")
sns.histplot(user_stats.n, bins=50, log_scale=True, ax=axes[1], color="#55A868")
axes[1].set(title="Chart 2b. Same, log scale", xlabel="Ratings given (log)", ylabel="Users")
plt.tight_layout(); plt.show()
print(user_stats.n.describe().round(1).to_dict())
top10_share = ratings.userId.value_counts().head(int(0.1 * n_users)).sum() / len(ratings)
print(f"The 10% most active users gave {top10_share:.1%} of all ratings")
""")
md("**Interpretation (Chart 2):** Every user has at least 20 ratings (a rule of this release), but activity is very skewed: the median user has 70 ratings and the most active has 2,698. The 10% most active users gave 48% of all ratings. **For modelling:** heavy users dominate any global statistic and any similarity computed between users, so metrics are averaged per user (not per rating), and user-based CF needs a minimum-overlap rule so two users are not called similar from one shared movie.")

# ---- Chart 3
code("""
# Chart 3: long tail of movie popularity
pop = movie_stats.n.sort_values(ascending=False).reset_index(drop=True)
cum = pop.cumsum() / pop.sum()
fig, ax1 = plt.subplots()
ax1.plot(pop.index + 1, pop.values, color="#C44E52")
ax1.set(yscale="log", xlabel="Movie popularity rank", ylabel="Ratings per movie (log)",
        title="Chart 3. Long tail: ratings per movie, ranked")
ax2 = ax1.twinx(); ax2.plot(pop.index + 1, cum.values, color="grey", ls="--"); ax2.set_ylabel("Cumulative share of ratings")
ax2.grid(False)
plt.show()
head_n = int((cum <= 0.5).sum()) + 1
print(f"{head_n} movies ({head_n/len(pop):.1%} of rated movies) account for 50% of ratings")
print(f"Movies with exactly 1 rating: {(movie_stats.n == 1).sum()} ({(movie_stats.n == 1).mean():.1%}); "
      f"with < 5 ratings: {(movie_stats.n < 5).mean():.1%}")
""")
md("**Interpretation (Chart 3):** Movie popularity follows a classic long tail: just 659 movies (6.8% of rated movies) receive half of all ratings, while 35% of movies have exactly one rating and 63% have fewer than five. **For modelling:** most of the catalogue has too few ratings for collaborative filtering to learn from, so item-based CF will mainly recommend head movies. This is why we need the genre-based content recommender (which works for tail movies) and a coverage metric to see how much of the catalogue each model can actually recommend.")

# ---- Chart 4
code("""
# Chart 4: movies per genre vs ratings per genre
ge = movies.explode("genre_list").dropna(subset=["genre_list"])
re_ = r.explode("genre_list").dropna(subset=["genre_list"])
g = pd.DataFrame({"movies": ge.genre_list.value_counts(), "ratings": re_.genre_list.value_counts()}).fillna(0)
g = g.sort_values("movies", ascending=True)
fig, ax = plt.subplots(figsize=(10, 6))
y = np.arange(len(g))
ax.barh(y - 0.2, g.movies / g.movies.sum(), height=0.4, label="share of movies", color="#4C72B0")
ax.barh(y + 0.2, g.ratings / g.ratings.sum(), height=0.4, label="share of ratings", color="#DD8452")
ax.set_yticks(y, g.index); ax.set(title="Chart 4. Genres: share of catalogue vs share of ratings", xlabel="Share")
ax.legend(); plt.show()
print("Average number of genres per movie:", movies.genre_list.str.len().mean().round(2))
""")
md("**Interpretation (Chart 4):** Drama (20% of genre labels) and Comedy (17%) dominate the catalogue. Comparing the two bars shows what users actually watch: Adventure, Sci-Fi, Action and IMAX get 1.3 to 2.1 times more ratings than their share of the catalogue, while Documentary (0.2x), Horror (0.6x) and Drama (0.8x) get fewer. Movies have 2.26 genres on average. **For modelling:** genre is a multi-label attribute, so it is one-hot encoded rather than treated as a single category, and genre popularity in the catalogue is not the same as user demand.")

# ---- Chart 5
code("""
# Chart 5: average rating by genre with 95% CI
order = re_.groupby("genre_list").rating.mean().sort_values(ascending=False).index
fig, ax = plt.subplots(figsize=(10, 6))
sns.pointplot(data=re_, y="genre_list", x="rating", order=order, errorbar=("ci", 95), linestyle="none", ax=ax, color="#8172B2")
ax.axvline(ratings.rating.mean(), color="grey", ls="--", label="overall mean")
ax.set(title="Chart 5. Mean rating by genre (95% CI)", xlabel="Mean rating", ylabel="")
ax.legend(); plt.show()
display(re_.groupby("genre_list").rating.agg(["mean", "count"]).sort_values("mean", ascending=False).round(2).T)
""")
md("**Interpretation (Chart 5):** Mean ratings differ by genre, though the range is narrow (3.26 to 3.92). Niche, 'serious' genres score highest: Film-Noir (3.92), War (3.81) and Documentary (3.80). Mass-market genres score lowest: Comedy (3.38), Children (3.41) and especially Horror (3.26). The confidence intervals are tight for big genres and wide for Film-Noir. This pattern is consistent with self-selection: only people who already like film-noir go looking for it. **For modelling:** a genre's average rating alone is a weak signal, and per-user preferences matter more, which supports personalised recommendation over a global 'best genre' ranking.")

# ---- Chart 6
code("""
# Chart 6: rating activity over time
per_year = ratings.groupby(ratings.datetime.dt.year).agg(ratings=("rating", "size"), users=("userId", "nunique"))
fig, ax = plt.subplots()
ax.bar(per_year.index, per_year.ratings, color="#64B5CD", label="ratings")
ax2 = ax.twinx(); ax2.plot(per_year.index, per_year.users, color="#C44E52", marker="o", label="active users"); ax2.grid(False)
ax.set(title="Chart 6. Ratings and active users per year", xlabel="Year rating was given", ylabel="Ratings")
ax2.set_ylabel("Active users")
plt.show()
display(per_year.T)
""")
md("**Interpretation (Chart 6):** Ratings span 1996 to 2018 but are uneven: there are spikes in 1996 (6,040) and 2000 (10,061), a quieter period from 2010 to 2014, and a rise again from 2015 to 2017. Only 21 to 97 users are active in any year, so each year's volume depends heavily on a few heavy users. **For modelling:** time matters, and this is why we use a temporal split. Testing on each user's latest ratings imitates the real use of a recommender (predicting what you will watch next), and random splitting would leak future tastes into training.")

# ---- Chart 7
code("""
# Chart 7: release year of the movies that get rated
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(movies.year.dropna(), bins=50, ax=axes[0], color="#937860")
axes[0].set(title="Chart 7a. Release year of catalogue movies", xlabel="Release year", ylabel="Movies")
sns.histplot(r.year.dropna(), bins=50, ax=axes[1], color="#DA8BC3")
axes[1].set(title="Chart 7b. Release year of rated movies (weighted by ratings)", xlabel="Release year", ylabel="Ratings")
plt.tight_layout(); plt.show()
""")
md("**Interpretation (Chart 7):** The catalogue is concentrated in recent decades (the median release year is 1999, and 49% of movies are from 2000 or later), but the ratings are skewed towards 1990s films: they make up 23% of the movies and 37% of the ratings, partly because many of the most active users rated in 1996 to 2000. **For modelling:** release year/decade is a useful extra feature, and the model will tend to favour 1990s classics, which the what-if simulator can expose by filtering by decade.")

# ---- Chart 8
code("""
# Chart 8: popularity vs mean rating
fig, ax = plt.subplots(figsize=(10, 5))
ax.scatter(movie_stats.n, movie_stats["mean"], s=6, alpha=0.35, color="#4C72B0")
ax.set(xscale="log", title="Chart 8. Popularity vs average rating per movie", xlabel="Number of ratings (log)", ylabel="Mean rating")
bins = pd.cut(movie_stats.n, [0, 1, 4, 9, 19, 49, 99, 10_000])
trend = movie_stats.groupby(bins, observed=True)["mean"].agg(["mean", "std", "count"])
display(trend.round(2))
corr = movie_stats[["n", "mean"]].corr(method="spearman").iloc[0, 1]
print(f"Spearman correlation between popularity and mean rating: {corr:.2f}")
plt.show()
""")
md("**Interpretation (Chart 8):** Overall there is almost no rank correlation between how many ratings a movie has and its mean (Spearman 0.04), because the 3,446 single-rating movies have means spread from 0.5 to 5. Grouping by popularity shows the real pattern: movies with 1 to 9 ratings average about 3.2 with a large spread, while movies with 100+ ratings average 3.82 with a small spread (std 0.34). Popular movies are both better liked and more reliably measured. **For modelling:** ranking by raw mean rating would put obscure movies with a single 5-star review first, so the popularity baseline uses a Bayesian (shrunk) average instead (section 4.3).")

# ---- Chart 9
code("""
# Chart 9: user bias (how generous each user is)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(user_stats["mean"], bins=40, ax=axes[0], color="#55A868")
axes[0].set(title="Chart 9a. Mean rating per user", xlabel="User's mean rating", ylabel="Users")
sns.scatterplot(x=user_stats.n, y=user_stats["std"], s=12, alpha=0.5, ax=axes[1], color="#55A868")
axes[1].set(xscale="log", title="Chart 9b. Activity vs rating spread", xlabel="Ratings given (log)", ylabel="Std of user's ratings")
plt.tight_layout(); plt.show()
print(user_stats["mean"].describe().round(2).to_dict())
""")
md("**Interpretation (Chart 9):** Users differ in how generous they are: user mean ratings range from 1.27 to 5.0 (median 3.69), with 49 users averaging below 3 and 14 averaging 4.5 or more. How varied a user's ratings are is unrelated to how much they rate (the right panel shows no trend; Spearman about -0.02), although the heaviest users are a little harsher on average (3.38). **For modelling:** a 4-star rating means different things for different users, so collaborative filtering will work on **mean-centred** ratings (rating minus the user's mean), and RMSE baselines should include user and item bias.")

# ---- Chart 10
code("""
# Chart 10: what the user-item matrix looks like
top_u = ratings.userId.value_counts().index[:60]
top_m = ratings.movieId.value_counts().index[:60]
rand_u = ratings.userId.drop_duplicates().sample(60, random_state=RANDOM_STATE)
rand_m = ratings.movieId.drop_duplicates().sample(60, random_state=RANDOM_STATE)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, us, ms, ttl in [(axes[0], top_u, top_m, "60 most active users x 60 most popular movies"),
                        (axes[1], rand_u, rand_m, "60 random users x 60 random movies")]:
    sub = ratings[ratings.userId.isin(us) & ratings.movieId.isin(ms)].pivot(index="userId", columns="movieId", values="rating")
    sub = sub.reindex(index=us, columns=ms)
    sns.heatmap(sub, cmap="viridis", cbar=ax is axes[1], ax=ax, xticklabels=False, yticklabels=False)
    ax.set(title=f"{ttl}\\nfilled: {sub.notna().mean().mean():.1%}", xlabel="movies", ylabel="users")
fig.suptitle("Chart 10. Sparsity of the user-item rating matrix (blank = not rated)")
plt.tight_layout(); plt.show()
""")
md("**Interpretation (Chart 10):** In the densest corner of the data (the 60 most active users and the 60 most popular movies) 74% of cells are filled, but a random sample of 60 users and 60 movies is only 2.6% filled. The full matrix is 98.3% empty (1.7% density). **For modelling:** this is the core challenge of the project. User-user similarities are computed from few co-rated movies, so they are noisy. We will store the matrix in sparse format, require a minimum overlap, and compare against matrix factorisation (SVD), which handles sparsity better.")

# ---- Chart 11
code("""
# Chart 11: which genres appear together
mlb = pd.DataFrame([{g: 1 for g in gs} for gs in movies.genre_list], index=movies.movieId).reindex(columns=ALL_GENRES).fillna(0)
arr = (mlb.T @ mlb).to_numpy(copy=True)
np.fill_diagonal(arr, 0)
co = pd.DataFrame(arr, index=ALL_GENRES, columns=ALL_GENRES)
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(co, cmap="mako_r", ax=ax, square=True, cbar_kws={"label": "movies sharing both genres"})
ax.set(title="Chart 11. Genre co-occurrence in the catalogue")
plt.show()
pairs = co.where(np.triu(np.ones(co.shape, dtype=bool), 1)).stack().sort_values(ascending=False)
print("Most common genre pairs:"); display(pairs.head(8).astype(int))
""")
md("**Interpretation (Chart 11):** Some genres travel together: Comedy and Drama (1,013 movies), Drama and Romance (934), Comedy and Romance (884), Drama and Thriller (832), and Action with Thriller or Adventure. Others almost never combine. **For modelling:** genres are not independent, so a genre vector already captures sub-styles such as 'romantic comedy' or 'action thriller'. This makes cosine similarity on genre vectors a sensible content baseline, and it is a reason to standardise the user genre profiles before clustering.")

# ---- Chart 12
code("""
# Chart 12: do users' genre tastes go together? (correlation of per-user genre share)
user_genre = re_.pivot_table(index="userId", columns="genre_list", values="rating", aggfunc="size", fill_value=0)
user_genre_share = user_genre.div(user_genre.sum(axis=1), axis=0)
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(user_genre_share.corr(), cmap="vlag", center=0, ax=ax, square=True)
ax.set(title="Chart 12. Correlation between users' genre shares\\n(red = users who watch one also watch the other)")
plt.show()
""")
md("**Interpretation (Chart 12):** Users' genre habits form clear taste blocks. Animation and Children shares are strongly correlated (0.80), followed by an 'action-adventure-sci-fi' block (Action and Adventure 0.56, Action and Sci-Fi 0.56) and a 'comedy-romance' pair (0.54). The strongest opposites are Adventure vs Drama (-0.66) and Action vs Romance or Drama (about -0.55). **For modelling:** user tastes cluster into a few groups (for example family/animation, blockbuster action, drama/romance), so K-Means on user genre profiles should find interpretable audience segments. This is the hypothesis we test in Notebook 2.")

# ---- Chart 13
code("""
# Chart 13: most used tags
t = tags.tag.astype(str).str.lower().str.strip()
fig, ax = plt.subplots(figsize=(10, 5))
t.value_counts().head(20).sort_values().plot.barh(ax=ax, color="#8C8C8C")
ax.set(title="Chart 13. 20 most used user tags", xlabel="Times used")
plt.show()
print(f"{tags.userId.nunique()} of {n_users} users wrote tags; {tags.movieId.nunique()} movies have at least one tag")
""")
md("**Interpretation (Chart 13):** Tags are sparse: only 58 of 610 users wrote any, and 1,572 movies have at least one. The top tag, 'in netflix queue' (131 uses), is a personal note rather than a description of the movie. Descriptive tags such as atmospheric, funny, superhero, surreal and thought-provoking appear only 20 to 40 times each. **For modelling:** tags are too sparse and noisy to be a main feature, so the content recommender uses genres. Tags are kept as a future improvement (for example TF-IDF on tags plus genome tags from the larger MovieLens releases).")

md("""
## 4. Data preparation

### 4.1 Cleaning decisions
| Check | Finding | Decision and justification |
|---|---|---|
| Missing values | none in ratings, movies or tags; 8 missing `tmdbId` in links | keep; `tmdbId` is only used for optional poster links, so the app falls back to the title |
| Duplicate ratings | 0 exact duplicates, 0 repeated (user, movie) pairs | the drop step is kept as a safeguard for future data |
| Duplicate titles | 5 titles appear twice with different `movieId`s | the pairs have **different IMDb ids** and different genres (e.g. two different *Emma (1996)* films), so they are kept as separate movies |
| Rating range | only valid half-star values 0.5 to 5.0 | no rating outliers to fix |
| Referential integrity | every rated movie exists in `movies.csv`; 18 catalogue movies have no rating | unrated movies are kept for content-based recommendation (item cold start) |
| Missing genres | 34 movies have "(no genres listed)" | encoded as an all-zero genre vector; they can only be reached by collaborative filtering |
| Missing year | 13 titles have no year in brackets | year left as NaN; excluded from year charts and filters |
| Activity outliers | 70 users exceed the IQR upper fence (368 ratings) | **kept**: heavy users are genuine and hold 48% of the data. Their influence is handled by per-user averaging of metrics and mean-centring, not by deletion |
| Encoding | genres are multi-label | one-hot (19 binary columns), not label encoding, so no false order between genres is introduced |
""")

code("""
before = len(ratings)
ratings = ratings.drop_duplicates(["userId", "movieId"], keep="last")
ratings = ratings[ratings.movieId.isin(movies.movieId)]
print("Ratings removed by cleaning:", before - len(ratings))

# Outlier check on users (IQR rule on activity), reported, not removed
q1, q3 = user_stats.n.quantile([.25, .75]); upper = q3 + 1.5 * (q3 - q1)
print(f"Users above the IQR upper fence ({upper:.0f} ratings): {(user_stats.n > upper).sum()}")
""")

md("""
### 4.2 Leakage-safe train/test split

Recommenders are evaluated on **held-out interactions**. A random split would let a model learn from a user's ratings made *after* the ones it is tested on, which is a form of leakage that would not exist in a real app. We therefore use a **per-user temporal split**: for every user, their latest 20% of ratings (by timestamp, at least 2) go to the test set and the rest to training. Every user appears in both sets, so all users can be evaluated, and the test set always lies in the user's future.

All statistics that are used as features (movie popularity, movie mean rating, user mean rating, user genre profiles) are computed **from the training set only**.
""")

code("""
TEST_FRAC = 0.2
ratings = ratings.sort_values(["userId", "timestamp", "movieId"])
ratings["rank_in_user"] = ratings.groupby("userId").cumcount()
ratings["n_user"] = ratings.groupby("userId").movieId.transform("size")
n_test = np.maximum(2, np.round(ratings.n_user * TEST_FRAC)).astype(int)
ratings["is_test"] = ratings.rank_in_user >= ratings.n_user - n_test
train = ratings[~ratings.is_test].drop(columns=["rank_in_user", "n_user", "is_test", "datetime"])
test  = ratings[ratings.is_test].drop(columns=["rank_in_user", "n_user", "is_test", "datetime"])

print(f"train {len(train):,} ratings, test {len(test):,} ratings ({len(test)/len(ratings):.1%})")
print("users in train:", train.userId.nunique(), "| users in test:", test.userId.nunique())
cold_items = ~test.movieId.isin(train.movieId)
print(f"test ratings on movies never seen in training (item cold start): {cold_items.sum()} ({cold_items.mean():.1%})")
# sanity check: for each user, every test rating is at or after their last training rating
chk = train.groupby("userId").timestamp.max().to_frame("last_train").join(test.groupby("userId").timestamp.min().rename("first_test"))
assert (chk.first_test >= chk.last_train).all(), "temporal split violated"
print("Temporal order check passed.")
""")

md("""
### 4.3 Feature engineering

| Feature | Level | Why it is useful |
|---|---|---|
| `year`, `decade` | movie | era preferences; used in the app filters and the what-if simulator |
| 19 genre one-hot columns | movie | the item profile for the genre-based content recommender and for user clustering |
| `n_ratings`, `mean_rating` (train only) | movie | popularity baseline, filtering of unreliable movies |
| `bayes_rating` (train only) | movie | mean rating shrunk towards the global mean, so a movie with one 5-star rating does not outrank a classic with 300 ratings. The prior weight m is the 90th percentile of ratings per movie; the median (3) was tried first and still let 9-rating movies into the top 10 |
| `user_mean`, `user_n` (train only) | user | user bias, used for mean-centring in collaborative filtering |
| user genre profile (train only) | user | share of a user's ratings per genre and their mean-centred liking per genre; the input for K-Means clustering |

**Scaling:** ratings are on a fixed 0.5 to 5 scale, so they are not standardised. Instead they are **mean-centred per user** inside collaborative filtering, which removes the user bias seen in Chart 9. The user genre profile used for clustering is standardised in Notebook 2.
""")

code("""
genre_onehot = mlb.astype(int)
movie_feat = movies[["movieId", "clean_title", "title", "year", "genres"]].set_index("movieId")
movie_feat["decade"] = (movie_feat.year // 10 * 10)
movie_feat = movie_feat.join(genre_onehot)

ms = train.groupby("movieId").rating.agg(n_ratings="count", mean_rating="mean")
C_glob = train.rating.mean()
m_prior = ms.n_ratings.quantile(0.90)  # prior weight = 90th percentile of ratings per movie (see text above)
ms["bayes_rating"] = (ms.n_ratings * ms.mean_rating + m_prior * C_glob) / (ms.n_ratings + m_prior)
movie_feat = movie_feat.join(ms)
movie_feat[["n_ratings"]] = movie_feat[["n_ratings"]].fillna(0).astype(int)
print(f"global train mean {C_glob:.3f}, Bayesian prior weight m = {m_prior:.0f} ratings")
display(movie_feat.sort_values("bayes_rating", ascending=False)[["clean_title", "year", "n_ratings", "mean_rating", "bayes_rating"]].head(10).round(2))
""")

code("""
us = train.groupby("userId").rating.agg(user_n="count", user_mean="mean", user_std="std")
tg = train.merge(genre_onehot, left_on="movieId", right_index=True)
tg["centred"] = tg.rating - tg.userId.map(us.user_mean)
share = tg.groupby("userId")[ALL_GENRES].sum()
share = share.div(us.user_n, axis=0).add_prefix("share_")
liking = {}
for gname in ALL_GENRES:
    m = tg[gname] == 1
    liking[f"like_{gname}"] = tg[m].groupby("userId").centred.mean()
liking = pd.DataFrame(liking).reindex(us.index).fillna(0.0)
user_feat = us.join(share).join(liking)
user_feat.head()
""")

md("""
### 4.4 User-item interaction matrix

The training ratings are stored as a sparse CSR matrix (users x movies). Index mappings are saved so the app can translate between MovieLens ids and matrix rows/columns. Only movies with at least one training rating get a column; movies that appear only in the test set are the item cold-start cases discussed in Notebook 2.
""")

code("""
user_ids  = np.sort(train.userId.unique())
movie_ids = np.sort(train.movieId.unique())
uidx = {u: i for i, u in enumerate(user_ids)}
midx = {m: j for j, m in enumerate(movie_ids)}
R = sparse.csr_matrix((train.rating.values, (train.userId.map(uidx).values, train.movieId.map(midx).values)),
                      shape=(len(user_ids), len(movie_ids)))
print("matrix shape", R.shape, "| stored ratings", R.nnz, f"| density {R.nnz / (R.shape[0]*R.shape[1]):.3%}")
""")

code("""
train.to_csv(f"{OUT}/train.csv", index=False)
test.to_csv(f"{OUT}/test.csv", index=False)
movie_feat.to_csv(f"{OUT}/movie_features.csv")
user_feat.to_csv(f"{OUT}/user_features.csv")
sparse.save_npz(f"{OUT}/user_item_train.npz", R)
json.dump({"user_ids": user_ids.tolist(), "movie_ids": movie_ids.tolist(), "genres": ALL_GENRES,
           "global_mean": float(C_glob), "bayes_prior_m": float(m_prior)}, open(f"{OUT}/meta.json", "w"))
print(sorted(os.listdir(OUT)))
""")

md("""
## 5. Key takeaways for modelling
1. **Extreme sparsity (98.3% empty)** means neighbourhood CF needs mean-centring, minimum-overlap rules and a matrix-factorisation comparison.
2. **Long tail:** 7% of movies get half the ratings, so we must measure catalogue coverage and diversity, not only accuracy, and use the content model for tail and new movies.
3. **User bias** (user means from 1.3 to 5.0) means ratings must be centred per user, and evaluation is averaged per user.
4. **Taste blocks** in genre habits (animation/children, action/adventure/sci-fi, comedy/romance) suggest K-Means on genre profiles will produce interpretable audience segments.
5. **Time matters**, so the temporal per-user split (80% train / 20% test, verified leak-free) is our evaluation protocol. 8.4% of test ratings are on movies unseen in training, a built-in item cold-start test.
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, out)
print("wrote", out)
