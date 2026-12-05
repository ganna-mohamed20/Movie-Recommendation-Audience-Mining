# CineMatch: Movie Recommendation & Audience Mining

AIE323 Data Mining final project (Project 5). An end-to-end recommender system on the MovieLens dataset: exploratory analysis, five recommendation approaches, audience clustering, evaluation on held-out ratings, and **CineMatch**, an interactive web app built on the trained models.

> **Live app:** https://movie-recommendation-audience-mining-n2qssgrscu3suyazszudwp.streamlit.app

![CineMatch recommend page](docs/screenshots/recommend.png)

| | |
|---|---|
| ![Recommendations](docs/screenshots/recommend-picks.png) | ![What-if analysis](docs/screenshots/whatif.png) |
| ![Audience explorer](docs/screenshots/audiences.png) | ![Model results](docs/screenshots/results.png) |
| ![Cinema Assistant](docs/screenshots/assistant.png) | |

_Screenshots were taken from a local run without a TMDB key, so posters show as coloured title tiles. The live app shows real posters._

## Dataset

[MovieLens ml-latest-small](https://grouplens.org/datasets/movielens/latest/) by GroupLens Research: 100,836 ratings (0.5 to 5 stars) by 610 users on 9,742 movies, collected 1996 to 2018. Included in `data/raw/` under the GroupLens license (see `data/raw/ml-latest-small/README.txt`).

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems 5, 4: 19:1-19:19.

## Repository layout

```
notebooks/
  01_data_eda_preparation.ipynb   dataset description, 13 EDA charts, cleaning, features, temporal split
  02_models_evaluation.ipynb      tuning, model comparison, clustering, cold start, error analysis
  *.html                          rendered copies (open in a browser, no Jupyter needed)
app.py                            Streamlit app (entry point)
src/recsys.py                     all models + evaluation code, shared by the notebooks and the app
src/whatif.py                     what-if engine: re-runs the real model with changed inputs/settings
src/assistant.py                  data assistant: tools over the project data + Gemini function calling
src/app_data.py                   loads data and trained models for the app
src/segments.py                   "signature movies" per audience segment
src/posters.py                    TMDB poster lookup (falls back to coloured tiles)
assets/                           popcorn logo (Microsoft Fluent Emoji, MIT licence)
docs/screenshots/                 app screenshots used in this README
data/raw/                         original MovieLens files
data/processed/                   train/test split, movie & user features, sparse user-item matrix
models/                           trained models (recommenders.pkl, clustering.pkl) and result tables
tools/                            scripts that generate the notebooks (build_nb1.py, build_nb2.py)
```

## Methods

| Approach | Type |
|---|---|
| Popularity (Bayesian average) | non-personalised baseline |
| Bias model mu + b_u + b_i | rating-prediction baseline |
| Genre content-based | required genre baseline; handles new movies |
| User-based collaborative filtering (kNN, shrunk cosine on mean-centred ratings) | collaborative filtering |
| Item-based collaborative filtering (kNN, adjusted cosine with shrinkage) | collaborative filtering, used in the app |
| Biased matrix factorisation (ALS) | latent-factor comparison |
| K-Means on user genre profiles (checked with Ward clustering) | audience mining |

**Evaluation:** per-user temporal split (each user's latest 20% of ratings held out, verified leak-free), hyperparameters tuned on a second temporal validation split. Metrics: RMSE, MAE, Precision/Recall/NDCG/HitRate@10 (relevant = rating >= 4), coverage, intra-list diversity, novelty, bootstrap confidence intervals.

## Key results (test set)

| Model | RMSE | NDCG@10 | Precision@10 |
|---|---|---|---|
| Popularity | 1.019 | 0.068 | 5.5% |
| Genre content | 0.941 | 0.049 | 3.9% |
| User-based CF | 0.942 | 0.108 | 8.2% |
| **Item-based CF** | 0.904 | **0.111** | **8.6%** |
| Matrix factorisation | **0.891** | 0.078 | 6.3% |

Four audience segments: Blockbuster action & sci-fi (210 users), Comedy & romance (201), Classic & arthouse (135), Family & fantasy (64).

## Setup

Requires Python 3.11 or newer (the deployed app uses 3.13).

```bash
git clone <this repo>
cd movie-recommender
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install jupyter
```

Re-run the analysis (run notebook 1 first; it writes `data/processed/`, which notebook 2 reads):

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_data_eda_preparation.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_models_evaluation.ipynb
```

Notebook 2 takes about 2 minutes on a laptop.

## The app

```bash
streamlit run app.py
```

The app uses a dark "cinema" design (Bebas Neue and Inter fonts, red accent) with a popcorn logo, and shows TMDB movie posters when a `TMDB_API_KEY` secret is set.

| Page | What it does |
|---|---|
| 🎬 Recommend | Start from one of four quick-start tastes (Animation, Crime classics, Sci-fi action, Rom-com) or search ~3,500 titles and rate them. Settings: model, list length, genres, release years and **Genre match** (Off / Some / Strong), which re-ranks the model's candidates towards the genres you rated highly. Shows a top pick and a poster row, each with a predicted rating and a reason ("Because you liked X" for item-based CF), plus a table view, your taste profile (genre mix, audience segment and its signature movies) and a similar-movies finder. |
| 🔀 What-if | Bonus task 2. Change one of your ratings, add a movie, switch model, change the number of neighbours, add variety (MMR re-ranking), boost genres or hide blockbusters. The real model re-runs and the original and modified lists are compared side by side (rank changes, overlap, genre mix, diversity). |
| 👥 Audience explorer | The four K-Means user segments: genre-lift heatmap, PCA map (with you on it as a gold star once you've rated movies), genre preferences and **signature movies** per segment (rated 3.8+ by the segment and watched far more often there than by the average user; the plain highest-rated lists are the same classics in every segment). |
| 📊 Model results | Test-set metrics for all models and the tuning curve. |
| 🤖 Cinema Assistant | Bonus task 1. Natural-language questions about the dataset, genres, movies, segments, model results and recommendations. |

Inputs are validated (empty or all-low ratings, filters that leave no movies, overlong questions) and the app uses exactly the preprocessing and models from the notebooks (`src/recsys.py`, `models/*.pkl`).

### Bonus 1: Smart Data Mining Assistant ("Cinema Assistant" in the app)

The assistant can only answer through eight **tools** that read the project's real data and models: `dataset_overview`, `genre_stats`, `top_movies`, `movie_details`, `model_performance`, `audience_segments`, `recommend` (runs the trained recommender) and `visitor_profile`.

* **With a Gemini API key** (Google AI Studio), Gemini chooses the tools with function calling and writes the answer from their output. The system prompt forbids numbers that did not come from a tool.
* **Without a key** (or if Gemini fails), an offline router maps the question to the same tools by keywords.

To keep answers fast, the app first looks the data up with the keyword router and sends it to Gemini with the question, so Gemini can usually answer in one round trip (it can still call any tool). Repeated first questions are answered from a cache, and if Gemini stops after an introduction the app asks it to finish or shows the tool's list directly.

Under every answer, an **Evidence** panel shows the exact tool calls and their output, so each number can be checked.

Verified questions (offline mode output, checked against the notebooks):

| Question | Assistant answer (key numbers) | Verified against |
|---|---|---|
| How sparse is the rating matrix? | 100,836 ratings, 610 users, 9,742 movies, 98.3% empty, mean rating 3.5 | Notebook 1, section 1 summary table |
| Which model is best for recommendations? | Item-based CF best ranking (NDCG@10 0.111, precision 8.6%); matrix factorisation best RMSE (0.891) | Notebook 2, test results table (`models/test_results.csv`) |
| Which genre has the highest average rating? | Film-Noir 3.92, War 3.81, Documentary 3.80; lowest Horror 3.26 | Notebook 1, Chart 5 table |
| I need a romantic movie 2005 | Top Romance movies released in 2005 (Cinderella Man, Walk the Line, Pride & Prejudice...) | `top_movies(genre="Romance", year=2005)` output |
| Recommend something for someone who liked Toy Story and Finding Nemo | The Incredibles, Monsters, Inc., Shrek, Toy Story 2, Aladdin... | Same output as the Recommend page with those two ratings (item-based CF) |

### Bonus 2: What-if analysis

Built-in scenarios (results for the "Family animation fan" example profile):

1. **I actually disliked one of my movies** (Toy Story set to 0.5): only 2 of the 10 original picks survive (Shrek and Harry Potter and the Prisoner of Azkaban). Toy Story 2 and 3, which leaned on Toy Story, drop out.
2. **Show me more variety** (MMR 0.6): genre diversity rises from 0.52 to 0.84 (11 to 16 distinct genres), and Shrek stays the top pick.
3. **Hide the blockbusters** (top 100 most-rated removed): 7 of 10 picks change and the median number of ratings per recommended movie halves (149 to 80), which shows how much the model relies on popular titles.
4. **Fewer neighbours** (k = 20 instead of 200): half the list changes.

These show how the model responds to its inputs. Model predictions do not establish causation.

## Deployment (Streamlit Community Cloud, free)

1. Sign in at https://share.streamlit.io with this GitHub account and click **Create app**.
2. Repository `ganna-mohamed20/Movie-Recommendation-Audience-Mining`, branch `main`, main file `app.py` (the current deployment uses `src/app_data.py`, which starts `app.py`, so either works).
3. Under **Advanced settings**, choose **Python 3.13**. The pinned numpy/scikit-learn versions match the ones used to save the models.
4. Get a free Gemini API key at https://aistudio.google.com/apikey and paste this into **Secrets** (never commit it):
   ```toml
   GEMINI_API_KEY = "your-key"
   ```
5. Optional, for movie posters: create a free account at https://www.themoviedb.org, open Settings > API, and add the key (the short API key or the long read access token both work) to the same Secrets box:
   ```toml
   TMDB_API_KEY = "your-tmdb-key"
   ```
   Without it the app shows a coloured tile in place of each poster. This product uses the TMDB API but is not endorsed or certified by TMDB.
6. Click **Deploy**. First start takes a few minutes. Add the app URL at the top of this README.

For local runs with the assistant, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add your key (the file is git-ignored), or set the `GEMINI_API_KEY` environment variable.

## Credits

* Data: [MovieLens](https://grouplens.org/datasets/movielens/) by GroupLens Research.
* Posters: [TMDB](https://www.themoviedb.org). This product uses the TMDB API but is not endorsed or certified by TMDB.
* Logo: popcorn from [Microsoft Fluent Emoji](https://github.com/microsoft/fluentui-emoji) (MIT licence, see `assets/LICENSE-fluentui-emoji.txt`).
* Assistant: Google Gemini API.
