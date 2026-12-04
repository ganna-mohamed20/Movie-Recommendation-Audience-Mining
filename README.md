# Movie Recommendation & Audience Mining

AIE323 Data Mining final project (Project 5). An end-to-end recommender system on the MovieLens dataset: exploratory analysis, five recommendation approaches, audience clustering, evaluation on held-out ratings, and an interactive web app.

> Status: steps 1 (data & EDA) and 2 (models & evaluation) are complete. The Streamlit app (step 3) is in progress.

## Dataset

[MovieLens ml-latest-small](https://grouplens.org/datasets/movielens/latest/) by GroupLens Research: 100,836 ratings (0.5 to 5 stars) by 610 users on 9,742 movies, collected 1996 to 2018. Included in `data/raw/` under the GroupLens license (see `data/raw/ml-latest-small/README.txt`).

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems 5, 4: 19:1-19:19.

## Repository layout

```
notebooks/
  01_data_eda_preparation.ipynb   dataset description, 13 EDA charts, cleaning, features, temporal split
  02_models_evaluation.ipynb      tuning, model comparison, clustering, cold start, error analysis
  *.html                          rendered copies (open in a browser, no Jupyter needed)
src/recsys.py                     all models + evaluation code, shared by the notebooks and the app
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

Requires Python 3.11 or newer.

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
