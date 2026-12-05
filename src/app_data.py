"""Loads everything the app needs from data/processed and models/."""
import json, os, pickle, sys
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from assistant import ProjectData  # noqa: E402
from segments import signature_movies  # noqa: E402

SEGMENT_NAMES = {  # named from each cluster's most over-represented genres (notebook 2, section 4)
    "Animation": "Family & fantasy", "Children": "Family & fantasy",
    "Film-Noir": "Classic & arthouse", "Documentary": "Classic & arthouse",
    "Sci-Fi": "Blockbuster action & sci-fi", "Action": "Blockbuster action & sci-fi", "Adventure": "Blockbuster action & sci-fi",
    "Romance": "Comedy & romance", "Comedy": "Comedy & romance", "Musical": "Comedy & romance",
}


def load_project(base: str) -> ProjectData:
    P, M = os.path.join(base, "data", "processed"), os.path.join(base, "models")
    meta = json.load(open(os.path.join(P, "meta.json")))
    movies = pd.read_csv(os.path.join(P, "movie_features.csv"), index_col=0)
    links = pd.read_csv(os.path.join(base, "data", "raw", "ml-latest-small", "links.csv"), index_col=0)
    movies = movies.join(links)
    ratings = pd.concat([pd.read_csv(os.path.join(P, "train.csv")), pd.read_csv(os.path.join(P, "test.csv"))])
    results = pd.read_csv(os.path.join(M, "test_results.csv"), index_col=0)
    tuning = pd.read_csv(os.path.join(M, "tuning_results.csv"))
    with open(os.path.join(M, "recommenders.pkl"), "rb") as f:
        models = pickle.load(f)
    with open(os.path.join(M, "clustering.pkl"), "rb") as f:
        clustering = pickle.load(f)
    names = {}
    for k in clustering["lift"].index:
        top = clustering["lift"].loc[k].sort_values(ascending=False).index[0]
        names[int(k)] = SEGMENT_NAMES.get(top, f"Segment {k}")
    clustering["names"] = names
    clustering["signature"] = signature_movies(ratings, clustering["user_cluster"])  # also rebuilt in app.py if a cached copy lacks it
    return ProjectData(movies=movies, ratings=ratings, results=results, tuning=tuning,
                       clustering=clustering, models=models, genres=meta["genres"])


if __name__ == "__main__":
    # The Streamlit Cloud deployment was created with this file as its "main file".
    # Running it as a script therefore starts the real app in app.py.
    import runpy
    runpy.run_path(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py"), run_name="__main__")
