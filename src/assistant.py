"""Smart Data Mining Assistant (bonus task 1).

Every answer is built from *tool* functions that read the project's real data, results and trained models.
Two modes share the same tools:
  * LLM mode (Google Gemini, when GEMINI_API_KEY is set): Gemini decides which tools to call and writes the answer
    from their output only.
  * Offline mode (no key): a keyword router picks the tool and a template formats the answer.
Either way the app shows the exact tool calls and outputs under the answer, so every number can be verified.
"""
from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def display_title(t: str) -> str:
    """'Matrix, The' -> 'The Matrix'."""
    m = re.match(r"^(.*), (The|A|An|La|Le|Les|Il|Das|Der|Die|El)$", t)
    return f"{m.group(2)} {m.group(1)}" if m else t


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).split() and " ".join(re.sub(r"[^a-z0-9 ]+", " ", s.lower()).split())


@dataclass
class ProjectData:
    movies: pd.DataFrame          # movie_features.csv (index movieId)
    ratings: pd.DataFrame         # all ratings (train + test)
    results: pd.DataFrame         # test_results.csv (index model)
    tuning: pd.DataFrame
    clustering: dict
    models: dict
    genres: list
    visitor_ratings: dict = field(default_factory=dict)

    def __post_init__(self):
        r = self.ratings
        st = r.groupby("movieId").rating.agg(n="count", mean="mean")
        self.movies = self.movies.join(st, rsuffix="_all")
        self.movies["n"] = self.movies["n"].fillna(0).astype(int)
        gm = r.rating.mean(); m = 25
        self.movies["bayes"] = (self.movies["n"] * self.movies["mean"].fillna(gm) + m * gm) / (self.movies["n"] + m)
        self.movies["display"] = self.movies.clean_title.map(display_title)
        self.movies["label"] = self.movies.display + self.movies.year.map(lambda y: f" ({int(y)})" if pd.notna(y) else "")
        pop = self.movies[self.movies.n >= 3].sort_values("n", ascending=False)
        self._title_index = {}
        for mid, row in pop.iterrows():
            for variant in {row.clean_title, row.display}:
                k = _norm(variant)
                if len(k) >= 4 and k not in self._title_index:
                    self._title_index[k] = mid
        self._keys_by_len = sorted(self._title_index, key=len, reverse=True)

    # ---------------------------------------------------------------- lookup helpers
    def find_movie(self, title: str):
        k = _norm(title)
        if k in self._title_index:
            return self._title_index[k]
        cand = difflib.get_close_matches(k, self._title_index.keys(), n=1, cutoff=0.75)
        if cand:
            return self._title_index[cand[0]]
        sub = [key for key in self._keys_by_len if k and k in key]
        return self._title_index[sub[-1]] if sub else None

    def titles_in_text(self, text: str, max_n: int = 5):
        t = f" {_norm(text)} "
        found, used = [], []
        for k in self._keys_by_len:
            if len(k) < 5 and k not in ("up", "heat", "jaws", "alien", "rocky", "shrek", "fargo", "rambo"):
                continue
            pos = t.find(f" {k} ")
            if pos >= 0 and not any(a <= pos < b for a, b in used):
                used.append((pos, pos + len(k) + 2)); found.append(self._title_index[k])
                if len(found) >= max_n:
                    break
        return found

    def genre_in_text(self, text: str):
        tl = text.lower()
        alias = {"sci fi": "Sci-Fi", "scifi": "Sci-Fi", "science fiction": "Sci-Fi", "noir": "Film-Noir", "kids": "Children",
                 "children": "Children", "family": "Children", "animated": "Animation", "cartoon": "Animation", "romantic": "Romance",
                 "documentaries": "Documentary", "musicals": "Musical", "westerns": "Western", "thrillers": "Thriller",
                 "comedies": "Comedy", "dramas": "Drama", "horror": "Horror", "war": "War"}
        for g in self.genres:
            if re.search(rf"\b{re.escape(g.lower())}\b", tl):
                return g
        for a, g in alias.items():
            if re.search(rf"\b{a}\b", tl):
                return g
        return None

    def mrow(self, mid):
        r = self.movies.loc[mid]
        return {"title": r.label, "genres": r.genres.replace("|", ", "), "ratings": int(r.n),
                "mean_rating": None if pd.isna(r["mean"]) else round(float(r["mean"]), 2), "bayes_score": round(float(r.bayes), 2)}

    # ---------------------------------------------------------------- tools
    def dataset_overview(self):
        r = self.ratings
        n_u, n_m = r.userId.nunique(), r.movieId.nunique()
        per_user = r.groupby("userId").size()
        return {
            "ratings": int(len(r)), "users": int(n_u), "movies_in_catalogue": int(len(self.movies)), "movies_rated": int(n_m),
            "sparsity_percent": round(100 * (1 - len(r) / (n_u * n_m)), 2),
            "mean_rating": round(float(r.rating.mean()), 2), "median_rating": float(r.rating.median()),
            "share_ratings_4_or_more_percent": round(100 * float((r.rating >= 4).mean()), 1),
            "ratings_per_user": {"min": int(per_user.min()), "median": float(per_user.median()), "max": int(per_user.max())},
            "movies_with_one_rating": int((self.movies.n == 1).sum()),
            "period": f"{pd.to_datetime(r.timestamp.min(), unit='s').date()} to {pd.to_datetime(r.timestamp.max(), unit='s').date()}",
            "rating_distribution_percent": {str(k): round(100 * v, 1) for k, v in r.rating.value_counts(normalize=True).sort_index().items()},
            "train_test_split": "per-user temporal: each user's latest 20% of ratings are the test set",
        }

    def genre_stats(self, genre: str | None = None):
        mg = self.movies[self.genres]
        rr = self.ratings.merge(mg, left_on="movieId", right_index=True)
        rows = []
        for g in self.genres:
            sel = rr[rr[g] == 1]
            rows.append({"genre": g, "movies": int(mg[g].sum()), "ratings": int(len(sel)),
                         "mean_rating": round(float(sel.rating.mean()), 2), "share_of_ratings_percent": round(100 * len(sel) / len(rr), 1)})
        df = pd.DataFrame(rows).sort_values("mean_rating", ascending=False)
        if genre:
            g = self.genre_in_text(genre) or genre
            if g not in self.genres:
                return {"error": f"unknown genre '{genre}'", "known_genres": self.genres}
            row = df[df.genre == g].iloc[0].to_dict()
            row["rank_by_mean_rating"] = int(df.genre.tolist().index(g) + 1)
            row["top_movies"] = self.top_movies(genre=g, n=5)["movies"]
            return row
        return {"genres_sorted_by_mean_rating": df.to_dict("records"), "overall_mean_rating": round(float(self.ratings.rating.mean()), 2)}

    def top_movies(self, genre: str | None = None, decade: int | None = None, min_ratings: int = 20, n: int = 10,
                   year: int | None = None):
        m = self.movies[self.movies.n >= int(min_ratings)]
        if genre:
            g = self.genre_in_text(genre) or genre
            if g not in self.genres:
                return {"error": f"unknown genre '{genre}'", "known_genres": self.genres}
            m = m[m[g] == 1]
        if decade:
            d = int(decade); d = d + 1900 if d < 100 else d
            m = m[(m.year >= d) & (m.year < d + 10)]
        if year:
            m = m[m.year == int(year)]
            if len(m) < int(n) and int(min_ratings) > 5:  # a single year has few well-rated films: relax the threshold
                return self.top_movies(genre=genre, decade=decade, min_ratings=5, n=n, year=year)
        m = m.sort_values("bayes", ascending=False).head(int(n))
        return {"filters": {"genre": genre, "decade": decade, "year": year, "min_ratings": int(min_ratings)},
                "ranking": "Bayesian average (mean shrunk towards the global mean with weight 25 ratings)",
                "movies": [self.mrow(i) for i in m.index]}

    def movie_details(self, title: str):
        mid = self.find_movie(title)
        if mid is None:
            return {"error": f"no movie matching '{title}' in MovieLens"}
        out = self.mrow(mid)
        rr = self.ratings[self.ratings.movieId == mid]
        out["rating_distribution"] = {str(k): int(v) for k, v in rr.rating.value_counts().sort_index().items()}
        out["popularity_rank"] = int((self.movies.n > self.movies.at[mid, "n"]).sum() + 1)
        ib = self.models.get("Item-based CF")
        if ib is not None:
            ids, sims = ib.similar_movies(mid, 5)
            out["most_similar_movies_item_cf"] = [{"title": self.movies.at[i, "label"], "similarity": round(float(s), 3)} for i, s in zip(ids, sims)]
        uc = pd.Series(self.clustering["user_cluster"])
        if len(rr):
            by = rr.assign(cluster=rr.userId.map(uc)).groupby("cluster").rating.agg(["count", "mean"])
            names = self.clustering["names"]
            out["by_audience_segment"] = [{"segment": names[int(c)], "ratings": int(r_["count"]), "mean_rating": round(float(r_["mean"]), 2)}
                                          for c, r_ in by.iterrows()]
        return out

    def model_performance(self):
        res = self.results.drop(columns=[c for c in self.results.columns if "seconds" in c]).round(4)
        best = {"lowest_RMSE": res.RMSE.idxmin(), "highest_NDCG@10": res["NDCG@10"].idxmax(),
                "highest_Precision@10": res["Precision@10"].idxmax(), "highest_Coverage": res.Coverage.idxmax()}
        return {"test_results": res.reset_index().rename(columns={"index": "model"}).to_dict("records"), "best": best,
                "protocol": "test = each user's latest 20% of ratings; relevant = rating >= 4; top-10 lists; tuned on a separate validation split",
                "model_used_in_app": "Item-based CF (best NDCG, explainable, strongest for new users)"}

    def audience_segments(self, segment: int | None = None):
        c = self.clustering; s = c["summary"]; lift = c["lift"]
        out = []
        for k in s.index:
            if segment is not None and int(k) != int(segment):
                continue
            l = lift.loc[k].sort_values(ascending=False)
            out.append({"segment_id": int(k), "name": c["names"][int(k)], "users": int(s.at[k, "users"]),
                        "avg_ratings_per_user": float(s.at[k, "avg ratings per user"]), "avg_rating": float(s.at[k, "avg rating"]),
                        "watches_more_than_average": {g: round(float(v), 2) for g, v in l.head(4).items()},
                        "watches_less_than_average": {g: round(float(v), 2) for g, v in l.tail(3).items()},
                        "top_movies": [self.movies.at[m, "label"] for m in c["top_by_cluster"][k][:5]],
                        "signature_movies": [self.movies.at[m, "label"] for m, _ in c.get("signature", {}).get(k, [])[:5]]})
        return {"method": "K-Means (k=4) on standardised genre-share profiles; silhouette 0.117, so segments overlap",
                "lift_meaning": "1.5 = the segment watches this genre 1.5x more than the average user", "segments": out}

    def recommend(self, liked_titles: list | None = None, model: str = "Item-based CF", n: int = 10, ratings: dict | None = None):
        """liked_titles: list of titles (rated 5) or [{'title':..,'rating':..}]; ratings: {movieId: rating} (the visitor's)."""
        if model not in self.models:
            return {"error": f"unknown model '{model}'", "models": list(self.models)}
        r = dict(ratings or {})
        unmatched = []
        for it in liked_titles or []:
            t, val = (it.get("title"), float(it.get("rating", 5))) if isinstance(it, dict) else (it, 5.0)
            mid = self.find_movie(t)
            (unmatched.append(t) if mid is None else r.__setitem__(mid, val))
        if not r:
            return {"error": "no recognisable movies given", "unmatched": unmatched}
        mdl = self.models[model]
        ids, scores = mdl.recommend(r, n=int(n))
        preds = self.models["Item-based CF"].predict_for(r, ids)
        recs = []
        for i, p in zip(ids, preds):
            row = self.mrow(i); row["predicted_rating_item_cf"] = round(float(p), 2)
            if model == "Item-based CF":
                row["because_you_rated"] = [self.movies.at[b, "label"] for b, _, _ in self.models["Item-based CF"].explain(r, i, 2)]
            recs.append(row)
        return {"model": model, "input": [{"title": self.movies.at[m, "label"], "rating": v} for m, v in r.items()],
                "unmatched_titles": unmatched, "recommendations": recs}

    def visitor_profile(self):
        r = self.visitor_ratings
        if not r:
            return {"info": "the visitor has not rated any movies in the app yet"}
        seg = assign_segment(self, r)
        return {"rated": [{"title": self.movies.at[m, "label"], "rating": v} for m, v in r.items()], "segment": seg}


def assign_segment(D: ProjectData, ratings: dict):
    """Place a visitor in an audience segment with the trained scaler + K-Means (same features as training)."""
    c = D.clustering
    ids = [m for m in ratings if m in D.movies.index]
    if not ids:
        return None
    share = D.movies.loc[ids, D.genres].sum() / len(ids)
    x = pd.DataFrame([share.values], columns=[f"share_{g}" for g in D.genres])[c["feature_cols"]]
    k = int(c["kmeans"].predict(c["scaler"].transform(x))[0])
    return {"segment_id": k, "name": c["names"][k]}


# ======================================================================= tool schemas (function declarations for the LLM)
TOOLS = [
    {"name": "dataset_overview", "description": "Size and basic statistics of the MovieLens dataset used in the project: ratings, users, movies, sparsity, rating distribution, time period, split protocol.",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "genre_stats", "description": "Per-genre statistics (number of movies, number of ratings, mean rating, share). Give a genre for details on one genre including its top movies; omit it for all 19 genres.",
     "input_schema": {"type": "object", "properties": {"genre": {"type": "string", "description": "e.g. Comedy, Sci-Fi, Film-Noir"}}, "additionalProperties": False}},
    {"name": "top_movies", "description": "Best-rated movies by Bayesian average, optionally filtered by genre and by release decade or a single release year.",
     "input_schema": {"type": "object", "properties": {"genre": {"type": "string", "description": "e.g. Romance, Comedy, Sci-Fi"},
                      "decade": {"type": "integer", "description": "e.g. 1990"}, "year": {"type": "integer", "description": "exact release year, e.g. 2005"},
                      "min_ratings": {"type": "integer", "description": "minimum number of ratings, default 20"}, "n": {"type": "integer", "description": "default 10"}},
                      "additionalProperties": False}},
    {"name": "movie_details", "description": "Facts about one movie: genres, number of ratings, mean rating, rating distribution, popularity rank, most similar movies (item-based CF), and how each audience segment rated it.",
     "input_schema": {"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"], "additionalProperties": False}},
    {"name": "model_performance", "description": "Test-set evaluation of all recommendation models (RMSE, MAE, Precision/Recall/NDCG/HitRate@10, coverage, diversity, novelty) and which model is best on each metric.",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "audience_segments", "description": "The user clusters (audience segments) found with K-Means: size, genres watched more or less than average, top movies. Give segment_id for one segment.",
     "input_schema": {"type": "object", "properties": {"segment": {"type": "integer"}}, "additionalProperties": False}},
    {"name": "recommend", "description": "Run a trained recommender for someone who liked the given movies and return the top-n list with predicted ratings and explanations.",
     "input_schema": {"type": "object", "properties": {
         "liked_titles": {"type": "array", "items": {"type": "object", "properties": {"title": {"type": "string"}, "rating": {"type": "number"}}, "required": ["title"]},
                          "description": "movies with the rating given (0.5-5); rating defaults to 5"},
         "model": {"type": "string", "enum": ["Item-based CF", "User-based CF", "Matrix factorisation (SVD)", "Genre content", "Popularity"]},
         "n": {"type": "integer"}}, "required": ["liked_titles"], "additionalProperties": False}},
    {"name": "visitor_profile", "description": "The movies the current app visitor has rated in the app and the audience segment they fall into.",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
]

SYSTEM = """You are Cinema Assistant, the assistant inside the CineMatch movie-recommendation app built for a university data mining project on the MovieLens dataset.
Answer questions about the dataset, the mined patterns (audience segments), the model results and recommendations.
Rules:
- Every fact or number in your answer must come from a tool result in this conversation. Call the tools you need; never answer from general knowledge about movies, and never invent or estimate numbers.
- If the tools cannot answer the question, say so plainly and suggest a question they can answer.
- Always put the actual results (for example the list of movies) in your final answer. Never reply with only an introduction such as "Here are ...:".
- Keep answers short (2 to 6 sentences or a short list). Mention the key numbers. Ratings are on a 0.5 to 5 scale.
- When you recommend movies, use the recommend tool and say which model produced the list.
- Associations in the data are not causes: do not claim that a genre or feature causes higher ratings."""


def run_tool(D: ProjectData, name: str, args: dict):
    fn = {"dataset_overview": D.dataset_overview, "genre_stats": D.genre_stats, "top_movies": D.top_movies,
          "movie_details": D.movie_details, "model_performance": D.model_performance, "audience_segments": D.audience_segments,
          "recommend": D.recommend, "visitor_profile": D.visitor_profile}.get(name)
    if fn is None:
        return {"error": f"unknown tool {name}"}
    try:
        return fn(**(args or {}))
    except Exception as e:  # report tool errors to the model instead of crashing the app
        return {"error": f"{type(e).__name__}: {e}"}


def _json(o):
    return json.dumps(o, default=lambda x: x.item() if hasattr(x, "item") else str(x), ensure_ascii=False)


def _clean_schema(sch):
    """Gemini function declarations: drop JSON-schema keys it may not accept."""
    if isinstance(sch, dict):
        return {k: _clean_schema(v) for k, v in sch.items() if k != "additionalProperties"}
    if isinstance(sch, list):
        return [_clean_schema(x) for x in sch]
    return sch


DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"


def _is_stub(text: str) -> bool:
    """True when the answer is empty or only an introduction ("Here are the top movies:")."""
    t = (text or "").strip()
    return not t or (t.endswith(":") and "\n" not in t)


def _render_tool_output(out) -> str:
    """Fallback: show a tool's list output as markdown when the model did not write it out."""
    if not isinstance(out, dict):
        return ""
    rows = out.get("movies") or out.get("recommendations") or []
    lines = []
    for i, r in enumerate(rows[:10]):
        extra = f"mean {r['mean_rating']} from {r['ratings']} ratings" if "mean_rating" in r else ", ".join(
            f"{k.replace('_', ' ')} {v}" for k, v in r.items() if k.startswith("predicted"))
        lines.append(f"{i+1}. {r.get('title', '?')}" + (f" ({extra})" if extra else ""))
    return "\n".join(lines) if lines else (out.get("error") or "")


def answer_with_gemini(D: ProjectData, question: str, history: list, api_key: str, model: str = DEFAULT_GEMINI_MODEL, max_rounds: int = 6,
                       prefetch: bool = True, on_status=None):
    """Manual function-calling loop with the Gemini API (google-genai SDK).
    history: list of {"role": "user"|"assistant", "content": str} from earlier turns.
    Returns (answer_text, trace) where trace lists every tool call and its output."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    decls = [types.FunctionDeclaration(name=t["name"], description=t["description"],
                                       parameters_json_schema=_clean_schema(t["input_schema"])) for t in TOOLS]
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        tools=[types.Tool(function_declarations=decls)],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),  # we run the tools ourselves
        temperature=0.2,
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL),  # fastest answers; the tools do the work
    )
    contents = [types.Content(role="model" if h["role"] == "assistant" else "user", parts=[types.Part.from_text(text=h["content"])])
                for h in history]
    trace = []
    prompt = question
    if prefetch:  # look the data up first with the keyword router, so Gemini can usually answer in one round trip
        _, pre = answer_offline(D, question)
        if pre:
            trace.extend(pre)
            if on_status:
                on_status("Found the data, writing the answer...")
            prompt = (question + "\n\n[Data already looked up for this question. Use it if it answers the question; "
                      "call tools only if you need something else.]\n"
                      + "\n".join(f"{t['tool']}({_json(t['input'])}) -> {_json(t['output'])}" for t in pre))
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=prompt)]))
    nudged = False
    for _ in range(max_rounds):
        try:
            resp = client.models.generate_content(model=model, contents=contents, config=config)
        except Exception:
            if config.thinking_config is None:
                raise
            config.thinking_config = None  # model may not support thinking levels: retry with its defaults
            resp = client.models.generate_content(model=model, contents=contents, config=config)
        calls = resp.function_calls or []
        if not calls:
            parts = resp.candidates[0].content.parts if resp.candidates and resp.candidates[0].content else []
            text = "".join(p.text for p in parts or [] if getattr(p, "text", None) and not getattr(p, "thought", False))
            text = re.sub(r"^\s*(setup|answer|final answer|response)\s*:\s*", "", text or resp.text or "", flags=re.I).strip()
            if _is_stub(text) and not nudged:  # the model announced a list but stopped: ask it once to finish
                nudged = True
                if resp.candidates and resp.candidates[0].content:
                    contents.append(resp.candidates[0].content)
                contents.append(types.Content(role="user", parts=[types.Part.from_text(
                    text="Your answer stopped after the introduction. Call the tools you need now and give the full answer with the actual results.")]))
                continue
            if _is_stub(text) and trace:
                text = (text + "\n\n" + _render_tool_output(trace[-1]["output"])).strip()
            return (text or "(no answer)").strip(), trace
        contents.append(resp.candidates[0].content)
        parts = []
        if on_status:
            on_status("Looking it up: " + ", ".join(fc.name.replace("_", " ") for fc in calls) + "...")
        for fc in calls:
            args = dict(fc.args or {})
            out = run_tool(D, fc.name, args)
            trace.append({"tool": fc.name, "input": args, "output": out})
            parts.append(types.Part.from_function_response(name=fc.name, response={"result": json.loads(_json(out))}, id=fc.id))
        contents.append(types.Content(role="user", parts=parts))
    return "I needed too many steps to answer that. Please ask a more specific question.", trace


# ======================================================================= offline mode
EXAMPLES = [
    "How sparse is the rating matrix?",
    "Which model is best for recommendations?",
    "What are the audience segments?",
    "Which genre has the highest average rating?",
    "Top sci-fi movies of the 1990s",
    "Tell me about The Matrix",
    "Recommend something for someone who liked Toy Story and Finding Nemo",
]


def answer_offline(D: ProjectData, question: str):
    q = question.lower()
    trace = []

    def call(name, **a):
        out = run_tool(D, name, a); trace.append({"tool": name, "input": a, "output": out}); return out

    titles = D.titles_in_text(question)
    genre = D.genre_in_text(question)
    dec = re.search(r"\b(19|20)?(\d)0'?s\b", q)
    decade = (int((dec.group(1) or "19") + dec.group(2) + "0")) if dec else None
    seg = re.search(r"(?:segment|cluster|group)\s*(\d)", q)
    yr = re.search(r"\b(19[2-9]\d|20[0-2]\d)\b(?!'?s)", q)
    year = int(yr.group(1)) if yr and not dec else None

    if any(w in q for w in ("recommend", "suggest", "should i watch", "what to watch")) and titles:
        o = call("recommend", liked_titles=[D.movies.at[t, "clean_title"] for t in titles])
        lst = "\n".join(f"{i+1}. {r['title']} (predicted {r['predicted_rating_item_cf']})" + (f", because you liked {', '.join(r['because_you_rated'])}" if r.get("because_you_rated") else "")
                        for i, r in enumerate(o["recommendations"][:8]))
        return f"Item-based CF recommendations for someone who liked {', '.join(x['title'] for x in o['input'])}:\n\n{lst}", trace
    if any(w in q for w in ("model", "rmse", "ndcg", "precision", "recall", "accura", "perform", "algorithm")):
        o = call("model_performance"); b = o["best"]; t = {r["model"]: r for r in o["test_results"]}
        return (f"On the held-out test set, **{b['highest_NDCG@10']}** ranks best (NDCG@10 {t[b['highest_NDCG@10']]['NDCG@10']:.3f}, "
                f"Precision@10 {t[b['highest_NDCG@10']]['Precision@10']:.1%}), while **{b['lowest_RMSE']}** predicts ratings most accurately "
                f"(RMSE {t[b['lowest_RMSE']]['RMSE']:.3f}). The popularity baseline reaches NDCG@10 {t['Popularity']['NDCG@10']:.3f}. "
                f"{b['highest_Coverage']} covers the most of the catalogue ({t[b['highest_Coverage']]['Coverage']:.1%}). "
                f"The app uses {o['model_used_in_app']}."), trace
    if any(w in q for w in ("segment", "cluster", "audience", "group")):
        o = call("audience_segments", **({"segment": int(seg.group(1))} if seg else {}))
        lines = [f"- **{s['name']}** ({s['users']} users): watches more " + ", ".join(f"{g} ({v}x)" for g, v in list(s["watches_more_than_average"].items())[:3])
                 + f"; top films: {', '.join(s['top_movies'][:3])}" for s in o["segments"]]
        return f"K-Means found {len(o['segments']) if not seg else 4} audience segments (they overlap; silhouette 0.117):\n\n" + "\n".join(lines), trace
    if titles and not genre:
        o = call("movie_details", title=D.movies.at[titles[0], "clean_title"])
        sim = ", ".join(s["title"] for s in o.get("most_similar_movies_item_cf", [])[:4])
        segs = sorted(o.get("by_audience_segment", []), key=lambda s: -s["ratings"])
        segtxt = "; ".join(f"{s['segment']}: {s['mean_rating']} from {s['ratings']} ratings" for s in segs[:4])
        return (f"**{o['title']}** ({o['genres']}) has {o['ratings']} ratings with a mean of {o['mean_rating']} "
                f"(popularity rank {o['popularity_rank']}). Most similar movies by item-based CF: {sim}. By audience segment: {segtxt}."), trace
    if genre and any(w in q for w in ("top", "best", "recommend", "highest rated", "good", "need", "want", "movie")) or decade or year:
        o = call("top_movies", genre=genre, decade=decade, **({"year": year} if year else {}))
        if "error" in o:
            return o["error"], trace
        lst = "\n".join(f"{i+1}. {m['title']} (mean {m['mean_rating']} from {m['ratings']} ratings)" for i, m in enumerate(o["movies"]))
        what = " ".join(x for x in [genre, f"{decade}s" if decade else None] if x) or "all"
        what = f"{what} movies" + (f" from {year}" if year else "")
        if not o["movies"]:
            return f"I couldn't find any {what} with enough ratings in the dataset.", trace
        return f"Top {what} with at least {o['filters']['min_ratings']} ratings, by Bayesian average:\n\n{lst}", trace
    if genre or "genre" in q:
        o = call("genre_stats", genre=genre) if genre else call("genre_stats")
        if genre:
            return (f"**{o['genre']}**: {o['movies']} movies and {o['ratings']:,} ratings ({o['share_of_ratings_percent']}% of genre-tagged ratings), "
                    f"mean rating {o['mean_rating']} (rank {o['rank_by_mean_rating']} of 19 genres). Top {o['genre']} movies: "
                    + ", ".join(m["title"] for m in o["top_movies"][:4]) + "."), trace
        g = o["genres_sorted_by_mean_rating"]
        return (f"Highest-rated genres: {', '.join(f'{x['genre']} ({x['mean_rating']})' for x in g[:3])}. Lowest: "
                f"{', '.join(f'{x['genre']} ({x['mean_rating']})' for x in g[-3:])}. The overall mean is {o['overall_mean_rating']}."), trace
    if any(w in q for w in ("how many", "dataset", "sparse", "sparsity", "users", "ratings", "overview", "size", "data")):
        o = call("dataset_overview")
        return (f"The dataset has {o['ratings']:,} ratings from {o['users']} users on {o['movies_in_catalogue']:,} movies ({o['period']}). "
                f"The user-movie matrix is {o['sparsity_percent']}% empty. The mean rating is {o['mean_rating']} and {o['share_ratings_4_or_more_percent']}% of ratings are 4 or higher. "
                f"Users rated between {o['ratings_per_user']['min']} and {o['ratings_per_user']['max']} movies (median {o['ratings_per_user']['median']:.0f})."), trace
    if any(w in q for w in ("me", "my ", "i am", "profile")):
        o = call("visitor_profile")
        if "info" in o:
            return "You haven't rated any movies yet. Rate a few on the Recommend page and ask again.", trace
        return f"You rated {len(o['rated'])} movies and fall into the **{o['segment']['name']}** segment.", trace
    return ("I can answer questions about the dataset, genres, specific movies, the audience segments, the model results, and recommendations. Try one of these:\n\n"
            + "\n".join(f"- {e}" for e in EXAMPLES)), trace
