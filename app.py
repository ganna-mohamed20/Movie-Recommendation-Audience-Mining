"""Movie Recommendation & Audience Mining: Streamlit app.

Run locally:  streamlit run app.py
All recommendations come from the trained models in models/ (built by notebooks/02_models_evaluation.ipynb).
"""
import os
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "src"))
from app_data import load_project  # noqa: E402
from assistant import EXAMPLES, DEFAULT_GEMINI_MODEL, answer_offline, answer_with_gemini, assign_segment  # noqa: E402
from whatif import compare, list_stats, recommend_list  # noqa: E402

st.set_page_config(page_title="Movie Recommender & Audience Mining", page_icon="🎬", layout="wide")

MODEL_HELP = {
    "Item-based CF": "Recommends movies that people rated similarly to the ones you liked. Best ranking quality in our tests (NDCG@10 0.111).",
    "User-based CF": "Finds the 40 users whose ratings look most like yours and recommends what they liked (NDCG@10 0.108).",
    "Matrix factorisation (SVD)": "Learns 30 hidden taste factors for every user and movie. Most accurate rating predictions (RMSE 0.891).",
    "Genre content": "Matches movie genres to the genres you rated highly. Can recommend movies nobody has rated yet.",
    "Popularity": "Not personalised: the best-rated movies overall (Bayesian average). Our baseline.",
}
PRESETS = {
    "Family animation fan": {1: 5, 2355: 4.5, 4886: 5, 6377: 4.5, 8961: 5, 588: 4},
    "Crime & classics fan": {858: 5, 1221: 5, 296: 4.5, 1213: 5, 111: 4.5, 1252: 4},
    "Sci-fi & action fan": {260: 5, 1196: 5, 2571: 5, 1240: 4.5, 589: 4.5, 1210: 4},
    "Romantic comedy fan": {1265: 5, 2671: 4.5, 539: 4.5, 357: 4, 1721: 4, 2424: 4.5},
}


@st.cache_resource(show_spinner="Loading data and trained models...")
def get_data():
    return load_project(BASE)


D = get_data()
MOVIES = D.movies
if "ratings" not in st.session_state:
    st.session_state.ratings = {}
D.visitor_ratings = st.session_state.ratings  # lets the assistant see the visitor's ratings

# movies offered in the search box: everything with at least 3 ratings, most popular first
SEARCH = MOVIES[MOVIES.n >= 3].sort_values("n", ascending=False)
LABEL_TO_ID = dict(zip(SEARCH.label, SEARCH.index))


def imdb_link(mid):
    i = MOVIES.at[mid, "imdbId"] if "imdbId" in MOVIES.columns else None
    return f"https://www.imdb.com/title/tt{int(i):07d}/" if pd.notna(i) else None


def ratings_editor(key_prefix: str):
    """Add/remove/change the visitor's ratings. Returns nothing; edits st.session_state.ratings in place."""
    r = st.session_state.ratings
    c1, c2, c3 = st.columns([5, 2, 1])
    choice = c1.selectbox("Search a movie", [""] + list(SEARCH.label), key=f"{key_prefix}_search",
                          help="About 3,500 movies with at least 3 ratings, most popular first. Start typing to search.")
    val = c2.select_slider("Your rating", options=[x / 2 for x in range(1, 11)], value=4.0, key=f"{key_prefix}_val")
    c3.write(""); c3.write("")
    if c3.button("Add", key=f"{key_prefix}_add", width="stretch"):
        if not choice:
            st.warning("Pick a movie first.")
        else:
            r[LABEL_TO_ID[choice]] = float(val); st.rerun()
    st.caption("Or start from an example profile:")
    cols = st.columns(len(PRESETS) + 1)
    for col, (name, pr) in zip(cols, PRESETS.items()):
        if col.button(name, key=f"{key_prefix}_{name}", width="stretch"):
            r.clear(); r.update(pr); st.rerun()
    if cols[-1].button("Clear all", key=f"{key_prefix}_clear", width="stretch"):
        r.clear(); st.rerun()
    if r:
        df = pd.DataFrame({"movie": [MOVIES.at[m, "label"] for m in r], "your rating": list(r.values()), "remove": False}, index=list(r))
        ed = st.data_editor(df, key=f"{key_prefix}_editor", width="stretch", hide_index=True,
                            column_config={"movie": st.column_config.TextColumn(disabled=True),
                                           "your rating": st.column_config.NumberColumn(min_value=0.5, max_value=5.0, step=0.5),
                                           "remove": st.column_config.CheckboxColumn()})
        changed = False
        for mid, row in zip(df.index, ed.itertuples()):
            if row.remove:
                r.pop(mid, None); changed = True
            elif float(row._2) != r.get(mid):
                r[mid] = float(row._2); changed = True
        if changed:
            st.rerun()


def genre_mix(ids, weights=None):
    G = MOVIES.loc[list(ids), D.genres].fillna(0)
    if weights is not None:
        G = G.mul(np.array(weights), axis=0)
    s = G.sum()
    return s / s.sum() if s.sum() else s


# ======================================================================= pages
def page_recommend():
    st.title("🎬 Get movie recommendations")
    st.write("Rate a few movies you know. The app runs the trained recommender on your ratings and explains each pick.")
    ratings_editor("rec")
    r = st.session_state.ratings
    if not r:
        st.info("Add at least one movie (5 or more gives much better results), or click an example profile above.")
        return
    if len(r) < 5:
        st.warning(f"You rated {len(r)} movie(s). Our cold-start tests show quality keeps improving up to about 20 ratings, so add a few more if you can.")
    if all(v < 3 for v in r.values()):
        st.warning("All your ratings are low, so the model only knows what you dislike. Add a movie you liked.")

    st.divider()
    s1, s2, s3, s4 = st.columns([2, 1, 2, 2])
    model = s1.selectbox("Model", list(MODEL_HELP), help="\n\n".join(f"**{k}**: {v}" for k, v in MODEL_HELP.items()))
    n = s2.number_input("How many", 5, 30, 10)
    genres = s3.multiselect("Only these genres (optional)", D.genres)
    yr = s4.slider("Release years", 1900, 2018, (1900, 2018))
    st.caption(MODEL_HELP[model])

    recs = recommend_list(D, r, model_name=model, n=int(n), genres_only=genres or None,
                          year_range=None if yr == (1900, 2018) else yr)
    if recs.empty:
        st.error("No movies match these filters. Try fewer genres or a wider year range.")
        return
    ib = D.models["Item-based CF"]
    preds = D.models[model].predict_for(r, recs.movieId.values) if model != "Popularity" else recs["mean"].values
    rows = []
    for (_, row), p in zip(recs.iterrows(), preds):
        mid = row.movieId
        if model == "Item-based CF":
            why = ib.explain(r, mid, 2)
            reason = "Because you liked " + " and ".join(MOVIES.at[b, "label"] for b, _, _ in why) if why else "Similar to your highly rated movies"
        elif model == "Genre content":
            liked = {g for m, v in r.items() if v >= 3.5 for g in D.genres if MOVIES.at[m, g] == 1}
            match = [g for g in D.genres if MOVIES.at[mid, g] == 1 and g in liked]
            reason = "Matches genres you like: " + ", ".join(match) if match else "Close to your genre profile"
        elif model == "User-based CF":
            reason = "Rated highly by users whose ratings resemble yours"
        elif model == "Popularity":
            reason = f"Rated {row['mean']:.2f} on average by {int(row.n)} users"
        else:
            reason = "Fits your taste factors learned by matrix factorisation"
        rows.append({"#": row["rank"], "Movie": row.label, "Genres": row.genres.replace("|", ", "),
                     "Predicted rating": round(float(p), 1) if pd.notna(p) else None,
                     "Avg rating (n)": f"{row['mean']:.2f} ({int(row.n)})" if pd.notna(row["mean"]) else "no ratings yet",
                     "Why": reason, "IMDb": imdb_link(mid)})
    st.subheader(f"Top {len(rows)} for you ({model})")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"IMDb": st.column_config.LinkColumn(display_text="open"),
                                "Predicted rating": st.column_config.NumberColumn(format="%.1f ⭐")})
    st.caption("Predicted rating = the model's estimate of the stars you would give. With only a few, all-high ratings, item-based CF predictions cluster near 5, so use the order of the list rather than the exact number.")

    c1, c2 = st.columns([3, 2])
    with c1:
        mine = genre_mix(list(r), [v - 2.5 if v > 2.5 else 0 for v in r.values()])
        theirs = genre_mix(recs.movieId)
        gdf = pd.DataFrame({"Movies you liked": mine, "Recommendations": theirs}).fillna(0)
        gdf = gdf[(gdf.sum(axis=1) > 0)].sort_values("Movies you liked", ascending=False)
        fig = px.bar(gdf.reset_index().melt(id_vars="index"), x="index", y="value", color="variable", barmode="group",
                     labels={"index": "", "value": "share of genre labels", "variable": ""}, title="Genre mix: your likes vs your recommendations")
        st.plotly_chart(fig, width="stretch")
    with c2:
        seg = assign_segment(D, r)
        if seg:
            s = D.clustering["summary"].loc[seg["segment_id"]]
            st.metric("Your audience segment", seg["name"], help="Assigned with the trained K-Means model from the genres of the movies you rated.")
            st.write(f"{int(s['users'])} of 610 MovieLens users are in this segment. See **Audience explorer** for what defines it.")
            top = [MOVIES.at[m, "label"] for m in D.clustering["top_by_cluster"][seg["segment_id"]][:5] if m not in r]
            st.write("Favourites in your segment: " + ", ".join(top))

    with st.expander("🔎 Find movies similar to one movie (item-based CF)"):
        pick = st.selectbox("Movie", list(SEARCH.label[:2000]), key="sim_pick")
        ids, sims = ib.similar_movies(LABEL_TO_ID[pick], 10)
        if len(ids):
            sdf = pd.DataFrame({"movie": [MOVIES.at[i, "label"] for i in ids], "similarity": sims})
            st.plotly_chart(px.bar(sdf[::-1], x="similarity", y="movie", orientation="h", title=f"Most similar to {pick}"), width="stretch")
            st.caption("Similarity = adjusted cosine of user ratings, shrunk when few users rated both movies.")
        else:
            st.write("Not enough ratings to compute similarities for this movie.")


def page_whatif():
    st.title("🔀 What-if analysis")
    st.write("Change your inputs or the model settings and see how the **same trained model** changes its recommendations. "
             "The left list uses your current ratings and default settings; the right list uses your changes.")
    r = st.session_state.ratings
    if not r:
        st.info("You haven't rated anything yet, so the example profile 'Family animation fan' is loaded.")
        r.update(PRESETS["Family animation fan"])

    scen = st.radio("Start from a scenario", ["Custom", "1. I actually disliked one of my movies", "2. Show me more variety",
                                               "3. Hide the blockbusters", "4. Fewer neighbours in the model"], horizontal=True)
    ids = list(r)
    labels = {m: MOVIES.at[m, "label"] for m in ids}
    st.divider()
    left, right = st.columns([1, 2])
    with left:
        st.subheader("Change...")
        new_r = dict(r)
        target = st.selectbox("One of your ratings", ids, format_func=lambda m: labels[m],
                              index=0)
        default_val = 0.5 if scen.startswith("1.") else r[target]
        nv = st.select_slider(f"New rating for {labels[target]}", options=[x / 2 for x in range(0, 11)], value=default_val,
                              format_func=lambda x: "remove it" if x == 0 else f"{x} ★")
        if nv == 0:
            new_r.pop(target)
        else:
            new_r[target] = nv
        add = st.selectbox("Add a movie (optional)", [""] + list(SEARCH.label[:3000]))
        if add:
            new_r[LABEL_TO_ID[add]] = st.select_slider("its rating", options=[x / 2 for x in range(1, 11)], value=5.0)
        model = st.selectbox("Model", list(MODEL_HELP), index=0)
        k = st.slider("Neighbours per movie (item-based CF only)", 5, 200, 20 if scen.startswith("4.") else 200, 5,
                      disabled=model != "Item-based CF", help="The tuned value is 200. Fewer neighbours = each recommendation rests on fewer, closer movies.")
        div = st.slider("Variety (MMR re-ranking)", 0.0, 0.9, 0.6 if scen.startswith("2.") else 0.0, 0.1,
                        help="0 = pure relevance. Higher values pick each next movie to be relevant AND different in genre from those already picked.")
        boost_g = st.multiselect("Boost genres", D.genres)
        boost = st.slider("Boost strength", 0.0, 3.0, 1.0, 0.5, disabled=not boost_g)
        hide = st.slider("Hide the N most-rated movies", 0, 300, 100 if scen.startswith("3.") else 0, 25)
        n = st.number_input("List length", 5, 20, 10)
    if not new_r:
        right.error("You removed all your ratings, so there is nothing to base recommendations on.")
        return
    base = recommend_list(D, r, "Item-based CF", n=int(n))
    mod = recommend_list(D, new_r, model, n=int(n), k=k if model == "Item-based CF" else None, diversity=div,
                         genre_boost={g: boost for g in boost_g}, exclude_top_popular=hide)
    with right:
        if mod.empty:
            st.error("No movies left after these settings. Relax a filter.")
            return
        cmp_ = compare(base, mod)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Movies kept", cmp_["kept"]); m2.metric("New movies", cmp_["new"]); m3.metric("Dropped", cmp_["dropped"])
        sb, sm = list_stats(D, base), list_stats(D, mod)
        m4.metric("Genre diversity", sm["diversity"], round(sm["diversity"] - sb["diversity"], 3))
        a, b = st.columns(2)
        old_rank = dict(zip(base.movieId, base["rank"]))
        a.markdown("**Original** (your ratings, item-based CF, default settings)")
        a.dataframe(base[["rank", "label"]].rename(columns={"label": "movie"}), hide_index=True, width="stretch")
        b.markdown("**Modified**")
        mv = mod[["rank", "label", "movieId"]].copy()
        mv["change"] = [("new" if m not in old_rank else ("=" if old_rank[m] == rk else (f"▲{old_rank[m]-rk}" if old_rank[m] > rk else f"▼{rk-old_rank[m]}")))
                        for m, rk in zip(mv.movieId, mv["rank"])]
        b.dataframe(mv[["rank", "label", "change"]].rename(columns={"label": "movie"}), hide_index=True, width="stretch")

        gm = pd.DataFrame({"Original": genre_mix(base.movieId), "Modified": genre_mix(mod.movieId)}).fillna(0)
        gm = gm[gm.sum(axis=1) > 0].sort_values("Original", ascending=False)
        st.plotly_chart(px.bar(gm.reset_index().melt(id_vars="index"), x="index", y="value", color="variable", barmode="group",
                               labels={"index": "", "value": "share of genre labels", "variable": ""}, title="Genre mix before and after"),
                        width="stretch")
        stats = pd.DataFrame({"Original": sb, "Modified": sm})
        st.dataframe(stats, width="stretch")
    st.info("**How to read this:** the changes show how the model responds to its inputs, not why people like movies. "
            "A model's prediction does not establish causation.")
    with st.expander("What each scenario demonstrates"):
        st.markdown("""
1. **Disliked one of my movies**: dropping a rating to 0.5 turns that movie into negative evidence. Movies similar to it fall down or out of the list.
2. **More variety**: MMR re-ranking swaps near-duplicates (several sequels from one franchise) for movies from other genres. Diversity goes up, and the top picks usually stay.
3. **Hide the blockbusters**: removing the 100 most-rated movies shows how much the model depends on popular titles (the popularity bias in notebook 2, section 6).
4. **Fewer neighbours**: with k=20 each movie only "knows" its 20 closest neighbours, so the list rests on fewer, stronger links and changes noticeably.
""")


def page_audiences():
    st.title("👥 Audience explorer")
    c = D.clustering; s = c["summary"]; names = c["names"]
    st.write("We clustered the 610 MovieLens users by the genres they watch (K-Means, k = 4, on standardised genre shares). "
             "The segments are real but overlap (silhouette 0.117), so treat them as tendencies rather than strict groups.")
    cols = st.columns(len(s))
    for col, (k, row) in zip(cols, s.iterrows()):
        col.metric(names[int(k)], f"{int(row['users'])} users", f"avg rating {row['avg rating']:.2f}", delta_color="off")
    lift = np.log2(c["lift"].rename(index=names))
    fig = px.imshow(lift, color_continuous_scale="RdBu_r", zmin=-2, zmax=2, aspect="auto",
                    labels={"color": "log2 lift"}, title="What each segment watches more (red) or less (blue) than the average user")
    st.plotly_chart(fig, width="stretch")
    pc = c["pca_coords"].copy(); pc["segment"] = pd.Series(c["user_cluster"]).map(names)
    fig = px.scatter(pc, x="PC1", y="PC2", color="segment", opacity=0.6, title="Users projected on 2 principal components")
    seg = assign_segment(D, st.session_state.ratings) if st.session_state.ratings else None
    if seg:
        ids = [m for m in st.session_state.ratings]
        share = D.movies.loc[ids, D.genres].sum() / len(ids)
        x = pd.DataFrame([share.values], columns=[f"share_{g}" for g in D.genres])[c["feature_cols"]]
        p = c["pca"].transform(c["scaler"].transform(x))[0]
        fig.add_trace(go.Scatter(x=[p[0]], y=[p[1]], mode="markers+text", text=["You"], textposition="top center",
                                 marker=dict(size=18, symbol="star", color="black"), name="You"))
    st.plotly_chart(fig, width="stretch")
    pick = st.selectbox("Look at one segment", list(names.values()))
    k = [kk for kk, v in names.items() if v == pick][0]
    a, b = st.columns(2)
    l = c["lift"].loc[k].sort_values(ascending=False)
    a.markdown(f"**{pick}** watches more: " + ", ".join(f"{g} ({v:.1f}x)" for g, v in l.head(4).items())
               + "  \nand less: " + ", ".join(f"{g} ({v:.1f}x)" for g, v in l.tail(3).items()))
    a.markdown("**Top-rated movies in this segment** (Bayesian average, at least 10 ratings)")
    a.write("\n".join(f"{i+1}. {MOVIES.at[m, 'label']}" for i, m in enumerate(c["top_by_cluster"][k])))
    like = c["like"].loc[k].sort_values()
    b.plotly_chart(px.bar(like, orientation="h", labels={"value": "rating vs the user's own average", "index": ""},
                          title="How this segment rates each genre (relative to their own average)"), width="stretch")


def page_results():
    st.title("📊 How well do the models work?")
    st.write("Evaluated on each user's **latest 20% of ratings**, held out from training. A held-out movie rated 4 or more counts as relevant.")
    res = D.results.drop(columns=[c for c in D.results.columns if "seconds" in c])
    st.dataframe(res.style.format("{:.3f}").highlight_max(subset=["Precision@10", "Recall@10", "NDCG@10", "HitRate@10", "Coverage"], color="#c6efce")
                 .highlight_min(subset=["RMSE", "MAE"], color="#c6efce"), width="stretch")
    a, b = st.columns(2)
    a.plotly_chart(px.bar(res.reset_index(), x="index", y="NDCG@10", title="Ranking quality: NDCG@10 (higher is better)", labels={"index": ""}),
                   width="stretch")
    b.plotly_chart(px.bar(res.reset_index(), x="index", y="RMSE", title="Rating error: RMSE (lower is better)", labels={"index": ""},
                          range_y=[0.8, 1.05]), width="stretch")
    t = D.tuning
    ib = t[t.model == "Item-based CF"]
    st.plotly_chart(px.line(ib, x="k", y="NDCG@10", color=ib.shrink.astype(str), markers=True, log_x=True,
                            labels={"color": "shrinkage"}, title="Tuning item-based CF on the validation split"), width="stretch")
    st.markdown("""
**Main findings**
- The collaborative filtering models recommend about 60% better than the popularity baseline. Item-based and user-based CF are statistically tied.
- Matrix factorisation predicts ratings best but ranks worse, so the best rating predictor is not the best recommender.
- Shrinking similarities that rest on few shared raters matters more than the number of neighbours.
- New users with 5 ratings get about a third of normal quality, and only the genre model can recommend movies nobody has rated.

Full analysis: `notebooks/02_models_evaluation.ipynb` in the GitHub repository.
""")


def _secret(name):
    try:
        return st.secrets.get(name) or os.environ.get(name)
    except Exception:
        return os.environ.get(name)


def page_assistant():
    st.title("🤖 Data mining assistant")
    key = _secret("GEMINI_API_KEY")
    model = _secret("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
    if key:
        st.caption(f"Mode: **Google Gemini** ({model}) with function calling over the project's real data. Every answer shows the tool calls it used.")
    else:
        st.caption("Mode: **offline** (no GEMINI_API_KEY configured). Questions are routed to the same data tools by keywords. "
                   "Add the key in the app's secrets to enable free-form questions.")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    cols = st.columns(4)
    clicked = None
    for i, ex in enumerate(EXAMPLES[:8]):
        if cols[i % 4].button(ex, key=f"ex{i}", width="stretch"):
            clicked = ex
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("trace"):
                with st.expander(f"Evidence: {len(m['trace'])} tool call(s)"):
                    for t in m["trace"]:
                        st.markdown(f"**{t['tool']}** `{t['input']}`"); st.json(t["output"], expanded=False)
    q = st.chat_input("Ask about the dataset, genres, a movie, the segments, the models...") or clicked
    if not q:
        return
    if len(q) > 500:
        st.error("Please keep questions under 500 characters."); return
    st.session_state.chat.append({"role": "user", "content": q})
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat[:-1]][-6:]
    with st.spinner("Looking it up in the project data..."):
        note = ""
        if key:
            try:
                ans, trace = answer_with_gemini(D, q, history, api_key=key, model=model)
            except Exception as e:  # network/quota/key problems: fall back to the offline router
                ans, trace = answer_offline(D, q)
                note = f"\n\n_(Gemini was unavailable: {type(e).__name__}. This answer came from offline mode.)_"
        else:
            ans, trace = answer_offline(D, q)
    st.session_state.chat.append({"role": "assistant", "content": ans + note, "trace": trace})
    st.rerun()


def page_about():
    st.title("ℹ️ About this project")
    st.markdown(f"""
**AIE323 Data Mining, Project 5: Movie Recommendation & Audience Mining**

- **Data:** MovieLens *ml-latest-small* (GroupLens Research): {len(D.ratings):,} ratings by {D.ratings.userId.nunique()} users on {len(MOVIES):,} movies, 1996 to 2018.
- **Models:** popularity baseline, genre content-based, user-based and item-based collaborative filtering, matrix factorisation (all in `src/recsys.py`), and K-Means audience segmentation.
- **Evaluation:** per-user temporal hold-out (latest 20% of each user's ratings), tuned on a separate validation split.
- **Bonus features:** the what-if simulator re-runs the real models with your changes, and the assistant answers only from the project's data through tool calls.

**Limitations:** recommendations reflect the tastes of 610 MovieLens users, mostly from 1996 to 2018, so recent movies are thin. Movies with no ratings can only be found by the genre model. Predictions show associations in the data, not causes.

Dataset citation: F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM TiiS 5, 4: 19:1-19:19.
""")


PAGES = {"🎬 Recommend": page_recommend, "🔀 What-if": page_whatif, "👥 Audience explorer": page_audiences,
         "📊 Model results": page_results, "🤖 Assistant": page_assistant, "ℹ️ About": page_about}
with st.sidebar:
    st.header("🎬 Movie Recommender")
    page = st.radio("Go to", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption(f"You have rated **{len(st.session_state.ratings)}** movie(s).")
    st.caption("Data: MovieLens ml-latest-small. Models trained in notebooks/02.")
PAGES[page]()
