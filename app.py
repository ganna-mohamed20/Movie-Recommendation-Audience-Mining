"""Movie Recommendation & Audience Mining: Streamlit app.

Run locally:  streamlit run app.py
All recommendations come from the trained models in models/ (built by notebooks/02_models_evaluation.ipynb).
"""
import os
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import html
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "src"))
from app_data import load_project  # noqa: E402
from segments import signature_movies  # noqa: E402

DATA_VERSION = 2  # bump when load_project adds new fields, so the cached copy is rebuilt
from assistant import EXAMPLES, DEFAULT_GEMINI_MODEL, answer_offline, answer_with_gemini, assign_segment  # noqa: E402
from posters import poster_html, poster_paths  # noqa: E402
from whatif import compare, list_stats, recommend_list  # noqa: E402

import base64  # noqa: E402
LOGO_PATH = os.path.join(BASE, "assets", "logo_popcorn.png")  # Microsoft Fluent Emoji 3D, MIT licence (assets/LICENSE-fluentui-emoji.txt)
LOGO_B64 = base64.b64encode(open(LOGO_PATH, "rb").read()).decode() if os.path.exists(LOGO_PATH) else ""
st.set_page_config(page_title="CineMatch: Movie Recommender & Audience Mining", page_icon=LOGO_PATH if LOGO_B64 else "🎬", layout="wide")
if LOGO_B64:  # shows the popcorn at the top-left, also when the sidebar is collapsed
    st.logo(LOGO_PATH, size="large", icon_image=os.path.join(BASE, "assets", "logo_wordmark.png"))

# ---- Cinema Dark look: fonts, cards, posters, and dark charts
ACCENT, GOLD, MUTED = "#E50914", "#FFC24B", "#A0A0AC"
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
html, body, [class*="css"], .stMarkdown, .stButton button { font-family: Inter, system-ui, sans-serif; }
h1 { font-family: 'Bebas Neue', sans-serif !important; font-weight: 400 !important; letter-spacing: 1px; font-size: 3.2rem !important; }
[data-testid="stSidebar"] { border-right: 1px solid #26262E; }
.stButton button { border-radius: 999px; }
.cm-brand { font-family: 'Bebas Neue', sans-serif; font-size: 2.4rem; color: #E50914; line-height: 1; letter-spacing: 1px; }
.cm-brand-row { display: flex; align-items: center; gap: 8px; }
.cm-logo { width: 46px; height: 46px; filter: drop-shadow(0 4px 6px rgba(0,0,0,.5)); }
[data-testid="stSidebarHeader"] [data-testid="stSidebarLogo"], [data-testid="stSidebarHeader"] img[data-testid="stLogo"] { display: none; }
[data-testid="stHeader"] img[data-testid="stHeaderLogo"], [data-testid="stHeaderLogo"] { height: 2.2rem; }
.cm-sub { font-size: .8rem; color: #A0A0AC; margin-bottom: .6rem; }
.cm-hero { background: #1A1A21; border: 1px solid #2A2A33; border-radius: 16px; padding: 24px; display: flex; gap: 28px; margin: .5rem 0 1.5rem; flex-wrap: wrap; }
.cm-hero-info { display: flex; flex-direction: column; gap: 10px; justify-content: center; flex: 1; min-width: 260px; }
.cm-kicker { font-size: .75rem; letter-spacing: 2px; color: #E50914; font-weight: 700; }
.cm-hero-title { font-family: 'Bebas Neue', sans-serif; font-size: 3.6rem; line-height: .95; margin: 0; color: #F2F2F2; letter-spacing: 1px; }
.cm-hero-title span { color: #A0A0AC; font-size: 2.2rem; }
.cm-chip { display: inline-block; border: 1px solid #3A3A46; border-radius: 999px; padding: 4px 12px; font-size: .8rem; margin: 0 6px 6px 0; }
.cm-score { color: #FFC24B; font-weight: 700; font-size: 1.15rem; }
.cm-score small { color: #A0A0AC; font-weight: 400; font-size: .85rem; }
.cm-why { color: #C8C8D2; font-size: .95rem; max-width: 640px; }
.cm-links a { color: #F2F2F2; border: 1px solid #4A4A56; border-radius: 8px; padding: 8px 14px; text-decoration: none; font-size: .85rem; }
.cm-links a:hover { border-color: #E50914; }
.cm-row { display: flex; gap: 16px; flex-wrap: wrap; }
.cm-card { width: 150px; display: flex; flex-direction: column; gap: 5px; }
.cm-card-title { font-size: .85rem; font-weight: 600; line-height: 1.3; color: #F2F2F2; }
.cm-card-meta { font-size: .75rem; color: #A0A0AC; line-height: 1.35; }
.cm-poster { position: relative; border-radius: 8px; overflow: hidden; flex-shrink: 0; background: #1A1A21; }
.cm-poster img { width: 100%; height: 100%; object-fit: cover; display: block; }
.cm-tile { display: flex; align-items: flex-end; padding: 10px; box-sizing: border-box; }
.cm-tile-title { font-family: 'Bebas Neue', sans-serif; font-size: 1.5rem; line-height: 1; color: rgba(255,255,255,.92); }
.cm-badge { position: absolute; top: 8px; right: 8px; background: rgba(0,0,0,.7); color: #FFC24B; border-radius: 6px; padding: 3px 7px; font-size: .75rem; font-weight: 700; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: 4px; width: 100%; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] { padding: 9px 14px; border-radius: 8px; width: 100%; margin: 0; box-sizing: border-box; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child:not([data-testid]) { display: none; }
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] { background: #E50914; }
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p { font-weight: 600; color: #fff; }
[data-testid="stSidebar"] [data-testid="stRadioOption"]:not([data-selected="true"]):hover { background: #24242D; }
.cm-row a, .cm-row a:hover { text-decoration: none !important; color: inherit; }
.cm-muted { font-size: .8rem; color: #A0A0AC; }
.cm-panel-h { font-size: 1rem; font-weight: 600; margin-bottom: .3rem; }
.st-key-cm_panel { background: #1A1A21; border-radius: 16px !important; padding: 8px; }
[class*="st-key-cm_chip_"] { background: #24242D; border-radius: 10px; padding: 4px 6px 4px 6px; }
.cm-chip-row { display: flex; align-items: center; gap: 10px; }
.cm-chip-title { flex: 1; font-size: .85rem; font-weight: 500; line-height: 1.25; }
.cm-chip-star { color: #FFC24B; font-weight: 700; font-size: .85rem; white-space: nowrap; }
.cm-hide { display: none; }
[data-testid="stPopover"] button { border-radius: 999px; }
[data-testid="stExpander"] details { background: #1A1A21; border: 1px solid #2A2A33 !important; border-radius: 12px !important; }
[data-testid="stExpander"] summary:hover { color: #E50914; }
.cm-feature { background: #1A1A21; border: 1px solid #2A2A33; border-radius: 12px; padding: 16px; height: 100%; }
.cm-feature-t { font-weight: 600; margin-bottom: 6px; color: #F2F2F2; }
.cm-banner { background: #1A1A21; border: 1px solid #2A2A33; border-radius: 20px; padding: 22px 26px; display: flex; align-items: center; gap: 20px; margin-bottom: 14px; }
.cm-hero-logo { width: 84px; height: 84px; filter: drop-shadow(0 8px 10px rgba(0,0,0,.5)); }
.cm-banner-title { color: #F2F2F2 !important; font-family: 'Bebas Neue', sans-serif !important; font-size: 3.6rem !important; line-height: .95 !important; padding: 0 !important; margin: 0 !important; font-weight: 400 !important; }
.cm-banner-title b { color: #E50914 !important; font-weight: 400; }
.cm-banner-sub { color: #A0A0AC; font-size: 1rem; margin-top: 6px; }
[class*="st-key-cm_taste_"] { position: relative; }
.cm-taste { margin-bottom: 10px; height: 88px; overflow: hidden; background: #16161C; border: 1px solid #2A2A33; border-radius: 16px; padding: 12px 14px; display: flex; gap: 14px; align-items: center; transition: border-color .15s, background .15s; }
[class*="st-key-cm_taste_"]:hover .cm-taste { border-color: #E50914; background: #1E1E26; }
.cm-taste-on { border-color: #E50914; background: #24242D; }
.cm-taste-posters { display: flex; }
.cm-taste-posters .cm-poster { border-radius: 5px; box-shadow: 0 4px 10px rgba(0,0,0,.5); }
.cm-taste-posters .cm-poster + .cm-poster { margin-left: -16px; }
.cm-taste-t { font-weight: 700; font-size: 1rem; color: #F2F2F2; white-space: nowrap; }
.cm-taste .cm-card-meta { display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
[class*="st-key-cm_taste_"] [data-testid="stElementContainer"]:has(.stButton) { position: absolute !important; inset: 0; z-index: 2; width: 100% !important; height: 100% !important; }
[class*="st-key-cm_taste_"] .stButton, [class*="st-key-cm_taste_"] .stButton > div { position: static; width: 100%; height: 100%; margin: 0; }
[class*="st-key-cm_taste_"] .stButton button { width: 100%; height: 100%; opacity: 0; cursor: pointer; }
.cm-h2 { font-size: 1.15rem; font-weight: 600; margin: .4rem 0 .8rem; }
</style>
""", unsafe_allow_html=True)
_tpl = pio.templates["plotly_dark"]
_tpl.layout.paper_bgcolor = "rgba(0,0,0,0)"
_tpl.layout.plot_bgcolor = "rgba(0,0,0,0)"
_tpl.layout.colorway = [ACCENT, GOLD, "#2EC4B6", "#8B9CFF", "#F78FB3", "#9AD576", "#C8C8D2"]
_tpl.layout.font.family = "Inter, sans-serif"
pio.templates.default = "plotly_dark"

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
def get_data(version: int = DATA_VERSION):
    return load_project(BASE)


D = get_data(DATA_VERSION)
if "signature" not in D.clustering:  # an older cached copy: add the field instead of crashing
    D.clustering["signature"] = signature_movies(D.ratings, D.clustering["user_cluster"])
MOVIES = D.movies
if "ratings" not in st.session_state:
    st.session_state.ratings = {}
D.visitor_ratings = st.session_state.ratings  # lets the assistant see the visitor's ratings

# movies offered in the search box: everything with at least 3 ratings, most popular first
SEARCH = MOVIES[MOVIES.n >= 3].sort_values("n", ascending=False)
LABEL_TO_ID = dict(zip(SEARCH.label, SEARCH.index))


def _secret(name):
    try:
        return st.secrets.get(name) or os.environ.get(name)
    except Exception:
        return os.environ.get(name)


@st.cache_resource
def _poster_cache():
    return {}  # tmdbId -> poster path, shared by all visitors


def posters_for(mids):
    """({movieId: TMDB poster path or None}, last TMDB error or None). Empty when no key is set."""
    tm = {m: MOVIES.at[m, "tmdbId"] for m in mids}
    got, err = poster_paths([t for t in tm.values() if pd.notna(t)], _secret("TMDB_API_KEY"), _poster_cache())
    return {m: got.get(int(t)) if pd.notna(t) else None for m, t in tm.items()}, err


def split_title(label):
    """'Up (2009)' -> ('Up', '2009')."""
    if label.endswith(")") and "(" in label:
        t, y = label.rsplit("(", 1)
        return t.strip(), y[:-1]
    return label, ""


def imdb_link(mid):
    i = MOVIES.at[mid, "imdbId"] if "imdbId" in MOVIES.columns else None
    return f"https://www.imdb.com/title/tt{int(i):07d}/" if pd.notna(i) else None


PRESET_EXAMPLES = {"Family animation fan": "Toy Story, Monsters, Inc.", "Crime & classics fan": "The Godfather, Pulp Fiction",
                   "Sci-fi & action fan": "Star Wars, The Matrix", "Romantic comedy fan": "Groundhog Day, Notting Hill"}
SHORT_PRESET = {"Family animation fan": "Animation", "Crime & classics fan": "Crime classics",
                "Sci-fi & action fan": "Sci-fi action", "Romantic comedy fan": "Rom-com"}


def taste_panel():
    """Top of the Recommend page: quick-start presets, add-a-movie card, your ratings, and settings pills.
    Edits st.session_state.ratings in place and returns (model, n, genres, year_range)."""
    r = st.session_state.ratings
    logo = f'<img src="data:image/png;base64,{LOGO_B64}" alt="" class="cm-hero-logo">' if LOGO_B64 else ""
    st.markdown(f"""<div class="cm-banner">{logo}<div><div class="cm-banner-title">Tonight's <b>picks</b></div>
<div class="cm-banner-sub">Rate a few movies and we'll find what people with your taste loved.</div></div></div>""",
                unsafe_allow_html=True)
    pp, _ = posters_for([m for pr in PRESETS.values() for m in list(pr)[:3]])
    cols = st.columns(len(PRESETS))
    for i, (col, (name, pr)) in enumerate(zip(cols, PRESETS.items())):
        ids = list(pr)[:3]
        thumbs = "".join(poster_html(MOVIES.at[m, "label"], pp.get(m), i + j, 40, 60).replace("cm-tile-title", "cm-hide") for j, m in enumerate(ids))
        examples = PRESET_EXAMPLES.get(name, "")
        active = " cm-taste-on" if r == pr else ""
        with col.container(key=f"cm_taste_{i}"):
            st.markdown(f'<div class="cm-taste{active}"><div class="cm-taste-posters">{thumbs}</div>'
                        f'<div><div class="cm-taste-t">{html.escape(SHORT_PRESET[name])}</div>'
                        f'<div class="cm-card-meta">{html.escape(examples)}</div></div></div>', unsafe_allow_html=True)
            if st.button(f"Use the {SHORT_PRESET[name]} taste", key=f"preset_{name}"):
                r.clear(); r.update(pr); st.rerun()

    with st.container(border=True, key="cm_panel"):
        left, right = st.columns([2, 3], gap="large")
        with left:
            st.markdown('<div class="cm-panel-h">Add a movie you\'ve seen</div>', unsafe_allow_html=True)
            choice = st.selectbox("Search", SEARCH.label, index=None, placeholder="Type a title, e.g. Inception", key="add_search",
                                  help="About 3,500 movies with at least 3 ratings, most popular first.")
            val = st.select_slider("Your rating", options=[x / 2 for x in range(1, 11)], value=4.0, key="add_val",
                                   format_func=lambda v: f"{v:.1f} ★")
            if st.button("Add to my ratings", type="primary", width="stretch", key="add_btn"):
                if not choice:
                    st.warning("Pick a movie first.")
                else:
                    r[LABEL_TO_ID[choice]] = float(val); st.rerun()
        with right:
            h1, h2 = st.columns([3, 1], vertical_alignment="center")
            h1.markdown(f'<div class="cm-panel-h">Your ratings ({len(r)})</div>', unsafe_allow_html=True)
            if r and h2.button("Clear all", key="clear_all", type="tertiary"):
                r.clear(); st.rerun()
            if not r:
                st.markdown('<div class="cm-muted">No ratings yet. Add a movie on the left or pick a quick start above.</div>',
                            unsafe_allow_html=True)
            else:
                paths, _ = posters_for(list(r))
                items = list(r.items())
                for i in range(0, len(items), 2):
                    cols = st.columns(2)
                    for col, (mid, v) in zip(cols, items[i:i + 2]):
                        with col.container(key=f"cm_chip_{mid}"):
                            c1, c2 = st.columns([6, 1], vertical_alignment="center", gap="small")
                            lab = MOVIES.at[mid, "label"]
                            c1.markdown(f'<div class="cm-chip-row">{poster_html(lab, paths.get(mid), i, 32, 48).replace("cm-tile-title", "cm-hide")}'
                                        f'<span class="cm-chip-title">{html.escape(lab)}</span><span class="cm-chip-star">★ {v:.1f}</span></div>',
                                        unsafe_allow_html=True)
                            if c2.button("✕", key=f"rm_{mid}", help=f"Remove {lab}", type="tertiary"):
                                r.pop(mid, None); st.rerun()
                st.caption("To change a rating, add the same movie again with the new stars.")

    # settings as compact pills; each opens a small popover
    ss = st.session_state
    m_now, n_now = ss.get("w_model", "Item-based CF"), int(ss.get("w_n", 10))
    g_now, match_now = ss.get("w_genres", []), ss.get("w_match", "Strong")
    y_lo, y_hi = ss.get("w_y0", 1900), ss.get("w_y1", 2018)
    sc = st.columns([0.6, 1.9, 1.0, 1.3, 1.5, 1.7, 1.4], vertical_alignment="center")
    sc[0].markdown('<div class="cm-muted">Settings</div>', unsafe_allow_html=True)
    with sc[1].popover(f"Model: {m_now}", width="stretch"):
        st.radio("Model", list(MODEL_HELP), index=0, key="w_model", captions=list(MODEL_HELP.values()))
    with sc[2].popover(f"Top {n_now}", width="stretch"):
        st.number_input("How many recommendations", 5, 30, value=10, key="w_n")
    with sc[3].popover("Genres: " + ("All" if not g_now else g_now[0] if len(g_now) == 1 else f"{len(g_now)} picked"), width="stretch"):
        st.multiselect("Only these genres", D.genres, default=[], key="w_genres", placeholder="All genres")
    with sc[4].popover(f"Years: {min(y_lo, y_hi)}–{max(y_lo, y_hi)}", width="stretch"):
        y0, y1 = st.columns(2)
        y0.number_input("From", 1900, 2018, value=1900, key="w_y0")
        y1.number_input("To", 1900, 2018, value=2018, key="w_y1")
    with sc[5].popover(f"Genre match: {match_now}", width="stretch"):
        st.radio("Keep picks close to the genres you like", ["Off", "Some", "Strong"], index=2, key="w_match",
                 captions=["Pure item-based CF ranking", "A light nudge towards your genres",
                           "Mostly your genres (about 8% lower NDCG on held-out users)"])
    sc[6].markdown('<div class="cm-muted" style="text-align:right">Picks update as you change anything</div>', unsafe_allow_html=True)
    lo, hi = sorted((int(ss.w_y0), int(ss.w_y1)))
    return ss.w_model, int(ss.w_n), list(ss.w_genres), (lo, hi), {"Off": 0.0, "Some": 0.3, "Strong": 0.6}[ss.w_match]


def genre_mix(ids, weights=None):
    G = MOVIES.loc[list(ids), D.genres].fillna(0)
    if weights is not None:
        G = G.mul(np.array(weights), axis=0)
    s = G.sum()
    return s / s.sum() if s.sum() else s


# ======================================================================= pages
def page_recommend():
    model, n, genres, yr, match = taste_panel()
    r = st.session_state.ratings
    if not r:
        st.info("Add at least one movie (5 or more gives much better results), or pick a quick start above.")
        return
    if len(r) < 5:
        st.warning(f"You rated {len(r)} movie(s). Our cold-start tests show quality keeps improving up to about 20 ratings, so add a few more if you can.")
    if all(v < 3 for v in r.values()):
        st.warning("All your ratings are low, so the model only knows what you dislike. Add a movie you liked.")
    st.caption(MODEL_HELP[model])

    recs = recommend_list(D, r, model_name=model, n=int(n), genres_only=genres or None,
                          year_range=None if yr == (1900, 2018) else yr, taste_match=match)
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
    mids = list(recs.movieId)
    paths, poster_err = posters_for(mids)
    top, mid0 = rows[0], mids[0]
    t0, y0 = split_title(top["Movie"])
    chips = "".join(f'<span class="cm-chip">{html.escape(g)}</span>' for g in top["Genres"].split(", "))
    score0 = f'★ {top["Predicted rating"]:.1f} <small>predicted for you</small>' if top["Predicted rating"] is not None else ""
    link0 = f'<div class="cm-links"><a href="{top["IMDb"]}" target="_blank">Open on IMDb</a></div>' if top["IMDb"] else ""
    st.markdown(f"""<div class="cm-hero">{poster_html(top["Movie"], paths.get(mid0), 0, 180, 270)}
<div class="cm-hero-info"><div class="cm-kicker">YOUR TOP PICK · {html.escape(model.upper())}</div>
<div class="cm-hero-title">{html.escape(t0)} <span>{html.escape(y0)}</span></div>
<div>{chips}</div><div class="cm-score">{score0}</div>
<div class="cm-why">{html.escape(top["Why"])}. Average {html.escape(top["Avg rating (n)"])}.</div>{link0}</div></div>""",
                unsafe_allow_html=True)
    seg = assign_segment(D, r)
    cards = []
    for i, (row_, mid) in enumerate(zip(rows[1:], mids[1:]), start=1):
        badge = f'★ {row_["Predicted rating"]:.1f}' if row_["Predicted rating"] is not None else ""
        poster = poster_html(row_["Movie"], paths.get(mid), i, 150, 225, badge)
        if row_["IMDb"]:
            poster = f'<a href="{row_["IMDb"]}" target="_blank" title="Open on IMDb">{poster}</a>'
        cards.append(f'<div class="cm-card">{poster}<div class="cm-card-title">{row_["#"]}. {html.escape(row_["Movie"])}</div>'
                     f'<div class="cm-card-meta">{html.escape(row_["Why"])}</div></div>')
    if cards:
        who = f"a {seg['name'].lower()} fan" if seg else "you"
        st.markdown(f'<div class="cm-h2">More for {html.escape(who)}</div><div class="cm-row">{"".join(cards)}</div>',
                    unsafe_allow_html=True)
    if not _secret("TMDB_API_KEY"):
        st.caption("Posters appear once a TMDB API key is added to the app's secrets as TMDB_API_KEY. Until then each movie shows a coloured tile.")
    elif poster_err:
        st.warning(f"Couldn't load posters from TMDB ({poster_err}). Check TMDB_API_KEY in the app's secrets "
                   "(the short API key or the long read access token from themoviedb.org > Settings > API), then reload the page.")
    with st.expander(f"Show the top {len(rows)} as a table"):
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={"IMDb": st.column_config.LinkColumn(display_text="open"),
                                    "Predicted rating": st.column_config.NumberColumn(format="%.1f ⭐")})
    st.caption("Predicted rating = the model's estimate of the stars you would give. With only a few, all-high ratings, item-based CF predictions cluster near 5, so use the order of the list rather than the exact number.")

    seg_label = f" · {seg['name']}" if seg else ""
    with st.expander(f"Your taste profile: genre mix and audience segment{seg_label}", expanded=False):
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
            if seg:
                s = D.clustering["summary"].loc[seg["segment_id"]]
                st.metric("Your audience segment", seg["name"], help="Assigned with the trained K-Means model from the genres of the movies you rated.")
                st.write(f"{int(s['users'])} of 610 MovieLens users are in this segment. See **Audience explorer** for what defines it.")
                top = [MOVIES.at[m, "label"] for m, _ in D.clustering["signature"][seg["segment_id"]] if m not in r][:5]
                st.write("Signature movies of your segment: " + ", ".join(top))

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
    st.title("What-if analysis")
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
        a.markdown("**Before** (your ratings, item-based CF, default settings)")
        a.dataframe(base[["rank", "label"]].rename(columns={"label": "movie"}), hide_index=True, width="stretch")
        b.markdown("**After** your changes (▲▼ = moved up or down, new = not in the first list)")
        mv = mod[["rank", "label", "movieId"]].copy()
        mv["change"] = [("new" if m not in old_rank else ("=" if old_rank[m] == rk else (f"▲{old_rank[m]-rk}" if old_rank[m] > rk else f"▼{rk-old_rank[m]}")))
                        for m, rk in zip(mv.movieId, mv["rank"])]
        b.dataframe(mv[["rank", "change", "label"]].rename(columns={"label": "movie"}), hide_index=True, width="stretch")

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
    st.title("Audience explorer")
    c = D.clustering; s = c["summary"]; names = c["names"]
    st.write("We clustered the 610 MovieLens users by the genres they watch (K-Means, k = 4, on standardised genre shares). "
             "The segments are real but overlap (silhouette 0.117), so treat them as tendencies rather than strict groups.")
    cols = st.columns(len(s))
    for col, (k, row) in zip(cols, s.iterrows()):
        col.metric(names[int(k)], f"{int(row['users'])} users")
        col.caption(f"{row['users'] / s['users'].sum():.0%} of all users · average rating {row['avg rating']:.2f}")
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
                                 marker=dict(size=20, symbol="star", color="#FFC24B", line=dict(color="#0E0E12", width=1)), name="You"))
    st.plotly_chart(fig, width="stretch")
    if seg:
        st.caption(f"The star is you, placed with the same trained model: you are in **{seg['name']}**. Real users rated about 100 movies "
                   "of many genres each. With only a few movies, mostly of the same genres, your profile is more extreme, so the star can sit "
                   "far outside the crowd. Rate more varied movies and it moves in.")
    pick = st.selectbox("Look at one segment", list(names.values()))
    k = [kk for kk, v in names.items() if v == pick][0]
    a, b = st.columns(2)
    l = c["lift"].loc[k].sort_values(ascending=False)
    a.markdown(f"**{pick}** watches more: " + ", ".join(f"{g} ({v:.1f}x)" for g, v in l.head(4).items())
               + "  \nand less: " + ", ".join(f"{g} ({v:.1f}x)" for g, v in l.tail(3).items()))
    a.markdown("**Signature movies of this segment**: rated 3.8 or more on average by this segment, "
               "and watched far more often here than by the average user")
    a.write("\n".join(f"{i+1}. {MOVIES.at[m, 'label']} ({v:.1f}x more often)" for i, (m, v) in enumerate(c["signature"][k])))
    with a.expander("Highest-rated movies in this segment (mostly the same classics in every segment)"):
        st.write("\n".join(f"{i+1}. {MOVIES.at[m, 'label']}" for i, m in enumerate(c["top_by_cluster"][k])))
    like = c["like"].loc[k].sort_values()
    b.plotly_chart(px.bar(like, orientation="h", labels={"value": "rating vs the user's own average", "index": ""},
                          title="How this segment rates each genre (relative to their own average)").update_layout(showlegend=False), width="stretch")


def page_results():
    st.title("How well do the models work?")
    st.write("Evaluated on each user's **latest 20% of ratings**, held out from training. A held-out movie rated 4 or more counts as relevant.")
    res = D.results.drop(columns=[c for c in D.results.columns if "seconds" in c])
    best = "background-color: #1E6B52; color: #ffffff; font-weight: 600"
    st.dataframe(res.style.format("{:.3f}").highlight_max(subset=["Precision@10", "Recall@10", "NDCG@10", "HitRate@10", "Coverage"], props=best)
                 .highlight_min(subset=["RMSE", "MAE"], props=best), width="stretch")
    st.caption("Green = best value in the column. RMSE and MAE: lower is better. Precision, Recall, NDCG, HitRate and Coverage: higher is better.")
    with st.expander("What do these columns mean?"):
        st.markdown("""
- **RMSE / MAE**: how far the predicted stars are from the real stars, on average (0.9 means about 0.9 of a star off).
- **Precision@10**: of the 10 movies recommended, the share the user really rated 4 or more later.
- **Recall@10**: of all the movies the user later rated 4 or more, the share that made the top 10.
- **NDCG@10**: like precision, but a hit at rank 1 counts more than a hit at rank 10. Our main score.
- **HitRate@10**: share of users who got at least one good movie in their top 10.
- **Coverage**: share of the whole catalogue that gets recommended to anyone. Higher = less stuck on the same few movies.
- **Diversity**: how different the genres inside one list are (0 = all the same genre, 1 = all different).
- **Novelty**: how little-known the recommended movies are. Higher = less mainstream.
""")
    a, b = st.columns(2)
    a.plotly_chart(px.bar(res.reset_index(), x="index", y="NDCG@10", title="Ranking quality: NDCG@10 (higher is better)", labels={"index": ""}),
                   width="stretch")
    b.plotly_chart(px.bar(res.reset_index(), x="index", y="RMSE", title="Rating error: RMSE (lower is better, axis starts at 0.8)", labels={"index": ""},
                          range_y=[0.8, 1.05]), width="stretch")
    t = D.tuning
    ib = t[t.model == "Item-based CF"]
    ks = sorted(ib.k.unique())
    st.plotly_chart(px.line(ib, x="k", y="NDCG@10", color=ib.shrink.astype(int).astype(str), markers=True, log_x=True,
                            labels={"color": "shrinkage", "k": "neighbours per movie (k)"},
                            title="Tuning item-based CF on the validation split")
                    .update_xaxes(tickvals=ks, ticktext=[str(int(v)) for v in ks]), width="stretch")
    st.caption("Each line is one shrinkage setting. Shrinkage (10 or 50) lifts NDCG far more than changing the number of neighbours. Chosen: k = 200, shrinkage = 50.")
    st.markdown("""
**Main findings**
- The collaborative filtering models recommend about 60% better than the popularity baseline. Item-based and user-based CF are statistically tied.
- Matrix factorisation predicts ratings best but ranks worse, so the best rating predictor is not the best recommender.
- Shrinking similarities that rest on few shared raters matters more than the number of neighbours.
- New users with 5 ratings get about a third of normal quality, and only the genre model can recommend movies nobody has rated.

Full analysis: `notebooks/02_models_evaluation.ipynb` in the GitHub repository.
""")




@st.cache_resource
def _answer_cache():
    """Answers to first questions, shared across visitors, so repeated example questions are instant."""
    return {}


def page_assistant():
    st.title("Cinema Assistant")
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
    cache = _answer_cache()
    ck = (q.strip().lower(), model) if not history and not any(w in q.lower() for w in ("me", "my ", "i am", "profile")) else None
    with st.status("Looking it up in the movie data...", expanded=False) as status:
        note = ""
        if ck and ck in cache:
            ans, trace = cache[ck]
        elif key:
            try:
                ans, trace = answer_with_gemini(D, q, history, api_key=key, model=model, on_status=lambda t: status.update(label=t))
                if ck:
                    cache[ck] = (ans, trace)
            except Exception as e:  # network/quota/key problems: fall back to the offline router
                ans, trace = answer_offline(D, q)
                note = f"\n\n_(Gemini was unavailable: {type(e).__name__}. This answer came from offline mode.)_"
        else:
            ans, trace = answer_offline(D, q)
        status.update(label="Done", state="complete")
    st.session_state.chat.append({"role": "assistant", "content": ans + note, "trace": trace})
    st.rerun()


def page_about():
    st.title("About CineMatch")
    st.markdown(f"""<div class="cm-why" style="font-size:1.05rem;max-width:760px">
CineMatch helps you decide what to watch next. Tell it a few movies you've seen and how much you liked them,
and it finds films that people with the same taste loved, then tells you why each one was picked.
</div>""", unsafe_allow_html=True)
    st.markdown('<div class="cm-h2" style="margin-top:1.5rem">What you can do</div>', unsafe_allow_html=True)
    feats = [
        ("Get picks", "Rate a few movies or start from a quick-start taste, and get a ranked list with posters and a reason for each pick."),
        ("Play what-if", "Change your ratings or settings, like more variety or a favourite genre, and compare the new list with the old one side by side."),
        ("Explore audiences", "See the four taste groups movie fans fall into, what each group loves, and which group you belong to."),
        ("Ask the assistant", "Ask questions in plain words, like the best sci-fi movies or what fans of a film also enjoy, and get answers from real ratings."),
        ("Check the numbers", "See how accurate each recommendation method is when tested on ratings it has never seen."),
    ]
    cols = st.columns(len(feats))
    for col, (t, d) in zip(cols, feats):
        col.markdown(f'<div class="cm-feature"><div class="cm-feature-t">{t}</div><div class="cm-card-meta">{d}</div></div>',
                     unsafe_allow_html=True)
    st.markdown('<div class="cm-h2" style="margin-top:1.5rem">How it works</div>', unsafe_allow_html=True)
    st.markdown(f"""
- CineMatch learns from **{len(D.ratings):,} ratings** that **{D.ratings.userId.nunique()} movie fans** gave to **{len(MOVIES):,} movies**.
- Its main engine looks for movies that the same people rated alike. If fans of the movies you love also loved another one, that movie moves up your list.
- Your ratings stay in your browser tab only. Nothing is saved or shared after you close it.
- Most of the ratings are from 1996 to 2018, so very new movies may be missing.
""")
    st.markdown("""<div class="cm-card-meta" style="margin-top:2rem;max-width:760px">
Ratings data: MovieLens, GroupLens Research (F. M. Harper and J. A. Konstan, 2015, ACM TiiS 5(4)).<br>
Movie posters: <a href="https://www.themoviedb.org" target="_blank">TMDB</a>. This product uses the TMDB API but is not endorsed or certified by TMDB.<br>
Popcorn logo: Microsoft Fluent Emoji (MIT licence).
</div>""", unsafe_allow_html=True)


PAGES = {"🎬 Recommend": page_recommend, "🔀 What-if": page_whatif, "👥 Audience explorer": page_audiences,
         "📊 Model results": page_results, "🤖 Cinema Assistant": page_assistant, "ℹ️ About": page_about}
with st.sidebar:
    logo = f'<img src="data:image/png;base64,{LOGO_B64}" alt="" class="cm-logo">' if LOGO_B64 else ""
    st.markdown(f'<div class="cm-brand-row">{logo}<div class="cm-brand">CINEMATCH</div></div>'
                '<div class="cm-sub">Find your next favourite movie</div>', unsafe_allow_html=True)
    page = st.radio("Go to", list(PAGES), label_visibility="collapsed")
PAGES[page]()
