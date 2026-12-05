"""Movie posters from TMDB, with a coloured placeholder when there is no key or no poster.

MovieLens links.csv gives each movie a tmdbId. With a TMDB key in the secret TMDB_API_KEY
(either the short v3 "API key" or the long v4 "read access token") we ask TMDB for the poster path.
Results are cached, and every failure quietly falls back to a placeholder tile.
"""
import html
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor

IMG_BASE = "https://image.tmdb.org/t/p/"
TILE_COLOURS = ["#7A1C24", "#1F4E79", "#5B3A8C", "#8A5A12", "#1E6B52", "#3D3D4A", "#6B2E4E"]


def _fetch_path(tmdb_id: int, key: str):
    url = f"https://api.themoviedb.org/3/movie/{tmdb_id}"
    headers = {"accept": "application/json"}
    if len(key) > 40:  # v4 read access token
        headers["Authorization"] = f"Bearer {key}"
    else:
        url += f"?api_key={key}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=4) as r:
            return json.load(r).get("poster_path")
    except Exception:
        return None


def poster_paths(tmdb_ids, key, cache: dict):
    """Return {tmdb_id: poster_path or None}. `cache` is a dict kept between reruns."""
    if not key:
        return {}
    todo = [int(t) for t in tmdb_ids if t == t and t is not None and int(t) not in cache]
    if todo:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for t, p in zip(todo, ex.map(lambda t: _fetch_path(t, key), todo)):
                cache[t] = p
    return {int(t): cache.get(int(t)) for t in tmdb_ids if t == t and t is not None}


def poster_html(title: str, path, idx: int, width: int, height: int, badge: str = "") -> str:
    """An <img> poster, or a coloured tile with the title when there is no poster."""
    t = html.escape(title)
    badge_html = f'<span class="cm-badge">{html.escape(badge)}</span>' if badge else ""
    if path:
        size = "w342" if width <= 200 else "w500"
        return (f'<div class="cm-poster" style="width:{width}px;height:{height}px">{badge_html}'
                f'<img src="{IMG_BASE}{size}{path}" alt="Poster of {t}" loading="lazy"></div>')
    colour = TILE_COLOURS[idx % len(TILE_COLOURS)]
    return (f'<div class="cm-poster cm-tile" style="width:{width}px;height:{height}px;background:{colour}">'
            f'{badge_html}<span class="cm-tile-title">{t}</span></div>')
