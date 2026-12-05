"""Movie posters from TMDB, with a coloured placeholder when there is no key or no poster.

MovieLens links.csv gives each movie a tmdbId. With a TMDB key in the secret TMDB_API_KEY
(either the short v3 "API key" or the long v4 "read access token") we ask TMDB for the poster path.
Successful lookups are cached; failed ones are retried on the next run and the last error is
reported so the app can show what went wrong.
"""
import html
import json
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

IMG_BASE = "https://image.tmdb.org/t/p/"
TILE_COLOURS = ["#7A1C24", "#1F4E79", "#5B3A8C", "#8A5A12", "#1E6B52", "#3D3D4A", "#6B2E4E"]
_MISSING = ""  # cached marker: TMDB answered, but the movie has no poster


def clean_key(key) -> str:
    """Strip spaces, quotes and a pasted 'Bearer ' prefix from the secret."""
    k = str(key or "").strip().strip('"').strip("'").strip()
    if k.lower().startswith("bearer "):
        k = k[7:].strip()
    return k


def _fetch_path(tmdb_id: int, key: str):
    """Return (poster_path or _MISSING, None) on success, or (None, error text) on failure."""
    url = f"https://api.themoviedb.org/3/movie/{tmdb_id}"
    headers = {"accept": "application/json", "User-Agent": "Mozilla/5.0 (compatible; CineMatch student app)"}
    if len(key) > 40 or key.startswith("eyJ"):  # v4 read access token (a JWT)
        headers["Authorization"] = f"Bearer {key}"
    else:
        url += f"?api_key={key}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=6) as r:
            return (json.load(r).get("poster_path") or _MISSING), None
    except urllib.error.HTTPError as e:
        if e.code == 404:  # TMDB doesn't know this id: no poster, not an error
            return _MISSING, None
        try:
            msg = json.load(e).get("status_message", "")
        except Exception:
            msg = ""
        return None, f"HTTP {e.code} {msg}".strip()
    except Exception as e:  # network, timeout, DNS
        return None, f"{type(e).__name__}: {e}"


def poster_paths(tmdb_ids, key, cache: dict):
    """Return ({tmdb_id: poster_path or None}, last error or None). `cache` keeps successful lookups."""
    key = clean_key(key)
    if not key:
        return {}, None
    ids = [int(t) for t in tmdb_ids if t is not None and t == t]
    todo = [t for t in dict.fromkeys(ids) if t not in cache]
    error = None
    if todo:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for t, (p, err) in zip(todo, ex.map(lambda t: _fetch_path(t, key), todo)):
                if err:
                    error = err
                else:
                    cache[t] = p
    return {t: (cache.get(t) or None) for t in ids}, error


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
