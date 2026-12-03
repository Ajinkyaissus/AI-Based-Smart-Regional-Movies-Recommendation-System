# ============================================================
# app.py — CineMatch AI Backend
# 2-Phase Engine:
#   Phase 1 = Basic (instant load, genre+overview TF-IDF)
#   Phase 2 = Enriched (background, adds Director>Genre>Cast>Keywords)
# ============================================================

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import requests
import pandas as pd
import re
import time
import os
import pickle
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rapidfuzz import process as rfuzz
import warnings
warnings.filterwarnings('ignore')

import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from mlops.registry import ModelRegistry
except Exception:
    ModelRegistry = None

SERVER_START_TIME = time.time()

app = Flask(__name__)
CORS(app)


@app.after_request
def add_pna_headers(response):
    """Allow Private Network Access from HTTPS origins (e.g., GitHub Pages) to localhost."""
    response.headers.setdefault("Access-Control-Allow-Private-Network", "true")
    return response

TMDB_API_KEY = "8878878698d6b72276c83cdea3ba0758"
BASE_URL      = "https://api.tmdb.org/3"

# Setup requests.Session with connection pooling
session = requests.Session()
adapter = requests.adapters.HTTPAdapter(pool_connections=100, pool_maxsize=100)
session.mount('https://', adapter)
session.mount('http://', adapter)

# Two separate cache files (v2 with title tags and improved accuracy)
BASIC_PKL    = os.path.join(os.path.dirname(__file__), "movie_db_basic_v2.pkl")
ENRICHED_PKL = os.path.join(os.path.dirname(__file__), "movie_db_enriched_v2.pkl")

# Global state (protected by a lock for safe swap)
_lock       = threading.Lock()
df          = None
cosine_sim  = None
engine_phase = "not_ready"   # "basic" or "enriched"


# ============================================================
# HELPERS
# ============================================================

def fetch_movies(language_code, language_name, pages=5):
    movies = []
    
    def fetch_page(page):
        url = (
            f"{BASE_URL}/discover/movie"
            f"?api_key={TMDB_API_KEY}"
            f"&with_original_language={language_code}"
            f"&sort_by=popularity.desc&page={page}"
        )
        try:
            resp = session.get(url, timeout=10)
            if resp.status_code != 200:
                return []
            page_movies = []
            for m in resp.json().get('results', []):
                page_movies.append({
                    'id':             m.get('id'),
                    'title':          m.get('title', ''),
                    'original_title': m.get('original_title', ''),
                    'overview':       m.get('overview', ''),
                    'vote_average':   m.get('vote_average', 0),
                    'release_date':   m.get('release_date', ''),
                    'poster_path':    m.get('poster_path', ''),
                    'genre_ids':      m.get('genre_ids', []),
                    'language':       language_name,
                    'lang_code':      language_code,
                    'director':       '',
                })
            return page_movies
        except Exception:
            return []

    with ThreadPoolExecutor(max_workers=min(pages, 20)) as executor:
        futures = [executor.submit(fetch_page, p) for p in range(1, pages + 1)]
        for future in as_completed(futures):
            movies.extend(future.result())

    print(f"  Fetched {len(movies)} {language_name} movies")
    return movies


def clean_text(text):
    if not text:
        return ''
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\u0900-\u097F\u0C80-\u0CFF ]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


def name_token(name):
    return name.strip().lower().replace(' ', '_')


def build_basic_tags(row, genre_map):
    """Fast tags: title + genre + overview (no API calls needed)."""
    title    = clean_text(row.get('title', ''))
    orig     = clean_text(row.get('original_title', ''))
    genres   = ' '.join([clean_text(genre_map.get(gid, '')) for gid in row['genre_ids']])
    overview = clean_text(row['overview'])
    lang     = row['language'].lower()
    return f"{title} {title} {orig} {genres} {genres} {overview} {lang}".strip()


def build_enriched_tags(row, details_map, genre_map):
    """Priority-weighted tags: Title×3 > Director×5 > Genre×3 > Cast×2 > Keywords×2 > Overview."""
    mid = row['id']
    det = details_map.get(mid, {'directors': [], 'cast': [], 'keywords': []})

    title_str     = ' '.join([clean_text(row.get('title', ''))] * 3)
    orig_str      = ' '.join([clean_text(row.get('original_title', ''))] * 2)
    directors_str = ' '.join([name_token(d) for d in det['directors']] * 5)
    genres_str    = ' '.join([name_token(genre_map.get(g, '')) for g in row['genre_ids'] if genre_map.get(g)] * 3)
    cast_str      = ' '.join([name_token(c) for c in det['cast'][:3]] * 2)
    kw_str        = ' '.join([name_token(k) for k in det['keywords'][:10]] * 2)
    overview_str  = clean_text(row['overview'])
    lang_str      = row['language'].lower()

    return f"{title_str} {orig_str} {directors_str} {genres_str} {cast_str} {kw_str} {overview_str} {lang_str}".strip()


def fetch_movie_details(movie_id):
    try:
        url = (
            f"{BASE_URL}/movie/{movie_id}"
            f"?api_key={TMDB_API_KEY}"
            f"&append_to_response=credits,keywords"
        )
        resp = session.get(url, timeout=10)
        if resp.status_code == 200:
            data     = resp.json()
            directors = [p['name'] for p in data.get('credits', {}).get('crew', []) if p.get('job') == 'Director']
            cast      = [p['name'] for p in data.get('credits', {}).get('cast', [])[:5]]
            keywords  = [k['name'] for k in data.get('keywords', {}).get('keywords', [])[:10]]
            return movie_id, directors, cast, keywords
    except Exception:
        pass
    return movie_id, [], [], []


def compute_tfidf(tags_series, max_features=10000):
    tfidf  = TfidfVectorizer(max_features=max_features, stop_words='english', ngram_range=(1, 2))
    matrix = tfidf.fit_transform(tags_series)
    return cosine_similarity(matrix, matrix)


# ============================================================
# PHASE 1 — BASIC ENGINE (runs at startup, seconds)
# ============================================================

def build_basic_engine():
    global df, cosine_sim, engine_phase

    with _lock:
        if engine_phase != "not_ready" and df is not None and cosine_sim is not None:
            return

    # 1. Try loading from MLOps Model Registry
    if ModelRegistry is not None:
        try:
            reg = ModelRegistry()
            latest = reg.load_latest_model()
            if latest and latest.get("df") is not None and latest.get("cosine_sim") is not None:
                with _lock:
                    df, cosine_sim, engine_phase = latest["df"], latest["cosine_sim"], "enriched"
                print(f"[MLOps Registry] Successfully loaded registered model! {len(df)} movies indexed.")
                return
        except Exception as e:
            print(f"[MLOps Registry] Note: could not load from registry: {e}")

    # Load enriched cache if already done
    if os.path.exists(ENRICHED_PKL):
        print("Loading ENRICHED cache (director-aware)...")
        try:
            with open(ENRICHED_PKL, 'rb') as f:
                data = pickle.load(f)
            loaded_df = pd.DataFrame(data['df_records']) if 'df_records' in data else data['df']
            with _lock:
                df, cosine_sim, engine_phase = loaded_df, data['cosine_sim'], "enriched"
            print(f"Enriched engine ready! {len(df)} movies.")
            return  # No need for Phase 2
        except Exception as e:
            print(f"Enriched cache error: {e}")

    # Load basic cache if available
    if os.path.exists(BASIC_PKL):
        print("Loading BASIC cache (instant)...")
        try:
            with open(BASIC_PKL, 'rb') as f:
                data = pickle.load(f)
            loaded_df = pd.DataFrame(data['df_records']) if 'df_records' in data else data['df']
            with _lock:
                df, cosine_sim, engine_phase = loaded_df, data['cosine_sim'], "basic"
            print(f"Basic engine ready! {len(df)} movies. Enriching in background...")
            threading.Thread(target=build_enriched_engine, daemon=True).start()
            return
        except Exception as e:
            print(f"Basic cache error: {e}")

    # First ever run — fetch movies and build basic engine
    print("First run: building basic engine from TMDB API...")

    try:
        genre_data = session.get(f"{BASE_URL}/genre/movie/list?api_key={TMDB_API_KEY}", timeout=10).json()
        genre_map  = {g['id']: g['name'] for g in genre_data.get('genres', [])}
    except Exception:
        genre_map = {}

    all_movies  = []
    all_movies += fetch_movies('en', 'English', pages=60)
    all_movies += fetch_movies('hi', 'Hindi',   pages=40)
    all_movies += fetch_movies('mr', 'Marathi', pages=15)
    all_movies += fetch_movies('kn', 'Kannada', pages=15)

    frame = pd.DataFrame(all_movies).drop_duplicates(subset='id').reset_index(drop=True)
    print(f"  {len(frame)} unique movies. Building basic TF-IDF...")

    frame['tags']  = frame.apply(lambda r: build_basic_tags(r, genre_map), axis=1)
    frame['tags']  = frame['tags'].fillna('')
    sim            = compute_tfidf(frame['tags'])

    try:
        with open(BASIC_PKL, 'wb') as f:
            pickle.dump({'df': frame, 'cosine_sim': sim, 'genre_map': genre_map}, f)
        print("  Basic cache saved.")
    except Exception as e:
        print(f"  Basic cache save failed: {e}")

    with _lock:
        df, cosine_sim, engine_phase = frame, sim, "basic"
    print(f"Basic engine READY! {len(df)} movies loaded.")

    # Kick off background enrichment
    threading.Thread(target=build_enriched_engine, daemon=True).start()


# ============================================================
# PHASE 2 — ENRICHED ENGINE (background, director-aware)
# ============================================================

def build_enriched_engine():
    global df, cosine_sim, engine_phase
    print("\n[BG] Starting director/cast/keywords enrichment...")

    # Read genre_map from basic pickle
    try:
        with open(BASIC_PKL, 'rb') as f:
            basic = pickle.load(f)
        genre_map = basic.get('genre_map', {})
        frame     = basic['df'].copy()
    except Exception as e:
        print(f"[BG] Could not load basic cache: {e}")
        return

    # Parallel fetch credits + keywords for all movies
    movie_ids   = frame['id'].tolist()
    details_map = {}
    total       = len(movie_ids)
    done        = [0]

    print(f"[BG] Fetching details for {total} movies with 50 threads...")

    def fetch_one(mid):
        result = fetch_movie_details(mid)
        done[0] += 1
        if done[0] % 500 == 0:
            print(f"[BG]   {done[0]}/{total} fetched...")
        return result

    with ThreadPoolExecutor(max_workers=50) as executor:
        futures = {executor.submit(fetch_one, mid): mid for mid in movie_ids}
        for future in as_completed(futures):
            mid, directors, cast, keywords = future.result()
            details_map[mid] = {'directors': directors, 'cast': cast, 'keywords': keywords}

    print(f"[BG] All details fetched. Building enriched TF-IDF...")

    # Store director for display
    frame['director'] = frame['id'].apply(
        lambda mid: ', '.join(details_map.get(mid, {}).get('directors', []))
    )

    # Build weighted tags
    frame['tags'] = frame.apply(lambda r: build_enriched_tags(r, details_map, genre_map), axis=1)
    frame['tags'] = frame['tags'].fillna('')

    # Compute enriched similarity matrix
    sim = compute_tfidf(frame['tags'])

    # Save enriched cache
    try:
        with open(ENRICHED_PKL, 'wb') as f:
            pickle.dump({'df': frame, 'cosine_sim': sim}, f)
        print("[BG] Enriched cache saved!")
    except Exception as e:
        print(f"[BG] Save failed: {e}")

    # Atomically swap in enriched engine
    with _lock:
        df, cosine_sim, engine_phase = frame, sim, "enriched"

    print(f"[BG] Director-aware engine is now LIVE! ({len(df)} movies)")


# ============================================================
# API ROUTES
# ============================================================

@app.route('/')
def home():
    accept = request.headers.get('Accept', '')
    if 'text/html' in accept:
        index_file = os.path.join(PROJECT_ROOT, 'index.html')
        if os.path.exists(index_file):
            return send_from_directory(PROJECT_ROOT, 'index.html')
    return jsonify({"status": "CineMatch API is running!"})


@app.route('/app')
@app.route('/index.html')
def serve_index():
    return send_from_directory(PROJECT_ROOT, 'index.html')


@app.route('/api/health', methods=['GET'])
def health_check():
    """DevOps healthcheck probe for Docker, Kubernetes, and monitoring."""
    with _lock:
        phase = engine_phase
        is_ready = phase != "not_ready" and df is not None
        count = len(df) if df is not None else 0

    uptime_sec = round(time.time() - SERVER_START_TIME, 1)

    meta = None
    if ModelRegistry is not None:
        try:
            meta = ModelRegistry().get_latest_metadata()
        except Exception:
            pass

    status_code = 200 if is_ready else 503
    return jsonify({
        "status": "healthy" if is_ready else "initializing",
        "ready": is_ready,
        "phase": phase,
        "movies_loaded": count,
        "uptime_seconds": uptime_sec,
        "model_version": meta.get("model_version") if meta else "legacy",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }), status_code


@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    """MLOps and DevOps metrics reporting endpoint."""
    with _lock:
        count = len(df) if df is not None else 0
        phase = engine_phase
        features_dim = cosine_sim.shape if cosine_sim is not None else None

    meta = None
    if ModelRegistry is not None:
        try:
            meta = ModelRegistry().get_latest_metadata()
        except Exception:
            pass

    return jsonify({
        "system": {
            "uptime_seconds": round(time.time() - SERVER_START_TIME, 1),
            "status": "operational",
        },
        "ml_model": {
            "phase": phase,
            "catalog_size": count,
            "similarity_matrix_shape": list(features_dim) if features_dim else [],
            "metadata": meta or {},
        }
    })


@app.route('/api/status', methods=['GET'])
def get_status():
    with _lock:
        phase = engine_phase
        count = len(df) if df is not None else 0
    if phase == "not_ready":
        return jsonify({"ready": False})
    return jsonify({
        "ready":         True,
        "movies_loaded": count,
        "phase":         phase,
        "enriched":      phase == "enriched"
    })


@app.route('/api/languages', methods=['GET'])
def get_languages():
    with _lock:
        frame = df
    if frame is None:
        return jsonify({"languages": []})
    langs = ['All'] + sorted(frame['language'].unique().tolist())
    return jsonify({"languages": langs})


@app.route('/api/search', methods=['GET'])
def search_movies():
    query = request.args.get('q', '').strip()
    with _lock:
        frame = df
    if not query or frame is None:
        return jsonify({"results": []})
    matches = rfuzz.extract(query, frame['title'].tolist(), limit=8)
    results = [{"title": m[0], "score": m[1]} for m in matches if m[1] > 50]
    return jsonify({"results": results})


@app.route('/api/recommend', methods=['GET'])
def recommend():
    movie_title = request.args.get('title', '').strip()
    lang_filter = request.args.get('lang', None)
    page        = int(request.args.get('page', 1))
    per_page    = int(request.args.get('per_page', 60))

    if not movie_title:
        return jsonify({"error": "Please provide a movie title"}), 400

    with _lock:
        frame = df
        sim   = cosine_sim
        phase = engine_phase

    if frame is None:
        return jsonify({"error": "Engine not ready yet"}), 503

    titles       = frame['title'].tolist()
    match_result = rfuzz.extractOne(movie_title, titles)
    if not match_result or match_result[1] < 55:
        return jsonify({"error": f"Movie '{movie_title}' not found"}), 404

    matched_title, score, idx = match_result

    sim_scores = list(enumerate(sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = [s for s in sim_scores if s[0] != idx]

    results = frame.iloc[[s[0] for s in sim_scores]].copy()
    results['similarity'] = [s[1] for s in sim_scores]

    # ---- TIERED RANKING ----
    # Gather query movie's director and genres
    query_row      = frame.iloc[idx]
    query_director = str(query_row.get('director', '')).strip().lower()
    query_genres   = set(query_row.get('genre_ids', []))

    def compute_tier(row):
        """
        Tier 3 (best): Same director AND genre overlap  → shown first, sorted by rating
        Tier 2:        Genre overlap only               → shown next,  sorted by rating
        Tier 1 (rest): Everything else                 → sorted by similarity score
        """
        director   = str(row.get('director', '')).strip().lower()
        genres     = set(row.get('genre_ids', []))
        genre_match = bool(query_genres & genres)

        same_director = (
            query_director != '' and
            director != '' and
            query_director == director
        )

        if same_director and genre_match:
            return 3
        elif genre_match:
            return 2
        else:
            return 1

    results['tier'] = results.apply(compute_tier, axis=1)

    if lang_filter and lang_filter != 'All':
        results = results[results['language'] == lang_filter]

    # Sort: tier DESC, then within each tier:
    #   Tier 3 (same director + genre): rating DESC
    #   Tier 2 (genre overlap only):    rating DESC
    #   Tier 1 (everything else):       similarity DESC
    # We achieve this with a single compound key: (tier, secondary)
    results['secondary_sort'] = results.apply(
        lambda r: r['vote_average'] if r['tier'] >= 2 else r['similarity'] * 10,
        axis=1
    )
    results = results.sort_values(
        by=['tier', 'secondary_sort'],
        ascending=[False, False]
    )

    import math
    total       = len(results)
    total_pages = max(1, math.ceil(total / per_page))
    page        = max(1, min(page, total_pages))
    start_idx   = (page - 1) * per_page
    end_idx     = start_idx + per_page
    results     = results.iloc[start_idx:end_idx]

    movies_list = []
    for _, row in results.iterrows():
        movies_list.append({
            "id":         int(row['id']),
            "title":      row['title'],
            "director":   row.get('director', ''),
            "language":   row['language'],
            "rating":     round(float(row['vote_average']), 1),
            "year":       str(row['release_date'])[:4],
            "poster":     f"https://image.tmdb.org/t/p/w300{row['poster_path']}" if row['poster_path'] else "",
            "overview":   (str(row['overview'])[:220] + "...") if len(str(row['overview'])) > 220 else str(row['overview']),
            "similarity": round(float(row['similarity']) * 100, 1)
        })

    return jsonify({
        "query":       movie_title,
        "matched":     matched_title,
        "phase":       phase,
        "results":     movies_list,
        "total":       total,
        "page":        page,
        "per_page":    per_page,
        "total_pages": total_pages
    })


@app.route('/api/movies', methods=['GET'])
def get_movies():
    lang_filter = request.args.get('lang', 'All')
    page        = int(request.args.get('page', 1))
    per_page    = int(request.args.get('per_page', 60))

    with _lock:
        frame = df

    if frame is None:
        return jsonify({"movies": [], "total": 0, "pages": 0}), 503

    filtered = frame
    if lang_filter and lang_filter != 'All':
        filtered = filtered[filtered['language'] == lang_filter]

    # Sort movies by rating and release date so there is a stable order of premium movies
    filtered = filtered.sort_values(by=['vote_average', 'release_date'], ascending=[False, False])

    total = len(filtered)
    start_idx = (page - 1) * per_page
    end_idx = start_idx + per_page

    movies_chunk = filtered.iloc[start_idx:end_idx]

    movies_list = []
    for _, row in movies_chunk.iterrows():
        movies_list.append({
            "id":         int(row['id']),
            "title":      row['title'],
            "director":   row.get('director', ''),
            "language":   row['language'],
            "rating":     round(float(row['vote_average']), 1),
            "year":       str(row['release_date'])[:4],
            "poster":     f"https://image.tmdb.org/t/p/w300{row['poster_path']}" if row['poster_path'] else "",
            "overview":   (str(row['overview'])[:220] + "...") if len(str(row['overview'])) > 220 else str(row['overview']),
        })

    import math
    total_pages = math.ceil(total / per_page)

    return jsonify({
        "movies":      movies_list,
        "total":       total,
        "page":        page,
        "per_page":    per_page,
        "total_pages": total_pages
    })


@app.route('/api/recommend-by-url', methods=['GET'])
def recommend_by_url():
    url = request.args.get('url', '').strip()
    if not url:
        return jsonify({"error": "Please provide a URL"}), 400

    patterns = {
        'YouTube':   r'(?:youtube\.com/watch\?v=|youtu\.be/)([A-Za-z0-9_-]{11})',
        'Netflix':   r'netflix\.com/(?:in/)?title/(\d+)',
        'Hotstar':   r'hotstar\.com/.+?/(\d{5,})',
        'Prime':     r'primevideo\.com/detail/([A-Z0-9]+)',
        'JioCinema': r'jiocinema\.com/.+-([a-z0-9]+)$',
        'MXPlayer':  r'mxplayer\.in/movie/([a-z0-9-]+)',
    }

    platform, vid_id = None, None
    for p, pattern in patterns.items():
        m = re.search(pattern, url)
        if m:
            platform, vid_id = p, m.group(1)
            break

    if not platform:
        return jsonify({"error": "Platform not recognized"}), 400

    movie_title = ''
    if platform == 'YouTube':
        try:
            data = requests.get(
                f"https://www.youtube.com/oembed?url=https://youtu.be/{vid_id}&format=json", timeout=5
            ).json()
            movie_title = re.split(r'[|\-–—]', data.get('title', ''))[0].strip()
        except Exception:
            pass
    else:
        try:
            results = requests.get(
                f"{BASE_URL}/search/movie?api_key={TMDB_API_KEY}&query={vid_id.replace('-', ' ')}", timeout=8
            ).json().get('results', [])
            if results:
                movie_title = results[0]['title']
        except Exception:
            pass

    if not movie_title:
        return jsonify({"error": "Could not extract movie title from URL"}), 400

    # Delegate to recommend with extracted title
    from flask import Request as FlaskRequest
    from werkzeug.test import EnvironBuilder
    builder = EnvironBuilder(path='/api/recommend',
                             query_string={'title': movie_title, 'lang': 'All', 'n': '12'})
    with app.request_context(builder.get_environ()):
        return recommend()


# ============================================================
# STARTUP
# ============================================================

# Auto-initialize engine on module import so WSGI servers (e.g. Gunicorn) are ready immediately
if os.environ.get("SKIP_AUTO_INIT") != "1":
    build_basic_engine()

if __name__ == '__main__':
    build_basic_engine()
    preferred_port = int(os.environ.get("PORT", 5000))
    port = preferred_port

    # Verify if preferred port is already bound
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(('0.0.0.0', port))
        sock.close()
    except OSError:
        fallback_port = 5005
        print(f"\n[Port In Use] Port {port} is occupied by another process. Auto-switching to port {fallback_port}...")
        port = fallback_port

    print(f"\n==================================================")
    print(f" CineMatch AI Server running at:")
    print(f"  Web Interface: http://localhost:{port}/")
    print(f"  API Health:    http://localhost:{port}/api/health")
    print(f"==================================================")
    app.run(debug=False, host='0.0.0.0', port=port)
