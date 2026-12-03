"""Dataset ingestion and sample data generator.
Ensures reproducible data for offline testing, CI/CD pipelines, and TMDb ingestion.
"""

from pathlib import Path
from typing import List, Dict, Any
import pandas as pd
import requests
from mlops.config import (
    DATA_DIR,
    TMDB_API_KEY,
    TMDB_BASE_URL,
    SUPPORTED_LANGUAGES,
)

SEED_MOVIES = [
    # English
    {
        "id": 157336,
        "title": "Interstellar",
        "original_title": "Interstellar",
        "overview": "The adventures of a group of explorers who make use of a newly discovered wormhole to surpass the limitations on human space travel and conquer the vast distances involved in an interstellar voyage.",
        "genre_ids": [12, 18, 878],
        "language": "English",
        "lang_code": "en",
        "vote_average": 8.4,
        "release_date": "2014-11-05",
        "poster_path": "/gEU2QniE6E77NI6lCU6MxlNBvIx.jpg",
        "director": "Christopher Nolan",
        "cast": ["Matthew McConaughey", "Anne Hathaway", "Jessica Chastain"],
        "keywords": ["space travel", "black hole", "wormhole", "time dilation", "astronaut"],
    },
    {
        "id": 27205,
        "title": "Inception",
        "original_title": "Inception",
        "overview": "Cobb, a skilled thief who commits corporate espionage by infiltrating the subconscious of his targets is offered a chance to regain his old life as payment for a task considered to be impossible: \"inception\", the implantation of another person's idea into a target's subconscious.",
        "genre_ids": [28, 878, 12],
        "language": "English",
        "lang_code": "en",
        "vote_average": 8.4,
        "release_date": "2010-07-15",
        "poster_path": "/oYuLEt3zVCKq57qu2F8dT7NIa6f.jpg",
        "director": "Christopher Nolan",
        "cast": ["Leonardo DiCaprio", "Joseph Gordon-Levitt", "Elliot Page"],
        "keywords": ["dream", "subconscious", "heist", "mind", "architecture"],
    },
    {
        "id": 155,
        "title": "The Dark Knight",
        "original_title": "The Dark Knight",
        "overview": "Batman raises the stakes in his war on crime. With the help of Lt. Jim Gordon and District Attorney Harvey Dent, Batman sets out to dismantle the remaining criminal organizations that plague the streets. The partnership proves to be effective, but they soon find themselves prey to a reign of chaos unleashed by a growing criminal mastermind known to the terrified citizens of Gotham as the Joker.",
        "genre_ids": [18, 28, 80, 53],
        "language": "English",
        "lang_code": "en",
        "vote_average": 8.5,
        "release_date": "2008-07-16",
        "poster_path": "/qJ2tW6WMUDux911r6m7haRef0WH.jpg",
        "director": "Christopher Nolan",
        "cast": ["Christian Bale", "Heath Ledger", "Aaron Eckhart"],
        "keywords": ["batman", "joker", "dc comics", "gotham", "vigilante"],
    },
    {
        "id": 872585,
        "title": "Oppenheimer",
        "original_title": "Oppenheimer",
        "overview": "The story of J. Robert Oppenheimer's role in the development of the atomic bomb during World War II.",
        "genre_ids": [18, 36],
        "language": "English",
        "lang_code": "en",
        "vote_average": 8.1,
        "release_date": "2023-07-19",
        "poster_path": "/8Gxv8gSFCU0XGDykEGv7zR1n2ua.jpg",
        "director": "Christopher Nolan",
        "cast": ["Cillian Murphy", "Emily Blunt", "Matt Damon"],
        "keywords": ["atomic bomb", "scientist", "manhattan project", "physics", "biography"],
    },
    {
        "id": 19995,
        "title": "Avatar",
        "original_title": "Avatar",
        "overview": "In the 22nd century, a paraplegic Marine is dispatched to the moon Pandora on a unique mission, but becomes torn between following orders and protecting an alien civilization.",
        "genre_ids": [28, 12, 14, 878],
        "language": "English",
        "lang_code": "en",
        "vote_average": 7.6,
        "release_date": "2009-12-15",
        "poster_path": "/kyeqWdyUXW608qlYkRqosgbbnDc.jpg",
        "director": "James Cameron",
        "cast": ["Sam Worthington", "Zoe Saldana", "Sigourney Weaver"],
        "keywords": ["alien planet", "pandora", "future", "marine", "avatar"],
    },
    {
        "id": 597,
        "title": "Titanic",
        "original_title": "Titanic",
        "overview": "101-year-old Rose DeWitt Bukater tells the story of her life aboard the Titanic, 84 years later. A young Rose boards the ship with her mother and fiance. Meanwhile, Jack Dawson and Fabrizio De Rossi win third-class tickets aboard the ship. The story unfolds as Jack and Rose fall in love against all odds.",
        "genre_ids": [18, 10749],
        "language": "English",
        "lang_code": "en",
        "vote_average": 7.9,
        "release_date": "1997-11-18",
        "poster_path": "/9cqNxx0GxF0bflZmeSMuL5tnGzr.jpg",
        "director": "James Cameron",
        "cast": ["Leonardo DiCaprio", "Kate Winslet", "Billy Zane"],
        "keywords": ["shipwreck", "romance", "ocean liner", "iceberg", "tragedy"],
    },
    # Hindi
    {
        "id": 20453,
        "title": "3 Idiots",
        "original_title": "3 Idiots",
        "overview": "Rascal. Joker. Dreamer. Genius... You've never met a college student quite like Rancho. From the moment he arrives at India's most prestigious engineering university, his outlandish schemes turn the campus upside down, along with the lives of his two newfound best friends.",
        "genre_ids": [35, 18],
        "language": "Hindi",
        "lang_code": "hi",
        "vote_average": 8.0,
        "release_date": "2009-12-23",
        "poster_path": "/66A9MqXOyVFCssoloscw79z8swq.jpg",
        "director": "Rajkumar Hirani",
        "cast": ["Aamir Khan", "R. Madhavan", "Sharman Joshi"],
        "keywords": ["engineering", "college", "friendship", "education", "comedy"],
    },
    {
        "id": 26022,
        "title": "PK",
        "original_title": "PK",
        "overview": "A stranger in the city asks questions no one has asked before. Known only by his initials, P.K.'s innocent questions and childlike curiosity will take him on a journey of love, laughter, and letting go.",
        "genre_ids": [35, 18, 878],
        "language": "Hindi",
        "lang_code": "hi",
        "vote_average": 7.6,
        "release_date": "2014-12-18",
        "poster_path": "/z2kg7tN0fF4y6Xm1M2F1qE9UqJ.jpg",
        "director": "Rajkumar Hirani",
        "cast": ["Aamir Khan", "Anushka Sharma", "Sushant Singh Rajput"],
        "keywords": ["alien", "religion", "satire", "comedy", "social commentary"],
    },
    {
        "id": 363676,
        "title": "Dangal",
        "original_title": "Dangal",
        "overview": "Dangal is an extraordinary true story based on the life of Mahavir Singh and his two wrestler daughters, Geeta and Babita Phogat. The young girls face the heavy odds of patriarchal prejudice to become wrestling champions.",
        "genre_ids": [18, 10751, 28],
        "language": "Hindi",
        "lang_code": "hi",
        "vote_average": 8.0,
        "release_date": "2016-12-21",
        "poster_path": "/rabb7gL8L6Uq7C5BqZ2WfT7xX9.jpg",
        "director": "Nitesh Tiwari",
        "cast": ["Aamir Khan", "Fatima Sana Shaikh", "Sanya Malhotra"],
        "keywords": ["wrestling", "biography", "sports", "empowerment", "father daughter"],
    },
    {
        "id": 353486,
        "title": "Lagaan: Once Upon a Time in India",
        "original_title": "Lagaan",
        "overview": "In 1893, during the British Raj, a small Indian village is subjected to high taxes. The villagers accept a wager with a British officer to play a game of cricket to cancel the taxes.",
        "genre_ids": [18, 10749, 10752],
        "language": "Hindi",
        "lang_code": "hi",
        "vote_average": 7.9,
        "release_date": "2001-06-15",
        "poster_path": "/b7QJ3M2Yw4eHqZt7G6C1XfM5N.jpg",
        "director": "Ashutosh Gowariker",
        "cast": ["Aamir Khan", "Gracy Singh", "Rachel Shelley"],
        "keywords": ["cricket", "british raj", "village", "colonial", "sports"],
    },
    # Marathi
    {
        "id": 378236,
        "title": "Sairat",
        "original_title": "Sairat",
        "overview": "In a rural Maharashtra town, a lower-caste young man falls in love with an upper-caste politician's daughter, triggering violent societal and familial repercussions.",
        "genre_ids": [18, 10749],
        "language": "Marathi",
        "lang_code": "mr",
        "vote_average": 7.8,
        "release_date": "2016-04-29",
        "poster_path": "/5U3z2gC6Xp1bL9D4P6J8H2N4V.jpg",
        "director": "Nagraj Manjule",
        "cast": ["Rinku Rajguru", "Akash Thosar", "Tanaji Galgunde"],
        "keywords": ["caste", "romance", "rural india", "forbidden love", "tragedy"],
    },
    {
        "id": 256835,
        "title": "Fandry",
        "original_title": "Fandry",
        "overview": "Jabya, a young Dalit boy living in a village in Maharashtra, deals with deep-rooted discrimination and oppressive traditions while harboring an innocent crush.",
        "genre_ids": [18],
        "language": "Marathi",
        "lang_code": "mr",
        "vote_average": 7.7,
        "release_date": "2014-02-14",
        "poster_path": "/3Wq4mZ7xY8jK9L0P1N2B3V4C5.jpg",
        "director": "Nagraj Manjule",
        "cast": ["Somnath Awghade", "Rajeshwari Kharat", "Kishor Kadam"],
        "keywords": ["caste system", "adolescence", "social realism", "village"],
    },
    {
        "id": 364086,
        "title": "Katyar Kaljat Ghusali",
        "original_title": "Katyar Kaljat Ghusali",
        "overview": "Based on the celebrated musical play, depicting an intense musical rivalry between two legendary Indian classical singers and the struggle of legacy.",
        "genre_ids": [18, 10402],
        "language": "Marathi",
        "lang_code": "mr",
        "vote_average": 8.0,
        "release_date": "2015-11-12",
        "poster_path": "/8J9K0L1M2N3P4Q5R6S7T8U9V0.jpg",
        "director": "Subodh Bhave",
        "cast": ["Sachin Pilgaonkar", "Subodh Bhave", "Shankar Mahadevan"],
        "keywords": ["classical music", "rivalry", "singing", "musical"],
    },
    # Kannada
    {
        "id": 554318,
        "title": "K.G.F: Chapter 1",
        "original_title": "K.G.F: Chapter 1",
        "overview": "In the 1970s, a fierce rebel rises against brutal oppression in the Kolar Gold Fields, becoming the beacon of hope for downtrodden workers.",
        "genre_ids": [28, 80, 18],
        "language": "Kannada",
        "lang_code": "kn",
        "vote_average": 7.8,
        "release_date": "2018-12-20",
        "poster_path": "/kh1Vl6Uv6D2uVz0J7Wf9P1Q4R5.jpg",
        "director": "Prashanth Neel",
        "cast": ["Yash", "Srinidhi Shetty", "Anant Nag"],
        "keywords": ["gold mine", "gangster", "action", "destiny", "rebellion"],
    },
    {
        "id": 811634,
        "title": "Kantara",
        "original_title": "Kantara",
        "overview": "Set in coastal Karnataka, a fierce conflict emerges between villagers defending their sacred ancestral forest and authorities attempting to reclaim the land.",
        "genre_ids": [28, 18, 14, 53],
        "language": "Kannada",
        "lang_code": "kn",
        "vote_average": 8.1,
        "release_date": "2022-09-30",
        "poster_path": "/v9W7G6H5J4K3L2M1N0P9Q8R7S6.jpg",
        "director": "Rishab Shetty",
        "cast": ["Rishab Shetty", "Sapthami Gowda", "Kishore"],
        "keywords": ["folklore", "daiva", "forest", "tradition", "action drama"],
    },
    {
        "id": 402269,
        "title": "Godhi Banna Sadharana Mykattu",
        "original_title": "Godhi Banna Sadharana Mykattu",
        "overview": "A dedicated son embarks on an emotional search across Bengaluru when his middle-aged father suffering from Alzheimer's disease goes missing.",
        "genre_ids": [18],
        "language": "Kannada",
        "lang_code": "kn",
        "vote_average": 8.1,
        "release_date": "2016-06-03",
        "poster_path": "/7H8J9K0L1M2N3P4Q5R6S7T8U9.jpg",
        "director": "Hemanth M. Rao",
        "cast": ["Anant Nag", "Rakshit Shetty", "Sruthi Hariharan"],
        "keywords": ["father son", "alzheimers", "search", "family drama"],
    },
]

GENRE_MAP_DEFAULT = {
    28: "Action",
    12: "Adventure",
    16: "Animation",
    35: "Comedy",
    80: "Crime",
    99: "Documentary",
    18: "Drama",
    10751: "Family",
    14: "Fantasy",
    36: "History",
    27: "Horror",
    10402: "Music",
    9648: "Mystery",
    10749: "Romance",
    878: "Science Fiction",
    10770: "TV Movie",
    53: "Thriller",
    10752: "War",
    37: "Western",
}


def get_seed_dataset() -> pd.DataFrame:
    """Return a validated DataFrame of the seed movies."""
    df = pd.DataFrame(SEED_MOVIES)
    return df


def ensure_seed_dataset_file(target_path: Path = DATA_DIR / "sample_movies.csv") -> Path:
    """Create sample_movies.csv if not exists."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if not target_path.exists():
        df = get_seed_dataset()
        df.to_csv(target_path, index=False)
        print(f"[Dataset] Generated sample dataset at {target_path} ({len(df)} movies)")
    return target_path


def fetch_tmdb_movies(max_pages_per_lang: int = 5) -> List[Dict[str, Any]]:
    """Fetch live movies from TMDb API across supported languages."""
    all_movies = []
    session = requests.Session()

    for lang in SUPPORTED_LANGUAGES:
        code = lang["code"]
        name = lang["name"]
        pages = min(lang["pages"], max_pages_per_lang)
        for page in range(1, pages + 1):
            url = (
                f"{TMDB_BASE_URL}/discover/movie"
                f"?api_key={TMDB_API_KEY}"
                f"&with_original_language={code}"
                f"&sort_by=popularity.desc&page={page}"
            )
            try:
                resp = session.get(url, timeout=6)
                if resp.status_code == 200:
                    for m in resp.json().get("results", []):
                        all_movies.append({
                            "id": m.get("id"),
                            "title": m.get("title", ""),
                            "original_title": m.get("original_title", ""),
                            "overview": m.get("overview", ""),
                            "vote_average": m.get("vote_average", 0),
                            "release_date": m.get("release_date", ""),
                            "poster_path": m.get("poster_path", ""),
                            "genre_ids": m.get("genre_ids", []),
                            "language": name,
                            "lang_code": code,
                            "director": "",
                            "cast": [],
                            "keywords": [],
                        })
            except Exception as e:
                print(f"[Dataset] Error fetching {name} page {page}: {e}")
                break

    return all_movies
