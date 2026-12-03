# AI-Movie_recomendation
🎬 CineMatch: Premium AI-Powered Movie Recommender

Python Version • Flask • Scikit-Learn • TMDb

CineMatch is a full-stack, premium movie recommendation application that goes beyond simple genre matching. By leveraging a weighted TF-IDF (Term Frequency-Inverse Document Frequency) model combined with Director/Cast/Keywords weighting and intelligent tiered ranking, it delivers highly personalized recommendations in real-time.

## 🌟 Key Features

- 🧠 **Hybrid Recommendation Engine**: Combined Content-Based Filtering using TF-IDF and Cosine Similarity, tuned with custom weights (Director: 5x, Cast: 2x, Keywords: 2x) and tiered ranking by director + genre matching
- 🔗 **Smart URL Movie Detection**: Paste a trailer link or direct page URL from YouTube, Netflix, Hotstar, Amazon Prime, JioCinema, MXPlayer, or IMDb. The system automatically extracts the ID, resolves the movie, and returns matches
- 🔍 **Auto-Suggest & Fuzzy Matching**: Uses RapidFuzz for real-time autocomplete suggestions and robust typo tolerance if a movie name is entered incorrectly
- 🌐 **Multi-Language Support**: Curated dataset matching local preferences across English, Hindi, Marathi, and Kannada
- 💎 **Glassmorphism UI**: A gorgeous, modern dark-themed web interface built with a responsive grid, smooth animations, interactive movie cards, details modals, and client-side pagination
- ⚡ **Background Initialization & Caching**: 2-Phase engine — Basic phase loads instantly from cache, enriched phase (with directors) builds in background. Multi-threaded metadata retrieval (ThreadPoolExecutor) at startup, caching processed models to local .pkl files for instant subsequent load times (under 2 seconds)

## 📐 Architecture & Workflow

```
User Searches Movie or Pastes URL
         ↓
    HTTP Requests
         ↓
    Query Engine
         ↓
    Finds Index
         ↓
[First Run]  [Cached Run]
 Parallel     Instant
 Credits      Startup
 Retrieval    load
         ↓          ↓
   Fill Cast/    Retrieve
   Director      Top 100
         ↓        Sim Scores
   NLP Preproc       ↓
    Vectorization    ↓
         ↓-----------↓
         ↓
    Tiered Ranking
    (Director+Genre)
         ↓
    Filter by Language
         ↓
    JSON Response
         ↓
    Render UI Cards & Modal
```

**Backend Components:**
- Flask REST API
- RapidFuzz Title Matching
- TF-IDF + Cosine Similarity Matrix
- ThreadPoolExecutor (parallel credits fetch)
- TMDb API Integration
- Pandas DataFrame Processing
- Pickle Caching (2-tier: basic + enriched)

## 🧠 Machine Learning Methodology

### 1. Feature Engineering & Weighting

Instead of standard content-based filtering on plain plots, CineMatch builds a rich document vector ("tags") by combining and weighting different metadata fields:

$$\text{Tags} = \text{Title}^3 + \text{Director}^5 + \text{Genre}^3 + \text{Cast}^2 + \text{Keywords}^2 + \text{Overview}$$

By replicating terms in the text document with weights, we mathematically amplify their influence during TF-IDF vectorization.

### 2. Similarity Computation

We convert the text representations of the movies into numerical matrices using a TF-IDF Vectorizer with stop-word removal:

$$\text{Similarity}(A, B) = \cos(\theta) = \frac{A \cdot B}{|A| |B|}$$

### 3. Tiered Ranking Formula

After computing similarities, results are ranked by tier:

- **Tier 3** (Best): Same director + genre overlap → sorted by rating
- **Tier 2**: Genre overlap only → sorted by rating  
- **Tier 1**: Everything else → sorted by similarity score

This ensures high-quality matches with director/genre affinity bubble up to the top, while obscure but similar films fill the rest.

## 🛠️ Tech Stack

**Frontend:**
- Core: HTML5, Vanilla JavaScript (ES6)
- Styling: Vanilla CSS3 (Custom Glassmorphic Theme, Custom Keyframe Animations, Flexible Grids)
- Typography: Plus Jakarta Sans (Google Fonts)

**Backend:**
- Server Framework: Flask, Flask-CORS
- Data Processing: Pandas, NumPy
- Machine Learning / NLP: Scikit-Learn (TF-IDF Vectorizer, Cosine Similarity)
- Text Cleaning & Detection: Re (Regex), Langdetect, RapidFuzz
- Parallelization & Network: Requests, ThreadPoolExecutor

## 📂 Repository Structure

```
.
├── backend/
│   ├── app.py                          # Core Flask API & recommendation algorithms
│   ├── requirements.txt                # Python dependency manifest
│   ├── movie_db_basic_v2.pkl           # Generated basic ML model cache (Phase 1)
│   ├── movie_db_enriched_v2.pkl        # Generated enriched ML model cache (Phase 2, with directors)
│   └── venv/                           # Python virtual environment (ignored by git)
├── frontend/
│   └── index.html                      # Single Page Application (UI, CSS, JS Logic)
├── data/
│   └── movies_dataset.csv              # Cache of TMDb fetched movie datasets
├── run.bat                             # Unified application launcher (Windows)
└── README.md                           # Repository Documentation
```

## 🚀 Setup & Execution

### **Option A: Automated Launcher (Windows)**

Simply **double-click `run.bat`** in the root directory.

The script will:
1. ✅ Set up the Python virtual environment
2. ✅ Install all dependencies
3. ✅ Launch the Flask backend server on port 5000
4. ✅ Launch the frontend web server on port 8000
5. ✅ Automatically open your browser to **http://localhost:8000**

**On first run**, the backend will detect that the local model is missing and automatically query the TMDb API to build the dataset. This first-run sync retrieves ~2,200 movies with director/cast/keywords metadata and may take **3–5 minutes**. Subsequent runs load from cache in **under 2 seconds**.

### **Option B: Manual Setup (All Platforms)**

#### 1. Setup & Run the Backend

```bash
# Navigate to backend directory
cd backend

# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Start the Flask API server
python app.py
```

The server will start on **http://localhost:5000** and begin initialization.

#### 2. Serve the Frontend (in a new terminal)

```bash
# Navigate to frontend directory
cd frontend

⚙️ REST API Endpoints
Method	Endpoint	Query Parameters	Description
GET	/api/health	None	DevOps healthcheck probe reporting status, uptime, and model version.
GET	/api/metrics	None	MLOps observability metrics reporting catalog size, matrix dimensions, and evaluation scores.
GET	/api/status	None	Returns the initialization state and total movie index count.
GET	/api/recommend	title (str), lang (str), n (int)	Main recommendation endpoint. Evaluates query similarity.
GET	/api/recommend-by-url	url (str), lang (str), n (int)	Extracts platform context, queries details, and returns matches.
GET	/api/search	q (str)	Real-time typo-tolerant autocomplete lookup.
GET	/api/languages	None	Retrieves list of active languages available in the model.

🔄 MLOps & DevOps Automation
This project includes a complete end-to-end MLOps & DevOps architecture:
- 🧪 **Automated Testing Suite:** 24 unit, integration, and model quality tests (`pytest tests/`).
- 🤖 **Continuous Training (CT) Pipeline:** Automated data schema validation, feature engineering, TF-IDF model training, and Model Registry artifact versioning (`mlops/pipeline.py`).
- 🎯 **Model Quality Gate:** Quantitative gate checking catalog coverage, genre coherence, and self-similarity (`mlops/evaluate.py`).
- 🐳 **Docker Multi-Container Stack:** Production-ready `Dockerfile`, `Dockerfile.frontend` (Nginx reverse proxy), and `docker-compose.yml`.
- ⚡ **CI/CD Automation:** GitHub Actions workflows for continuous integration (`ci.yml`), automated model training (`mlops-pipeline.yml`), and container build/deployment (`deploy.yml`).
- 🛠️ **Unified CLI:** `python run_pipeline.py [full-cycle | lint | test | validate-data | train | evaluate]`.

For complete details and architectural diagrams, see [MLOPS_DEVOPS_GUIDE.md](file:///e:/project/MLOPS_DEVOPS_GUIDE.md).

👥 Credits & Acknowledgments
Data Source: Metadata and movie posters supplied by The Movie Database (TMDb) API.
Built as part of the Group Project.
