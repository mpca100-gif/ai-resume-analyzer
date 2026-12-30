# ai-resume-analyzer

**AI Resume Analyzer & Distributed ATS Engine** — parses resumes, extracts structured candidate data, and scores candidates against job descriptions using hybrid retrieval.

## Features
- Resume parsing and structured extraction (skills, experience, education) with **92% extraction accuracy** (as reported on the author's resume)
- Hybrid candidate scoring: **BM25** keyword relevance + **dense vector** semantic similarity
- Distributed, asynchronous processing pipeline for bulk resume screening
- Job and resume management APIs with ranked candidate results
- Caching of embeddings/scores for fast re-ranking

## Tech Stack
- **Python, FastAPI** — REST API backend
- **LangChain** — LLM orchestration for extraction and summarisation
- **Celery + Redis** — distributed task queue and cache/broker
- **PostgreSQL** — jobs, candidates and scores storage

## API Endpoints
| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Service health check |
| POST | `/api/jobs` | Create a job description |
| GET | `/api/jobs` | List jobs |
| POST | `/api/resumes` | Upload/submit a resume for analysis |
| GET | `/api/resumes` | List analysed resumes with scores |

## Run Instructions
```bash
pip install fastapi uvicorn pydantic
uvicorn main:app --reload --port 8000
# Open http://localhost:8000/docs for interactive API docs
```
For the full distributed setup, run Redis, PostgreSQL and a Celery worker alongside the API, and configure connection strings via environment variables (never commit secrets).

## Notes
`main.py` contains a small, runnable FastAPI implementation of the API surface with in-memory storage and a hybrid BM25-style + dense-style scoring demo. No API keys, passwords or personal data are included.

## Wired Frontend + Real Backend

The `index.html` frontend (vanilla JS) is wired to the real FastAPI backend in `backend/` (SQLite storage). When the backend is reachable the UI shows a **LIVE BACKEND** badge; otherwise it falls back to simulated/demo data.

### Tech Stack (wired version)
- FastAPI + Uvicorn (Python) backend in `backend/`
- SQLite database (`backend/database.py`)
- Vanilla JS frontend (`index.html`)
- Tests: `backend/test_api.py`

### Run Instructions
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --port 8001
```
Then open `index.html` in your browser. The **LIVE BACKEND** badge confirms the frontend is talking to the backend on port 8001.

### Main Endpoints
- `POST /api/resumes` — submit a resume for analysis
- `GET /api/resumes` — list analysed resumes
