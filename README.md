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
