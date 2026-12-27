"""AI Resume Analyzer & Distributed ATS Engine (demo backend).

Full stack: FastAPI + LangChain + Celery/Redis + PostgreSQL.
This runnable version uses in-memory storage and hybrid scoring
(BM25-style keyword score + dense-style cosine similarity).
Run: pip install fastapi uvicorn pydantic && uvicorn main:app --reload
No secrets in code - configure services via environment variables.
"""
import math
import re
from collections import Counter
from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="AI Resume Analyzer & Distributed ATS Engine")

jobs: List[dict] = []
resumes: List[dict] = []


class JobIn(BaseModel):
    title: str
    description: str
    skills: List[str] = []


class ResumeIn(BaseModel):
    candidate_name: str
    text: str
    job_id: int | None = None


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9+#.]+", text.lower())


def bm25_score(query: List[str], doc: List[str]) -> float:
    """Simplified BM25 keyword relevance."""
    if not doc:
        return 0.0
    tf, avg_len, k1, b = Counter(doc), 200.0, 1.5, 0.75
    score = 0.0
    for term in set(query):
        f = tf.get(term, 0)
        if f:
            score += (f * (k1 + 1)) / (f + k1 * (1 - b + b * len(doc) / avg_len))
    return score


def dense_score(query: List[str], doc: List[str]) -> float:
    """Cosine similarity over term vectors (stand-in for embeddings)."""
    q, d = Counter(query), Counter(doc)
    dot = sum(q[t] * d.get(t, 0) for t in q)
    norm = math.sqrt(sum(v * v for v in q.values())) * math.sqrt(sum(v * v for v in d.values()))
    return dot / norm if norm else 0.0


def extract_skills(text: str, known: List[str]) -> List[str]:
    lowered = text.lower()
    return [s for s in known if s.lower() in lowered]


@app.get("/health")
def health():
    return {"status": "ok", "service": "ai-resume-analyzer"}


@app.post("/api/jobs", status_code=201)
def create_job(job: JobIn):
    record = {"id": len(jobs) + 1, **job.model_dump()}
    jobs.append(record)
    return record


@app.get("/api/jobs")
def list_jobs():
    return jobs


@app.post("/api/resumes", status_code=201)
def submit_resume(resume: ResumeIn):
    # In production this enqueues a Celery task (Redis broker) that runs
    # LangChain extraction and persists results to PostgreSQL.
    job = next((j for j in jobs if j["id"] == resume.job_id), None)
    if resume.job_id is not None and job is None:
        raise HTTPException(404, "job not found")
    doc_tokens = tokenize(resume.text)
    score = None
    if job:
        query = tokenize(job["description"] + " " + " ".join(job["skills"]))
        score = round(0.5 * bm25_score(query, doc_tokens) + 0.5 * dense_score(query, doc_tokens) * 10, 3)
    record = {
        "id": len(resumes) + 1,
        "candidate_name": resume.candidate_name,
        "job_id": resume.job_id,
        "extracted_skills": extract_skills(resume.text, job["skills"] if job else []),
        "hybrid_score": score,
        "status": "analysed",
    }
    resumes.append(record)
    return record


@app.get("/api/resumes")
def list_resumes():
    return sorted(resumes, key=lambda r: r["hybrid_score"] or 0, reverse=True)
