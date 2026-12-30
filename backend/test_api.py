"""Tests for the AI Resume Analyzer backend.

Run from this folder with:
    python -m pytest test_api.py -q

A temporary database file is used so the real app.db is never touched.
APP_DB_PATH must be set BEFORE importing main, because the database
layer reads it when the app starts.
"""

import os
import tempfile

# Point the app at a throwaway database file before importing it.
_tmp_dir = tempfile.mkdtemp(prefix="resume-analyzer-test-")
os.environ["APP_DB_PATH"] = os.path.join(_tmp_dir, "test_app.db")

from fastapi.testclient import TestClient  # noqa: E402

from main import app  # noqa: E402


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "ai-resume-analyzer"}


def test_create_and_list_jobs():
    with TestClient(app) as client:
        created = client.post(
            "/api/jobs",
            json={
                "title": "Backend Developer",
                "description": "Build APIs with Python and FastAPI. "
                               "PostgreSQL, Redis and Docker.",
                "required_skills": ["Python", "FastAPI", "PostgreSQL",
                                    "Redis", "Docker"],
            },
        )
        assert created.status_code == 201
        job = created.json()
        assert isinstance(job["id"], int)
        assert job["title"] == "Backend Developer"
        assert job["required_skills"] == ["Python", "FastAPI", "PostgreSQL",
                                           "Redis", "Docker"]

        listed = client.get("/api/jobs")
        assert listed.status_code == 200
        assert job["id"] in [item["id"] for item in listed.json()]


def test_resume_scoring_with_explicit_skills_and_jd():
    with TestClient(app) as client:
        response = client.post(
            "/api/resumes",
            json={
                "candidate_name": "Strong Candidate",
                "resume_text": (
                    "Python developer with FastAPI and React experience. "
                    "Built APIs with PostgreSQL, Redis and Docker. "
                    "Also used LangChain and RAG for AI features."
                ),
                "job_description": (
                    "Python FastAPI APIs with PostgreSQL Redis Docker "
                    "Kubernetes and LangChain."
                ),
                "required_skills": ["Python", "FastAPI", "PostgreSQL",
                                    "Redis", "Docker", "Kubernetes",
                                    "LangChain"],
            },
        )
    assert response.status_code == 201
    analysis = response.json()
    assert isinstance(analysis["id"], int)
    assert analysis["candidate_name"] == "Strong Candidate"
    # Kubernetes is the only required skill missing from the resume.
    assert analysis["missing_skills"] == ["Kubernetes"]
    assert set(analysis["matched_skills"]) == {
        "Python", "FastAPI", "PostgreSQL", "Redis", "Docker", "LangChain",
    }
    # Extra skills in the resume are extracted too.
    assert "React" in analysis["extracted_skills"]
    assert "RAG" in analysis["extracted_skills"]
    assert 0 <= analysis["match_score"] <= 100
    assert analysis["match_score"] > 60
    assert 0 <= analysis["keyword_score"] <= 100


def test_resume_scoring_via_job_id():
    with TestClient(app) as client:
        job = client.post(
            "/api/jobs",
            json={
                "title": "Frontend Developer",
                "description": "React and TypeScript with Node.js.",
                "required_skills": ["React", "TypeScript", "Node.js"],
            },
        ).json()

        response = client.post(
            "/api/resumes",
            json={
                "candidate_name": "Frontend Candidate",
                "resume_text": "React and JavaScript developer. "
                               "Some Node.js APIs.",
                "job_id": job["id"],
            },
        )
    assert response.status_code == 201
    analysis = response.json()
    assert analysis["job_id"] == job["id"]
    assert analysis["matched_skills"] == ["React", "Node.js"]
    assert analysis["missing_skills"] == ["TypeScript"]


def test_resume_with_unknown_job_id_returns_404():
    with TestClient(app) as client:
        response = client.post(
            "/api/resumes",
            json={
                "candidate_name": "Nobody",
                "resume_text": "Python developer.",
                "job_id": 999999,
            },
        )
    assert response.status_code == 404


def test_resume_skills_extracted_from_jd_when_no_skill_list():
    with TestClient(app) as client:
        response = client.post(
            "/api/resumes",
            json={
                "candidate_name": "JD Only Candidate",
                "resume_text": "Django and PostgreSQL developer, some Docker.",
                "job_description": "Django, PostgreSQL, Docker and AWS.",
            },
        )
    assert response.status_code == 201
    analysis = response.json()
    assert set(analysis["required_skills"]) == {
        "Django", "PostgreSQL", "Docker", "AWS",
    }
    assert analysis["missing_skills"] == ["AWS"]


def test_list_resumes_ranked_by_match_score():
    with TestClient(app) as client:
        weak = client.post(
            "/api/resumes",
            json={
                "candidate_name": "Weak Candidate",
                "resume_text": "I know HTML and CSS and a little JavaScript.",
                "required_skills": ["Python", "FastAPI", "Docker",
                                    "Kubernetes", "AWS"],
            },
        ).json()
        strong = client.post(
            "/api/resumes",
            json={
                "candidate_name": "Top Candidate",
                "resume_text": "Python FastAPI Docker Kubernetes AWS. "
                               "Python APIs on AWS with Docker.",
                "required_skills": ["Python", "FastAPI", "Docker",
                                    "Kubernetes", "AWS"],
            },
        ).json()

        listed = client.get("/api/resumes")
    assert listed.status_code == 200
    resumes = listed.json()
    # The whole list is sorted by match_score, highest first.
    scores = [item["match_score"] for item in resumes]
    assert scores == sorted(scores, reverse=True)
    # And the strong candidate ranks above the weak one.
    ids_in_order = [item["id"] for item in resumes]
    assert strong["match_score"] > weak["match_score"]
    assert ids_in_order.index(strong["id"]) < ids_in_order.index(weak["id"])


def test_get_resume_by_id_and_404():
    with TestClient(app) as client:
        created = client.post(
            "/api/resumes",
            json={
                "candidate_name": "Fetch Me",
                "resume_text": "Python and SQL developer.",
                "required_skills": ["Python", "SQL"],
            },
        ).json()

        fetched = client.get(f"/api/resumes/{created['id']}")
        assert fetched.status_code == 200
        assert fetched.json()["candidate_name"] == "Fetch Me"
        assert fetched.json()["matched_skills"] == ["Python", "SQL"]

        missing = client.get("/api/resumes/999999")
        assert missing.status_code == 404


def test_validation_errors():
    with TestClient(app) as client:
        # Missing required fields.
        assert client.post("/api/jobs", json={}).status_code == 422
        assert client.post(
            "/api/resumes", json={"candidate_name": "No Resume"}
        ).status_code == 422
        # Empty strings are rejected too.
        assert client.post(
            "/api/resumes",
            json={"candidate_name": "", "resume_text": "Python"},
        ).status_code == 422
