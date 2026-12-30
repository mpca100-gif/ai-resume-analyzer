"""SQLite database layer for the AI Resume Analyzer backend.

Only the Python standard library is used (sqlite3 + json), so there is
no extra database dependency to install. Lists (skills) are stored as
JSON text in TEXT columns and converted back to Python lists on read.
"""

import json
import os
import sqlite3
from datetime import datetime, timezone

# Folder that contains this file, i.e. the backend folder.
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))


def get_db_path():
    """Return the database file path.

    The APP_DB_PATH environment variable wins when it is set (the tests
    use this to point at a temporary file). Otherwise the database
    lives next to this file as app.db.
    """
    return os.environ.get("APP_DB_PATH", os.path.join(BACKEND_DIR, "app.db"))


def get_connection():
    """Open a new SQLite connection that returns rows as dict-like objects."""
    conn = sqlite3.connect(get_db_path())
    conn.row_factory = sqlite3.Row
    return conn


def _now():
    """Current UTC time as an ISO-8601 string, for created_at columns."""
    return datetime.now(timezone.utc).isoformat()


def init_db():
    """Create the tables if they do not exist yet. Safe to call repeatedly."""
    conn = get_connection()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                required_skills TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS resumes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                candidate_name TEXT NOT NULL,
                resume_text TEXT NOT NULL,
                job_id INTEGER,
                job_description TEXT NOT NULL DEFAULT '',
                required_skills TEXT NOT NULL DEFAULT '[]',
                extracted_skills TEXT NOT NULL DEFAULT '[]',
                matched_skills TEXT NOT NULL DEFAULT '[]',
                missing_skills TEXT NOT NULL DEFAULT '[]',
                match_score REAL NOT NULL DEFAULT 0,
                keyword_score REAL NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (job_id) REFERENCES jobs (id)
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def _job_row_to_dict(row):
    """Convert a jobs table row into a plain dict for the API response."""
    return {
        "id": row["id"],
        "title": row["title"],
        "description": row["description"],
        "required_skills": json.loads(row["required_skills"]),
        "created_at": row["created_at"],
    }


def _resume_row_to_dict(row):
    """Convert a resumes table row into a plain dict for the API response."""
    return {
        "id": row["id"],
        "candidate_name": row["candidate_name"],
        "resume_text": row["resume_text"],
        "job_id": row["job_id"],
        "job_description": row["job_description"],
        "required_skills": json.loads(row["required_skills"]),
        "extracted_skills": json.loads(row["extracted_skills"]),
        "matched_skills": json.loads(row["matched_skills"]),
        "missing_skills": json.loads(row["missing_skills"]),
        "match_score": row["match_score"],
        "keyword_score": row["keyword_score"],
        "created_at": row["created_at"],
    }


def create_job(title, description, required_skills):
    """Insert one job and return it as a dict (including its new id)."""
    conn = get_connection()
    try:
        cursor = conn.execute(
            "INSERT INTO jobs (title, description, required_skills, created_at) "
            "VALUES (?, ?, ?, ?)",
            (title, description, json.dumps(required_skills), _now()),
        )
        conn.commit()
        job_id = cursor.lastrowid
    finally:
        conn.close()
    return get_job(job_id)


def list_jobs():
    """Return all jobs, oldest first."""
    conn = get_connection()
    try:
        rows = conn.execute("SELECT * FROM jobs ORDER BY id ASC").fetchall()
    finally:
        conn.close()
    return [_job_row_to_dict(row) for row in rows]


def get_job(job_id):
    """Return one job by id, or None if it does not exist."""
    conn = get_connection()
    try:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    finally:
        conn.close()
    return _job_row_to_dict(row) if row is not None else None


def create_resume(candidate_name, resume_text, job_id, job_description,
                  required_skills, extracted_skills, matched_skills,
                  missing_skills, match_score, keyword_score):
    """Insert one analysed resume and return it as a dict (with its new id)."""
    conn = get_connection()
    try:
        cursor = conn.execute(
            "INSERT INTO resumes (candidate_name, resume_text, job_id, "
            "job_description, required_skills, extracted_skills, matched_skills, "
            "missing_skills, match_score, keyword_score, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                candidate_name,
                resume_text,
                job_id,
                job_description,
                json.dumps(required_skills),
                json.dumps(extracted_skills),
                json.dumps(matched_skills),
                json.dumps(missing_skills),
                match_score,
                keyword_score,
                _now(),
            ),
        )
        conn.commit()
        resume_id = cursor.lastrowid
    finally:
        conn.close()
    return get_resume(resume_id)


def list_resumes():
    """Return all resumes ranked by match_score, highest first."""
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT * FROM resumes ORDER BY match_score DESC, id ASC"
        ).fetchall()
    finally:
        conn.close()
    return [_resume_row_to_dict(row) for row in rows]


def get_resume(resume_id):
    """Return one resume analysis by id, or None if it does not exist."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM resumes WHERE id = ?", (resume_id,)
        ).fetchone()
    finally:
        conn.close()
    return _resume_row_to_dict(row) if row is not None else None
