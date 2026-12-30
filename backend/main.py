"""AI Resume Analyzer backend (real FastAPI app).

What it does:
- Stores jobs (title, description, required skills) in SQLite.
- Accepts a resume as plain text, extracts known skills from it, and
  scores it against a job description / required-skills list.
- Scoring combines two signals:
    1. Skill overlap  - how many required skills appear in the resume.
    2. Keyword score  - a BM25-style score of the resume text against
       the important words of the job description.
- Resumes are stored with their analysis and can be listed ranked by
  match_score (best match first).

Run it with:
    uvicorn main:app --reload --port 8001
Then open http://127.0.0.1:8001/docs for the interactive API docs.
"""

import re
from collections import Counter
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import database


# ---------------------------------------------------------------------------
# Known skills dictionary
# ---------------------------------------------------------------------------
# Canonical display names. Matching is case-insensitive, so "python",
# "Python" and "PYTHON" in a resume all count as the skill "Python".
KNOWN_SKILLS = [
    "Python", "FastAPI", "React", "Node.js", "LangChain", "RAG",
    "PostgreSQL", "MongoDB", "Redis", "Docker", "Kubernetes", "AWS",
    "SQL", "JavaScript", "TypeScript", "Django", "Next.js", "Express",
    "Java", "Spring", "Kafka", "Celery", "Qdrant", "Git", "HTML", "CSS",
    "Flask", "PyTorch", "TensorFlow", "Pandas", "NumPy", "GraphQL",
    "MySQL", "SQLite", "Linux", "Azure", "GCP", "Terraform", "Jenkins",
    "Elasticsearch", "RabbitMQ", "Rust", "C++", "Vue", "Angular",
    "Tailwind", "Socket.io",
]

# Common alternative spellings that should count as a known skill.
SKILL_ALIASES = {
    "node": "Node.js",
    "nodejs": "Node.js",
    "postgres": "PostgreSQL",
    "k8s": "Kubernetes",
    "js": "JavaScript",
    "ts": "TypeScript",
    "nextjs": "Next.js",
    "socketio": "Socket.io",
}

# Lowercase name -> canonical display name, for normalising user input.
_CANONICAL = {skill.lower(): skill for skill in KNOWN_SKILLS}
_CANONICAL.update(SKILL_ALIASES)

# Words that carry no meaning for keyword scoring.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "have", "in", "is", "it", "of", "on", "or", "our", "that",
    "the", "this", "to", "we", "will", "with", "you", "your", "who",
    "work", "working", "team", "experience", "years", "year", "role",
    "job", "candidate", "looking", "required", "requirements", "skills",
    "skill", "knowledge", "strong", "good", "ability", "using", "use",
    "used", "build", "building", "develop", "development", "software",
    "engineer", "engineering", "developer", "plus", "etc", "including",
    "responsibilities", "qualifications", "preferred", "must", "should",
}


# ---------------------------------------------------------------------------
# Scoring logic (plain Python, no ML model needed)
# ---------------------------------------------------------------------------
def normalise_skill(name):
    """Return the canonical display name for a skill, if it is known.

    Unknown skills are returned stripped but otherwise unchanged, so a
    required skill like "Figma" still works even though it is not in
    KNOWN_SKILLS.
    """
    cleaned = name.strip()
    return _CANONICAL.get(cleaned.lower(), cleaned)


def normalise_skills(names):
    """Normalise a list of skill names and remove duplicates, keeping order."""
    seen = set()
    result = []
    for name in names or []:
        canonical = normalise_skill(name)
        if canonical and canonical.lower() not in seen:
            seen.add(canonical.lower())
            result.append(canonical)
    return result


def extract_skills(text):
    """Find every known skill mentioned in a piece of text.

    A skill only counts when it appears as its own word, so "SQL" is
    not extracted from "PostgreSQL" and "Java" is not extracted from
    "JavaScript".
    """
    low = (text or "").lower()
    found = []
    for skill in KNOWN_SKILLS:
        pattern = r"(?<![a-z0-9])" + re.escape(skill.lower()) + r"(?![a-z0-9])"
        if re.search(pattern, low):
            found.append(skill)
    # Also check aliases, e.g. "k8s" counts as Kubernetes.
    for alias, canonical in SKILL_ALIASES.items():
        if canonical in found:
            continue
        pattern = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"
        if re.search(pattern, low):
            found.append(canonical)
    return found


def tokenize(text):
    """Split text into lowercase word tokens.

    Dots, plus and hash are kept inside tokens so "node.js", "c++"
    and "c#" stay in one piece. Trailing dots (end of a sentence)
    are trimmed off.
    """
    tokens = re.findall(r"[a-z0-9.+#]+", (text or "").lower())
    return [token.strip(".") for token in tokens if token.strip(".")]


def keyword_terms(job_description, required_skills):
    """Pick the important query words for keyword scoring.

    Words come from the job description with stopwords removed. When
    there is no job description, the required skills themselves are
    used as the query words.
    """
    terms = []
    seen = set()
    for token in tokenize(job_description):
        if token in STOPWORDS or len(token) < 3:
            continue
        if token not in seen:
            seen.add(token)
            terms.append(token)
    if not terms:
        for skill in required_skills:
            for token in tokenize(skill):
                if token not in seen:
                    seen.add(token)
                    terms.append(token)
    return terms


def bm25_keyword_score(query_terms, document_text, avg_len=100, k1=1.5, b=0.75):
    """BM25-style keyword score of a document, normalised to 0-100.

    Each query term that appears in the document adds a score that
    grows with how often the term appears, but with diminishing
    returns (that is the BM25 idea), and longer documents are
    penalised a little so stuffing keywords does not help much.

    Normalisation: if every query term appeared exactly once in a
    document of average length, each term would contribute exactly
    1.0, so dividing the raw score by the number of query terms and
    multiplying by 100 gives a clean 0-100 score (capped at 100).
    """
    if not query_terms:
        return 0.0
    tokens = tokenize(document_text)
    if not tokens:
        return 0.0
    frequencies = Counter(tokens)
    doc_len = len(tokens)
    raw_score = 0.0
    for term in query_terms:
        freq = frequencies.get(term.lower(), 0)
        if freq:
            denominator = freq + k1 * (1 - b + b * doc_len / avg_len)
            raw_score += (freq * (k1 + 1)) / denominator
    normalised = raw_score / len(query_terms) * 100
    return round(min(100.0, normalised), 2)


def analyse_resume(resume_text, job_description, required_skills):
    """Score one resume against a job. Returns a dict of analysis fields.

    match_score (0-100) = 60% skill overlap + 40% keyword score when
    required skills are known. When no required skills are given but a
    job description is, the required skills are first extracted from
    the description itself. With neither, there is nothing to match
    against and the score is 0.
    """
    extracted = extract_skills(resume_text)

    required = normalise_skills(required_skills)
    if not required and job_description:
        # No explicit skill list: take the skills named in the JD.
        required = extract_skills(job_description)

    extracted_lower = {skill.lower() for skill in extracted}
    matched = [s for s in required if s.lower() in extracted_lower]
    # A required skill that is not in KNOWN_SKILLS can still match if
    # its name literally appears in the resume text.
    resume_low = resume_text.lower()
    for skill in required:
        if skill in matched:
            continue
        pattern = r"(?<![a-z0-9])" + re.escape(skill.lower()) + r"(?![a-z0-9])"
        if re.search(pattern, resume_low):
            matched.append(skill)
    # Keep matched/missing in the same order as the required list.
    matched = [s for s in required if s in matched]
    missing = [s for s in required if s not in matched]

    skill_overlap_pct = (100.0 * len(matched) / len(required)) if required else 0.0
    terms = keyword_terms(job_description, required)
    keyword_score = bm25_keyword_score(terms, resume_text)

    if required:
        match_score = round(0.6 * skill_overlap_pct + 0.4 * keyword_score, 2)
    elif terms:
        match_score = round(keyword_score, 2)
    else:
        match_score = 0.0

    return {
        "required_skills": required,
        "extracted_skills": extracted,
        "matched_skills": matched,
        "missing_skills": missing,
        "match_score": match_score,
        "keyword_score": keyword_score,
    }


# ---------------------------------------------------------------------------
# Request bodies (Pydantic models)
# ---------------------------------------------------------------------------
class JobCreate(BaseModel):
    """Body for POST /api/jobs."""

    title: str = Field(..., min_length=1, examples=["Backend Developer"])
    description: str = Field(
        default="",
        examples=["Build APIs with Python and FastAPI. PostgreSQL and Docker."],
    )
    required_skills: List[str] = Field(
        default_factory=list, examples=[["Python", "FastAPI", "PostgreSQL"]]
    )


class ResumeCreate(BaseModel):
    """Body for POST /api/resumes.

    Give either job_id (a job created earlier), or job_description
    and/or required_skills directly. If both are given, the values in
    this body win over the stored job's values.
    """

    candidate_name: str = Field(..., min_length=1, examples=["Asha Verma"])
    resume_text: str = Field(
        ...,
        min_length=1,
        examples=["Python developer. FastAPI, PostgreSQL, Docker, React."],
    )
    job_id: Optional[int] = Field(default=None, examples=[1])
    job_description: Optional[str] = Field(default=None)
    required_skills: Optional[List[str]] = Field(default=None)


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app):
    """Create the database tables when the app starts up."""
    database.init_db()
    yield


app = FastAPI(
    title="AI Resume Analyzer",
    description="Stores jobs, analyses resumes against them, and ranks candidates.",
    version="1.0.0",
    lifespan=lifespan,
)

# Allow any origin so the demo index.html page can call this API
# directly from the browser.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    """Simple health check: is the service up?"""
    return {"status": "ok", "service": "ai-resume-analyzer"}


@app.post("/api/jobs", status_code=201)
def create_job(payload: JobCreate):
    """Create a job and return it with its generated id."""
    return database.create_job(
        title=payload.title.strip(),
        description=payload.description,
        required_skills=normalise_skills(payload.required_skills),
    )


@app.get("/api/jobs")
def list_jobs():
    """List all stored jobs."""
    return database.list_jobs()


@app.post("/api/resumes", status_code=201)
def create_resume(payload: ResumeCreate):
    """Analyse a resume against a job, store it, and return the analysis."""
    job_description = payload.job_description or ""
    required_skills = payload.required_skills

    if payload.job_id is not None:
        job = database.get_job(payload.job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        # Fall back to the stored job's values when the body omits them.
        if not job_description:
            job_description = job["description"]
        if required_skills is None:
            required_skills = job["required_skills"]

    analysis = analyse_resume(payload.resume_text, job_description, required_skills)

    return database.create_resume(
        candidate_name=payload.candidate_name.strip(),
        resume_text=payload.resume_text,
        job_id=payload.job_id,
        job_description=job_description,
        required_skills=analysis["required_skills"],
        extracted_skills=analysis["extracted_skills"],
        matched_skills=analysis["matched_skills"],
        missing_skills=analysis["missing_skills"],
        match_score=analysis["match_score"],
        keyword_score=analysis["keyword_score"],
    )


@app.get("/api/resumes")
def list_resumes():
    """List all resume analyses ranked by match_score, best first."""
    return database.list_resumes()


@app.get("/api/resumes/{resume_id}")
def get_resume(resume_id: int):
    """Return one resume analysis by id, or 404 if it does not exist."""
    resume = database.get_resume(resume_id)
    if resume is None:
        raise HTTPException(status_code=404, detail="Resume not found")
    return resume
