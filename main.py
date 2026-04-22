from fastapi import FastAPI
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from pydantic import BaseModel
from typing import List

from modules.FormatText import FormatText

# =========================
# Load model ONCE
# =========================
model = SentenceTransformer("./match and score/models/mnr_1").cpu()

app = FastAPI()


# =========================
# Request Schemas
# =========================
class JobDescription(BaseModel):
    job_title: str
    industry: str
    required_skills: List[str]
    requirements: List[str]
    responsibilities: List[str]
    education: List[str]


class Resume(BaseModel):
    role: str
    industry: str
    skills: List[str]
    years_of_experience: int
    work_experience: List[str]
    education: List[str]


class RequestBody(BaseModel):
    resumes: List[Resume]
    job_description: JobDescription


# =========================
# Routes
# =========================
@app.get("/")
def read_root():
    return {"message": "JD Matcher API running"}


@app.post("/api/match-resume-jd")
def match_resume(item: RequestBody):

    resumes = item.resumes
    job_description = item.job_description

    # -------------------------
    # JD embedding
    # -------------------------
    jd_text = FormatText.jd(job_description)
    jd_embedding = model.encode(
        jd_text,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # -------------------------
    # Resume embeddings
    # -------------------------
    resume_texts = [FormatText.resume(r) for r in resumes]

    resume_embeddings = model.encode(
        resume_texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # -------------------------
    # Scoring
    # -------------------------
    threshold = 0.670
    scores = []

    for i, emb in enumerate(resume_embeddings):
        score = float(jd_embedding @ emb) #It is equal to cosine similarity after normalized emvedding

        if score >= threshold:
            scores.append({
                "score": float(score),
                "resume": resumes[i]
            })
        print(score)
    
    # -------------------------
    # Response
    # -------------------------
    return {
        "valid_candidates": scores,
        "total_resumes": len(resumes),
        "matched": len(scores),
        "message": (
            "None of candidates fit the role!"
            if len(scores) == 0
            else f"{len(scores)} out of {len(resumes)} candidates fit the role!"
        )
    }