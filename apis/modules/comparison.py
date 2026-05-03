from sentence_transformers import SentenceTransformer
from pathlib import Path
import torch
import torch.nn.functional as F


class CompareData:
    """
    Converts resume and job description JSON into embeddings
    and compares them using PyTorch cosine similarity.
    """

    def __init__(self, model_path="models/mnr_1"):
        # ---------------------------------------------
        # Resolve absolute path safely
        # ---------------------------------------------
        base_dir = Path(__file__).resolve().parents[1]
        absolute_model_path = base_dir / model_path

        print("📦 Loading model from:", absolute_model_path)

        # Load SentenceTransformer model
        self.model = SentenceTransformer(str(absolute_model_path))

    # ---------------------------------------------
    # RESUME PROCESSING
    # ---------------------------------------------
    def process_resume(self, resume_json):
        resume_text = f"""
[RESUME]
Role: {resume_json.get("role", "")}

Key Skills: {", ".join(resume_json.get("skills", []))}
Skills: {", ".join(resume_json.get("skills", []))}

Experience: {resume_json.get("years_of_experience", 0)} years

Work Experience:
{" . ".join(resume_json.get("work_experience", []))}

Education:
{", ".join(resume_json.get("education", []))}
"""
        return resume_text.strip()

    # ---------------------------------------------
    # JOB DESCRIPTION PROCESSING
    # ---------------------------------------------
    def process_jd(self, jd_json):
        jd_text = f"""
[JOB]
Role: {jd_json.get("job_title", "")}

Key Skills: {", ".join(jd_json.get("required_skills", []))}
Skills: {", ".join(jd_json.get("required_skills", []))}

Requirements:
{" . ".join(jd_json.get("requirements", []))}

Responsibilities:
{" . ".join(jd_json.get("responsibilities", []))}

Education:
{", ".join(jd_json.get("education", []))}
"""
        return jd_text.strip()

    # ---------------------------------------------
    # EMBEDDING GENERATION
    # ---------------------------------------------
    def encode(self, text):
        """
        Convert text into embedding tensor.
        """
        return torch.tensor(
            self.model.encode(
                text,
                convert_to_numpy=True,
                normalize_embeddings=True
            ),
            dtype=torch.float32
        )

    # ---------------------------------------------
    # SIMILARITY CHECK (PYTORCH)
    # ---------------------------------------------
    def compare(self, resume_embedding, jd_embedding):
        """
        Compute cosine similarity using PyTorch.
        """

        # Ensure correct shape: [1, dim]
        resume_embedding = resume_embedding.unsqueeze(0) if resume_embedding.dim() == 1 else resume_embedding
        jd_embedding = jd_embedding.unsqueeze(0) if jd_embedding.dim() == 1 else jd_embedding

        similarity = F.cosine_similarity(
            resume_embedding,
            jd_embedding
        )

        return similarity.item()