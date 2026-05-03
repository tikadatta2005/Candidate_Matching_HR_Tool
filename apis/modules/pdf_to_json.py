from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from pypdf import PdfReader
import json
import torch
import re
import os


# =========================================================
# ⚙️ CPU OPTIMIZATION
# =========================================================
torch.set_num_threads(max(1, os.cpu_count() - 1))


# =========================================================
# 🧼 TEXT CLEANING
# =========================================================
def clean_resume_text(text: str) -> str:
    """
    Removes PDF noise while preserving structure.
    """

    # Remove control characters (PDF artifacts)
    text = re.sub(r"[\x00-\x1F\x7F]", " ", text)

    # Normalize bullet points
    text = text.replace("•", "-").replace("●", "-").replace("▪", "-")

    # Normalize spacing (keep structure intact)
    text = re.sub(r"[ \t]+", " ", text)

    # Reduce excessive newlines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# =========================================================
# 🧠 STRUCTURE ENFORCEMENT
# =========================================================
def enforce_structure(text: str) -> str:
    """
    Adds clear section boundaries so LLM does NOT mix context.
    """

    sections = [
        "ABOUT", "EXPERIENCE", "EDUCATION",
        "SKILLS", "PROJECTS", "CERTIFICATIONS"
    ]

    for s in sections:
        text = re.sub(
            rf"\b{s}\b",
            f"\n\n===== {s} =====\n",
            text,
            flags=re.I
        )

    return text


# =========================================================
# 🧾 PROMPT BUILDER
# =========================================================
def format_data(input_text):
    """
    Builds strict instruction prompt for JSON extraction.
    """

    schema = {
        "name": None,
        "email": None,
        "location": None,
        "phone": None,
        "linkedin": None,
        "github": None,
        "work_experience": [],
        "skills": [],
        "projects": [],
        "education": [],
        "certifications": []
    }

    return f"""<|im_start|>system
You are a strict JSON extraction engine for resumes.

CRITICAL RULES:
- Output ONLY valid JSON
- Follow schema exactly
- Do NOT hallucinate missing data
- If unsure, return null
- Use [] for missing lists
- No explanations or markdown
<|im_end|>

<|im_start|>user
Extract structured resume data.

Return JSON exactly like this:

{json.dumps(schema, indent=2)}

RESUME:
{input_text}
<|im_end|>
"""


# =========================================================
# 🤖 MAIN PIPELINE
# =========================================================
class PDFToJSON:

    def __init__(self):
        """
        Load base model + LoRA adapter.
        """

        adapter_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "../models/qwen-2.5-v2/checkpoint-1010")
        )

        base_model_name = "Qwen/Qwen2.5-0.5B-Instruct"

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name)

        # Load base model (CPU mode)
        model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.float32,
            device_map="cpu"
        )

        # Attach LoRA adapter
        self.model = PeftModel.from_pretrained(model, adapter_path)

        # Fix padding token issue
        self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model.eval()

        print("✅ Model Initialized and ready!")

    # =====================================================
    # 📄 PDF → TEXT → CLEAN → STRUCTURE
    # =====================================================
    def extract_text(self, resume_pdfs):
        cleaned_resumes = []

        for pdf in resume_pdfs:

            reader = PdfReader(pdf)
            raw_text = []

            # Extract text page by page
            for page in reader.pages:
                text = page.extract_text() or ""
                if text.strip():
                    raw_text.append(text)

            full_text = "\n".join(raw_text)

            # STEP 1: clean noise
            cleaned = clean_resume_text(full_text)

            # STEP 2: enforce section structure
            structured = enforce_structure(cleaned)

            # Save final processed resume
            cleaned_resumes.append(structured)

        return cleaned_resumes

    # =====================================================
    # 🧠 TEXT → JSON EXTRACTION
    # =====================================================
    def generate_json(self, resumes):
        responses = []

        for resume in resumes:

            # Build prompt
            prompt = format_data(resume)

            # Tokenize input
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=1800,
                padding=False,
            )

            # Generate output
            with torch.no_grad():
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=756,
                    do_sample=False,
                    eos_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.05,
                )

            # Remove prompt tokens
            output = output[0][inputs["input_ids"].shape[1]:]

            # Decode response
            response = self.tokenizer.decode(output, skip_special_tokens=True)

            # =================================================
            # 🧾 SAFE JSON PARSING
            # =================================================
            try:
                match = re.search(r"\{.*\}", response, re.DOTALL)

                if not match:
                    raise ValueError("No JSON found")

                parsed = json.loads(match.group())
                responses.append(parsed)

            except Exception as e:
                print(f"❌ Failed parsing resume: {e}")

                responses.append({
                    "error": str(e),
                    "raw": response[:500]
                })

        return responses