from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from pypdf import PdfReader
import json
import torch
import os


class PDFToJSON:
    def __init__(self):
        adapter_path = rf"{os.path.abspath(
                os.path.join(os.path.dirname(__file__), "../../pdf_to_json/models/checkpoint-1000")
            )}"
        base_model_name = "Qwen/Qwen2.5-0.5B-Instruct"
        
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            dtype=torch.float32,   # CPU safe
            device_map="cpu"
        )
        self.model = PeftModel.from_pretrained(model, adapter_path)
        print("Model Initialized and ready!")

    def extract_text(self, resume_pdfs):
        self.resume_pdfs = resume_pdfs
        all_resume_text = []

        for pdf in resume_pdfs:
            pdf_text = []
            reader = PdfReader(pdf)

            for page in reader.pages:
                text = page.extract_text()
                if text:
                    pdf_text.append(text.strip())

            all_resume_text.append("\n".join(pdf_text).strip())

        self.resumes = all_resume_text

    def generate_json(self):
        responses = []

        for resume in self.resumes:
            prompt = f"""You are a strict information extraction model.
Return ONLY valid JSON.

Extract:
- name
- email
- skills
- experience
- education

Resume:
{resume}
"""

            inputs = self.tokenizer(prompt, return_tensors="pt")

            with torch.no_grad():
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=512
                )

            response = self.tokenizer.decode(output[0], skip_special_tokens=True)

            # Try extracting JSON safely
            try:
                json_start = response.find("{")
                json_end = response.rfind("}") + 1
                json_str = response[json_start:json_end]

                parsed = json.loads(json_str)
                responses.append(parsed)

            except Exception:
                responses.append({"error": "Invalid JSON", "raw": response})

        self.responses = responses
        return responses

    def get_all_jsons(self):
        return self.responses

    def clean(self):
        self.resume_pdfs = []
        self.responses = []
        self.resumes = []