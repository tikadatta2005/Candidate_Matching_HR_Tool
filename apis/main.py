from fastapi import FastAPI, UploadFile, File, Form
from typing import List
import json
import time
import os
import uuid

from modules.pdf_to_json import PDFToJSON
from modules.comparison import CompareData

app = FastAPI()

pdf_to_json = PDFToJSON()
compare = CompareData()

THRESHOLD = 0.675


# ---------------------------------------------
# HEALTH CHECK
# ---------------------------------------------
@app.get("/")
def home():
    return {"status": "ATS API Running 🚀"}


# ---------------------------------------------
# MAIN MATCHING ENDPOINT
# ---------------------------------------------
@app.post("/match-resumes/")
async def match_resumes(
    jd: str = Form(...),
    files: List[UploadFile] = File(...)
):
    start_time = time.time()

    print("\n================= NEW REQUEST =================\n")

    # -----------------------------------------
    # Parse JD
    # -----------------------------------------
    print("📌 Step 1: Parsing Job Description...")
    try:
        jd = json.loads(jd)
        print("✅ JD parsed successfully\n")
    except Exception as e:
        print("❌ JD parsing failed")
        return {"error": "Invalid JD format", "details": str(e)}

    results = []

    temp_dir = "./temp"
    os.makedirs(temp_dir, exist_ok=True)

    print(f"📥 Total resumes received: {len(files)}\n")

    # -----------------------------------------
    # PROCESS EACH RESUME
    # -----------------------------------------
    for idx, file in enumerate(files):

        print(f"\n---------------------------------------------")
        print(f"📄 Processing Resume {idx + 1}/{len(files)}: {file.filename}")
        print(f"---------------------------------------------")

        # ✅ UNIQUE FILE NAME (IMPORTANT FOR PUBLIC APIS)
        file_path = os.path.join(temp_dir, f"{uuid.uuid4()}.pdf")

        try:
            # STEP 1: Save file
            print("💾 Step 1: Saving file...")
            with open(file_path, "wb") as f:
                f.write(await file.read())
            print("✅ File saved")

            # STEP 2: Extract text
            print("📄 Step 2: Extracting PDF text...")
            resume_texts = pdf_to_json.extract_text([file_path])
            print("✅ Text extracted")

            # STEP 3: Convert to JSON
            print("🧠 Step 3: Generating structured JSON...")
            resume_json = pdf_to_json.generate_json(resume_texts)[0]
            print("✅ JSON generated")

            # STEP 4: Process text
            print("⚙️ Step 4: Preparing embeddings input...")
            processed_resume = compare.process_resume(resume_json)
            processed_jd = compare.process_jd(jd)
            print("✅ Text processed")

            # STEP 5: Encoding
            print("🔢 Step 5: Generating embeddings...")
            resume_emb = compare.encode(processed_resume)
            jd_emb = compare.encode(processed_jd)
            print("✅ Embeddings created")

            # STEP 6: Similarity
            print("📊 Step 6: Calculating similarity score...")
            score = compare.compare(resume_emb, jd_emb)
            print(f"📊 Score: {score}")

            # STEP 7: Name extraction
            name = resume_json.get("name", "Unknown")

            # STEP 8: Filter
            if score >= THRESHOLD:
                print("✅ Candidate QUALIFIED")
                results.append({
                    "name": name,
                    "score": float(score),
                    "resume": resume_json
                })
            else:
                print("❌ Candidate rejected (below threshold)")

        finally:
            # -----------------------------------------
            # 🧹 DELETE FILE AFTER PROCESSING
            # -----------------------------------------
            if os.path.exists(file_path):
                os.remove(file_path)
                print(f"🧹 Deleted temp file")

    # ---------------------------------------------
    # FINAL RESPONSE
    # ---------------------------------------------
    end_time = time.time()

    print("\n================= PROCESS COMPLETE =================\n")

    return {
        "threshold": THRESHOLD,
        "total_matched": len(results),
        "processing_time_seconds": round(end_time - start_time, 2),
        "candidates": results
    }