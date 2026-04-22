🧠 JD Matcher (MiniLM + MNR)

⚙️ Core Model
Built a JD ↔ Resume matcher using all-MiniLM-L6-v2, fine-tuned with Multiple Negatives Ranking (MNR) to improve true semantic matching instead of keyword overlap.

🧩 Structuring Layer
Used Qwen2.5-0.5B-Instruct to convert raw resumes and job descriptions into clean JSON, making comparisons more consistent and meaningful.

🚀 Deployment Choice
The live API runs only MiniLM since it’s lightweight and fast. Qwen is excluded from deployment because it’s too heavy for free hosting.

🎯 Threshold Insight
After testing multiple values, the best performance comes around 0.675–0.685, with ~0.68 giving the right balance between precision and recall.

🧪 Demo
A simple demo is available where you can select predefined resumes and a job description, run the matcher, and review ranked candidates.

💡 Takeaway
A well-tuned small model with the right threshold can deliver strong real-world results without relying on large LLMs.