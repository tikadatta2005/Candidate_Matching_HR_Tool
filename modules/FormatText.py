class FormatText:

    @staticmethod
    def jd(job_description):
        return f"""[JOB]
Role: {job_description.job_title}
Industry: {job_description.industry}

Key Skills: {", ".join(job_description.required_skills)}
Skills: {", ".join(job_description.required_skills)}

Requirements:
{". ".join(job_description.requirements)}

Responsibilities:
{". ".join(job_description.responsibilities)}

Education:
{", ".join(job_description.education)}
"""

    @staticmethod
    def resume(re):
        return f"""[RESUME]
Role: {re.role}
Industry: {re.industry}

Key Skills: {", ".join(re.skills)}
Skills: {", ".join(re.skills)}

Experience: {re.years_of_experience} years

Work Experience:
{". ".join(re.work_experience)}

Education:
{", ".join(re.education)}
"""