"""A fictional one-page resume, laid out like a real one. No real person's data."""
import fitz

NAME = "Meera Kapadia"
EMAIL = "meera.kapadia@example.com"
PHONE = "+91 98200 11223"
DEGREE = "B.Tech in Computer Engineering"
INSTITUTION = "Northfield Institute of Technology, Pune"

SECTIONS = [
    ("Summary", "Machine learning engineer focused on retrieval systems, evaluation and reliable "
                "deployment of language-model features. Comfortable across Python services, data "
                "pipelines and product analytics."),
    ("Education", f"{DEGREE}, {INSTITUTION} (2019 - 2023). CGPA 8.9/10. Coursework: data structures, "
                  "databases, machine learning, information retrieval."),
    ("Experience", "ML Engineer, Brightpath Analytics (2023 - present). Built a document question-answering "
                   "service over 40,000 support articles; cut answer latency by 35 percent and added "
                   "offline evaluation with a held-out question set. Intern, Corelane Systems (2022). "
                   "Wrote data-validation jobs for nightly ETL and a dashboard for pipeline failures."),
    ("Projects", "Resume screener: ranks applicants against a job description with embeddings and "
                 "explains each score. Course planner: recommends electives from prerequisites and "
                 "past grades. Expense splitter: a mobile-first web app for shared trips."),
    ("Skills", "Python, SQL, FastAPI, PyTorch, scikit-learn, Postgres, Docker, Git, TypeScript, "
               "React, prompt design, retrieval evaluation, A/B testing."),
    ("Certifications", "Cloud Practitioner (2024). Applied Data Science specialisation (2022)."),
    ("Achievements", "Winner, state-level hackathon 2022 for a flood-alert SMS service. Mentor for the "
                     "college coding club, 2021 - 2023."),
]


def resume_pdf_bytes() -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    y = 50
    page.insert_text((50, y), NAME, fontsize=22, fontname="hebo"); y += 22
    page.insert_text((50, y), f"{EMAIL}  |  {PHONE}  |  Pune, India", fontsize=10); y += 26
    for heading, body in SECTIONS:
        page.insert_text((50, y), heading, fontsize=13, fontname="hebo"); y += 6
        rect = fitz.Rect(50, y, 545, y + 90)
        left = page.insert_textbox(rect, body, fontsize=10)
        y += 90 - max(left, 0) + 14
    data = doc.tobytes()
    doc.close()
    return data
