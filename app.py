
import streamlit as st
import pdfplumber
import re
import plotly.express as px
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# PAGE CONFIGURATION
st.set_page_config(
    page_title="JobFit AI",
    page_icon="💼",
    layout="wide"
)


# TITLE
st.title("💼 JobFit AI")
st.subheader("AI-Powered Resume & Skill Gap Analyzer")

st.write(
    "Upload your resume and paste a Job Description "
    "to analyze your skills and identify skill gaps."
)

st.info(
    "Note: The match score represents text similarity, "
    "not your hiring probability."
)


# SKILLS DATABASE
skills = [
    "Python", "SQL", "Excel", "Power BI", "Tableau",
    "Machine Learning", "Deep Learning", "Data Analysis",
    "Data Visualization", "Statistics", "Pandas", "NumPy",
    "Matplotlib", "Seaborn", "Scikit-learn", "HTML",
    "CSS", "JavaScript", "Java", "C", "C++", "DBMS",
    "MySQL", "PostgreSQL", "Data Cleaning",
    "Data Preprocessing", "Artificial Intelligence",
    "NLP", "TensorFlow", "PyTorch", "Git", "GitHub",
    "Communication", "Problem Solving"
]


# EXTRACT TEXT FROM PDF
def extract_resume_text(uploaded_file):

    text = ""

    with pdfplumber.open(uploaded_file) as pdf:

        for page in pdf.pages:

            page_text = page.extract_text()

            if page_text:
                text += page_text + "\n"

    return text


# EXTRACT SKILLS
def extract_skills(text):

    found_skills = []

    text_lower = text.lower()

    for skill in skills:

        pattern = r"(?<!\w)" + re.escape(skill.lower()) + r"(?!\w)"

        if re.search(pattern, text_lower):
            found_skills.append(skill)

    return found_skills


# CALCULATE SIMILARITY
def calculate_similarity(resume_text, job_description):

    documents = [resume_text, job_description]

    vectorizer = TfidfVectorizer(stop_words="english")

    matrix = vectorizer.fit_transform(documents)

    score = cosine_similarity(
        matrix[0:1],
        matrix[1:2]
    )[0][0]

    return round(score * 100, 2)


# RESUME UPLOAD
st.divider()

st.header("📄 Upload Your Resume")

uploaded_file = st.file_uploader(
    "Upload PDF Resume",
    type=["pdf"]
)


# JOB DESCRIPTION
st.header("📋 Job Description")

job_description = st.text_area(
    "Paste Job Description",
    height=250,
    placeholder="Paste the job description here..."
)


# ANALYZE BUTTON
if st.button("🔍 Analyze Resume", use_container_width=True):

    if uploaded_file is None:

        st.warning("Please upload your resume.")

    elif not job_description.strip():

        st.warning("Please enter the Job Description.")

    else:

        try:

            with st.spinner("Analyzing your resume..."):

                # EXTRACT RESUME TEXT
                resume_text = extract_resume_text(uploaded_file)

                if not resume_text.strip():

                    st.error(
                        "No readable text found. "
                        "Please upload a text-based PDF."
                    )

                else:

                    # EXTRACT SKILLS
                    resume_skills = extract_skills(resume_text)

                    jd_skills = extract_skills(job_description)

                    # MATCHING SKILLS
                    matched_skills = [
                        skill for skill in jd_skills
                        if skill in resume_skills
                    ]

                    # MISSING SKILLS
                    missing_skills = [
                        skill for skill in jd_skills
                        if skill not in resume_skills
                    ]

                    # SIMILARITY SCORE
                    match_score = calculate_similarity(
                        resume_text,
                        job_description
                    )

                    # RESULTS
                    st.divider()

                    st.header("📊 Analysis Results")

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Text Similarity",
                        f"{match_score}%"
                    )

                    col2.metric(
                        "Matched Skills",
                        len(matched_skills)
                    )

                    col3.metric(
                        "Missing Skills",
                        len(missing_skills)
                    )

                    # PROGRESS BAR
                    st.subheader("Overall Similarity")

                    st.progress(int(match_score))

                    # MATCHED SKILLS
                    st.divider()

                    st.subheader("✅ Matching Skills")

                    if matched_skills:

                        for skill in matched_skills:
                            st.success(skill)

                    else:

                        st.write("No matching skills found.")

                    # MISSING SKILLS
                    st.subheader("❌ Missing Skills")

                    if missing_skills:

                        for skill in missing_skills:
                            st.warning(skill)

                    else:

                        st.success("All identified skills matched!")

                    # CHARTS
                    st.divider()

                    st.header("📈 Skill Analysis Dashboard")

                    if jd_skills:

                        chart_data = pd.DataFrame({
                            "Category": [
                                "Matched Skills",
                                "Missing Skills"
                            ],
                            "Count": [
                                len(matched_skills),
                                len(missing_skills)
                            ]
                        })

                        pie_chart = px.pie(
                            chart_data,
                            names="Category",
                            values="Count",
                            title="Matched vs Missing Skills",
                            hole=0.4
                        )

                        st.plotly_chart(
                            pie_chart,
                            use_container_width=True
                        )

                        # BAR CHART
                        skill_status = []

                        for skill in jd_skills:

                            status = (
                                "Matched"
                                if skill in matched_skills
                                else "Missing"
                            )

                            skill_status.append({
                                "Skill": skill,
                                "Status": status
                            })

                        skill_df = pd.DataFrame(skill_status)

                        bar_chart = px.bar(
                            skill_df,
                            x="Skill",
                            color="Status",
                            title="Job Description Skill Comparison"
                        )

                        bar_chart.update_layout(
                            xaxis_tickangle=-45
                        )

                        st.plotly_chart(
                            bar_chart,
                            use_container_width=True
                        )

                    else:

                        st.warning(
                            "No predefined skills found in the Job Description."
                        )

                    # RECOMMENDATIONS
                    st.divider()

                    st.header("🎯 Skill Improvement Recommendations")

                    if missing_skills:

                        st.write(
                            "Consider learning these skills "
                            "based on the Job Description:"
                        )

                        for skill in missing_skills:
                            st.info(f"Recommended: {skill}")

                    else:

                        st.success(
                            "All identified skills are present in your resume!"
                        )

                    # RESUME SKILLS
                    st.divider()

                    st.header("🧠 Skills Found in Resume")

                    if resume_skills:

                        st.write(", ".join(resume_skills))

                    else:

                        st.write("No predefined skills found.")

                    # EXTRACTED TEXT
                    with st.expander("View Extracted Resume Text"):

                        st.text(resume_text)

                    # DOWNLOAD REPORT
                    st.divider()

                    st.header("📥 Download Analysis Report")

                    report = f"""
JOBFIT AI - RESUME ANALYSIS REPORT

TEXT SIMILARITY SCORE: {match_score}%

MATCHED SKILLS:
{', '.join(matched_skills) if matched_skills else 'None'}

MISSING SKILLS:
{', '.join(missing_skills) if missing_skills else 'None'}

SKILLS FOUND IN RESUME:
{', '.join(resume_skills) if resume_skills else 'None'}

JOB DESCRIPTION SKILLS:
{', '.join(jd_skills) if jd_skills else 'None'}

NOTE:
The similarity score measures text similarity.
It is not a hiring probability.
"""

                    st.download_button(
                        label="⬇️ Download Report",
                        data=report,
                        file_name="JobFit_Analysis_Report.txt",
                        mime="text/plain"
                    )

                    st.success(
                        "Resume analysis completed successfully!"
                    )

        except Exception as e:

            st.error(f"Something went wrong: {e}")


# FOOTER
st.divider()

st.caption(
    "JobFit AI | Python | Streamlit | Scikit-learn | "
    "Pandas | Plotly | PDFPlumber"
)