
import streamlit as st
import re
import io
from datetime import datetime
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# GALAXY THEME - CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(circle at 10% 10%, #142b52 0%, transparent 35%),
        radial-gradient(circle at 90% 80%, #102a4c 0%, transparent 35%),
        linear-gradient(135deg, #050b18, #0b1428, #101c35);
    color: #ffffff;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #071426, #10294a);
    border-right: 1px solid #38bdf8;
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

h1, h2, h3 {
    color: #7dd3fc !important;
}

p, label, li {
    color: #e2e8f0;
}

.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #0284c7, #38bdf8);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px;
    font-weight: bold;
    transition: 0.3s;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #38bdf8, #0ea5e9);
    color: white;
    border: 1px solid white;
    transform: scale(1.02);
}

div[data-testid="stMetric"] {
    background: rgba(30, 64, 110, 0.45);
    border: 1px solid #38bdf8;
    padding: 18px;
    border-radius: 15px;
}

div[data-testid="stMetric"] label {
    color: #bae6fd !important;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #ffffff !important;
}

.stProgress > div > div > div > div {
    background-color: #38bdf8;
}

[data-testid="stFileUploader"] {
    background: rgba(30, 64, 110, 0.35);
    border: 1px dashed #38bdf8;
    border-radius: 15px;
    padding: 15px;
}

div[data-testid="stTabs"] button {
    color: #bae6fd !important;
}

div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #38bdf8 !important;
}

hr {
    border-color: #2563a5;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# SESSION STATE
# =====================================================

if "page" not in st.session_state:
    st.session_state.page = "Home"

if "resume_text" not in st.session_state:
    st.session_state.resume_text = ""

if "analysis" not in st.session_state:
    st.session_state.analysis = None

if "dashboard_tab" not in st.session_state:
    st.session_state.dashboard_tab = "Overview"


# =====================================================
# SKILLS DATABASE
# =====================================================

SKILLS = [
    "Python", "Java", "C", "C++", "JavaScript",
    "HTML", "CSS", "React", "Angular", "Node.js",
    "SQL", "MySQL", "MongoDB", "PostgreSQL",
    "Machine Learning", "Deep Learning",
    "Artificial Intelligence", "Data Science",
    "Data Analytics", "Pandas", "NumPy",
    "Scikit-learn", "TensorFlow", "PyTorch",
    "NLP", "Natural Language Processing",
    "Streamlit", "Flask", "Django",
    "Git", "GitHub", "Docker",
    "AWS", "Azure", "Google Cloud",
    "Excel", "Power BI", "Tableau",
    "Communication", "Problem Solving",
    "Leadership", "Teamwork",
    "OOP", "DBMS", "Operating Systems",
    "Computer Networks", "Cybersecurity",
    "REST API", "API Development"
]


# =====================================================
# JOB ROLE DATABASE
# =====================================================

JOB_ROLES = {
    "Python Developer": [
        "Python", "SQL", "Django", "Flask",
        "Git", "REST API", "OOP"
    ],

    "Java Developer": [
        "Java", "SQL", "OOP", "Spring Boot",
        "MySQL", "Git", "REST API"
    ],

    "Web Developer": [
        "HTML", "CSS", "JavaScript",
        "React", "Node.js", "Git"
    ],

    "Frontend Developer": [
        "HTML", "CSS", "JavaScript",
        "React", "Angular"
    ],

    "Backend Developer": [
        "Python", "Java", "SQL",
        "Node.js", "REST API", "Docker"
    ],

    "Machine Learning Engineer": [
        "Python", "Machine Learning",
        "Deep Learning", "Pandas",
        "NumPy", "Scikit-learn",
        "TensorFlow"
    ],

    "Data Analyst": [
        "Python", "SQL", "Excel",
        "Power BI", "Tableau",
        "Pandas", "Data Analytics"
    ],

    "AI Engineer": [
        "Python", "Artificial Intelligence",
        "Machine Learning", "Deep Learning",
        "NLP", "TensorFlow"
    ]
}


# =====================================================
# SAMPLE JOB DESCRIPTIONS FOR NLP MATCHING
# =====================================================

JOB_DESCRIPTIONS = {
    "Python Developer": """
    Python programming, SQL, Django, Flask,
    REST API, OOP, Git and backend development.
    """,

    "Java Developer": """
    Java programming, object oriented programming,
    Spring Boot, SQL, MySQL and backend development.
    """,

    "Web Developer": """
    HTML, CSS, JavaScript, React, Node.js,
    responsive websites and web development.
    """,

    "Frontend Developer": """
    HTML, CSS, JavaScript, React, Angular,
    responsive design and user interface development.
    """,

    "Backend Developer": """
    Python, Java, SQL, REST API,
    databases, Docker and server development.
    """,

    "Machine Learning Engineer": """
    Python, Machine Learning, Deep Learning,
    NumPy, Pandas, Scikit-learn and TensorFlow.
    """,

    "Data Analyst": """
    SQL, Python, Excel, Power BI,
    Tableau, data visualization and analytics.
    """,

    "AI Engineer": """
    Artificial Intelligence, Python,
    Machine Learning, Deep Learning and NLP.
    """
}


# =====================================================
# PDF TEXT EXTRACTION
# =====================================================

def extract_resume_text(uploaded_file):

    try:
        pdf_bytes = io.BytesIO(uploaded_file.getvalue())
        reader = PdfReader(pdf_bytes)

        extracted_text = ""

        for page in reader.pages:
            page_text = page.extract_text()

            if page_text:
                extracted_text += page_text + "\n"

        if not extracted_text.strip():
            return None, "No readable text found in the PDF."

        return extracted_text, None

    except Exception as error:
        return None, str(error)


# =====================================================
# SKILL EXTRACTION
# =====================================================

def extract_skills(text):

    found_skills = []

    text_lower = text.lower()

    for skill in SKILLS:

        pattern = r"(?<!\w)" + re.escape(skill.lower()) + r"(?!\w)"

        if re.search(pattern, text_lower):
            found_skills.append(skill)

    return sorted(set(found_skills))


# =====================================================
# SECTION DETECTION
# =====================================================

def detect_sections(text):

    text_lower = text.lower()

    sections = {
        "Contact Information": [
            "email", "phone", "mobile", "linkedin"
        ],

        "Career Objective / Summary": [
            "objective", "career objective",
            "professional summary", "profile summary"
        ],

        "Education": [
            "education", "academic qualification",
            "educational qualification"
        ],

        "Technical Skills": [
            "technical skills", "skills",
            "programming languages"
        ],

        "Projects": [
            "projects", "academic projects",
            "personal projects"
        ],

        "Internship / Experience": [
            "internship", "experience",
            "work experience", "professional experience"
        ],

        "Certifications": [
            "certifications", "certificates",
            "courses"
        ],

        "Achievements": [
            "achievements", "awards",
            "accomplishments"
        ],

        "Professional Links": [
            "github", "linkedin", "portfolio"
        ]
    }

    results = {}

    for section, keywords in sections.items():

        results[section] = any(
            keyword in text_lower for keyword in keywords
        )

    return results


# =====================================================
# RESUME COMPLETENESS SCORE
# =====================================================

def calculate_score(sections, skills):

    section_score = sum(sections.values())

    # Maximum 80 points for section completeness
    section_points = (section_score / len(sections)) * 80

    # Maximum 20 points for detected skills
    skill_points = min(len(skills) * 2, 20)

    total_score = round(section_points + skill_points)

    return min(total_score, 100)


# =====================================================
# JOB RECOMMENDATIONS
# =====================================================

def recommend_jobs(resume_skills):

    recommendations = []

    for role, required_skills in JOB_ROLES.items():

        matched = [
            skill for skill in required_skills
            if skill.lower() in [s.lower() for s in resume_skills]
        ]

        percentage = round(
            (len(matched) / len(required_skills)) * 100
        )

        missing = [
            skill for skill in required_skills
            if skill.lower() not in [s.lower() for s in resume_skills]
        ]

        recommendations.append({
            "role": role,
            "percentage": percentage,
            "matched": matched,
            "missing": missing
        })

    recommendations.sort(
        key=lambda item: item["percentage"],
        reverse=True
    )

    return recommendations


# =====================================================
# TF-IDF AND COSINE SIMILARITY
# =====================================================

def calculate_nlp_matching(resume_text):

    documents = [resume_text]

    role_names = list(JOB_DESCRIPTIONS.keys())

    for role in role_names:
        documents.append(JOB_DESCRIPTIONS[role])

    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        vectors = vectorizer.fit_transform(documents)

        similarity_scores = cosine_similarity(
            vectors[0:1],
            vectors[1:]
        )[0]

        results = []

        for index, role in enumerate(role_names):

            results.append({
                "role": role,
                "score": round(
                    float(similarity_scores[index]) * 100
                )
            })

        results.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return results

    except Exception:
        return []


# =====================================================
# IMPROVEMENT SUGGESTIONS
# =====================================================

def generate_suggestions(sections, skills, score):

    suggestions = []

    for section, present in sections.items():

        if not present:
            suggestions.append(
                f"Add a clear {section} section to your resume."
            )

    if len(skills) < 5:
        suggestions.append(
            "Add more relevant technical skills that you genuinely know."
        )

    if len(skills) >= 5 and len(skills) < 10:
        suggestions.append(
            "Consider including more relevant skills with practical examples."
        )

    if score < 50:
        suggestions.append(
            "Improve the overall structure and completeness of your resume."
        )

    if score >= 50 and score < 75:
        suggestions.append(
            "Strengthen your projects, certifications and experience details."
        )

    if score >= 75:
        suggestions.append(
            "Your resume has good section coverage. Focus on measurable project achievements."
        )

    suggestions.append(
        "Use action verbs such as Developed, Implemented, Designed and Improved."
    )

    suggestions.append(
        "Include project outcomes and measurable results wherever possible."
    )

    suggestions.append(
        "Use a clean, readable layout and consistent formatting."
    )

    suggestions.append(
        "Tailor your resume keywords to each job description."
    )

    return suggestions


# =====================================================
# COMPLETE RESUME ANALYSIS
# =====================================================

def analyze_resume(text):

    skills = extract_skills(text)

    sections = detect_sections(text)

    score = calculate_score(sections, skills)

    job_recommendations = recommend_jobs(skills)

    nlp_results = calculate_nlp_matching(text)

    suggestions = generate_suggestions(
        sections,
        skills,
        score
    )

    return {
        "skills": skills,
        "sections": sections,
        "score": score,
        "recommendations": job_recommendations,
        "nlp_results": nlp_results,
        "suggestions": suggestions,
        "word_count": len(text.split()),
        "character_count": len(text)
    }


# =====================================================
# REPORT GENERATION
# =====================================================

def generate_report(analysis):

    report = []

    report.append("AI-POWERED RESUME ANALYZER")
    report.append("=" * 45)

    report.append(
        f"Generated on: {datetime.now().strftime('%d-%m-%Y %H:%M')}"
    )

    report.append("")

    report.append(
        f"Resume Completeness Score: {analysis['score']}/100"
    )

    report.append("")

    report.append("DETECTED SKILLS")
    report.append("-" * 30)

    if analysis["skills"]:
        report.extend(analysis["skills"])
    else:
        report.append("No predefined skills detected.")

    report.append("")
    report.append("RESUME SECTIONS")
    report.append("-" * 30)

    for section, present in analysis["sections"].items():

        status = "Present" if present else "Missing"

        report.append(f"{section}: {status}")

    report.append("")
    report.append("JOB RECOMMENDATIONS")
    report.append("-" * 30)

    for item in analysis["recommendations"]:

        report.append(
            f"{item['role']}: {item['percentage']}% skill overlap"
        )

    report.append("")
    report.append("NLP JOB MATCHING")
    report.append("-" * 30)

    for item in analysis["nlp_results"]:

        report.append(
            f"{item['role']}: {item['score']}% text similarity"
        )

    report.append("")
    report.append("IMPROVEMENT SUGGESTIONS")
    report.append("-" * 30)

    for suggestion in analysis["suggestions"]:
        report.append(f"- {suggestion}")

    report.append("")
    report.append("NOTE:")
    report.append(
        "This is an educational resume analysis tool. "
        "The score is a heuristic completeness estimate, "
        "not an official ATS score. Job matching results "
        "are based on predefined skills and sample descriptions."
    )

    return "\n".join(report)


# =====================================================
# SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.markdown(
        "<h1 style='text-align:center;'>🌌 RESUME AI</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center;color:#7dd3fc;'>"
        "Your Career Companion</p>",
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### 🧭 Navigation")

    if st.button("🏠 Home", key="nav_home"):
        st.session_state.page = "Home"
        st.rerun()

    if st.button("📊 Resume Dashboard", key="nav_dashboard"):
        st.session_state.page = "Dashboard"
        st.rerun()

    if st.button("💡 About Project", key="nav_about"):
        st.session_state.page = "About"
        st.rerun()

    st.divider()

    st.markdown("### ⚡ Quick Actions")

    if st.button("✨ Analyze Your Resume", key="quick_analyze"):
        st.session_state.page = "Home"
        st.rerun()

    if st.button("🚀 Discover Career Opportunities", key="quick_jobs"):
        st.session_state.dashboard_tab = "Job Recommendations"
        st.session_state.page = "Dashboard"
        st.rerun()

    if st.button("💡 Improve Your Profile", key="quick_improve"):
        st.session_state.dashboard_tab = "Improve Profile"
        st.session_state.page = "Dashboard"
        st.rerun()

    st.divider()

    if st.session_state.analysis is not None:

        st.success("Resume analyzed successfully!")

    else:

        st.info("Upload your PDF resume to begin.")

    st.markdown("---")

    st.caption("AI-Powered Resume Analyzer")
    st.caption("Built with Python and Streamlit")


# =====================================================
# HOME PAGE
# =====================================================

if st.session_state.page == "Home":

    st.markdown(
        "<h1 style='text-align:center;'>"
        "🚀 AI-Powered Resume Analyzer"
        "</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<h4 style='text-align:center;color:#bae6fd;'>"
        "Analyze your resume and discover career opportunities"
        "</h4>",
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown("### 📄 Upload Your Resume")

    st.write(
        "Upload your resume in PDF format to analyze your skills, "
        "resume sections and possible career opportunities."
    )

    uploaded_file = st.file_uploader(
        "Choose your resume PDF",
        type=["pdf"],
        help="Upload a text-based PDF resume."
    )

    if uploaded_file is not None:

        st.success(
            f"Resume uploaded successfully: {uploaded_file.name}"
        )

        if st.button("🔍 Analyze My Resume"):

            with st.spinner("Analyzing your resume... Please wait."):

                extracted_text, error = extract_resume_text(
                    uploaded_file
                )

                if error:

                    st.error(
                        f"Unable to analyze the PDF: {error}"
                    )

                else:

                    analysis = analyze_resume(extracted_text)

                    st.session_state.resume_text = extracted_text
                    st.session_state.analysis = analysis

                    st.success(
                        "Resume analysis completed successfully!"
                    )

                    st.session_state.page = "Dashboard"

                    st.rerun()

    st.markdown("---")

    st.markdown("### ✨ What This Application Can Do")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### 📄 Resume Analysis")
        st.write(
            "Extract resume text, identify skills "
            "and check important sections."
        )

    with col2:
        st.markdown("#### 🎯 Career Matching")
        st.write(
            "Discover suitable job roles using "
            "skills and text similarity."
        )

    with col3:
        st.markdown("#### 💡 Profile Improvement")
        st.write(
            "Get suggestions to improve resume "
            "completeness and presentation."
        )

    st.markdown("---")

    st.markdown(
        "<p style='text-align:center;color:#7dd3fc;'>"
        "Analyze • Discover • Improve"
        "</p>",
        unsafe_allow_html=True
    )


# =====================================================
# DASHBOARD PAGE
# =====================================================

elif st.session_state.page == "Dashboard":

    st.title("📊 Resume Analysis Dashboard")

    if st.session_state.analysis is None:

        st.warning(
            "Please upload and analyze your resume first."
        )

        if st.button("Go to Resume Upload"):

            st.session_state.page = "Home"
            st.rerun()

    else:

        analysis = st.session_state.analysis

        st.markdown(
            "Your resume analysis results are displayed below."
        )

        st.markdown("---")

        tab_names = [
            "Overview",
            "Section Analysis",
            "Skills",
            "Job Recommendations",
            "NLP Matching",
            "Improve Profile"
        ]

        selected_tab = st.radio(
            "Choose Dashboard Section",
            tab_names,
            horizontal=True,
            key="dashboard_tab"
        )

        st.markdown("---")

        # ---------------------------------------------
        # OVERVIEW TAB
        # ---------------------------------------------

        if selected_tab == "Overview":

            st.subheader("✨ Resume Overview")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Completeness Score",
                    f"{analysis['score']}/100"
                )

            with col2:
                st.metric(
                    "Skills Detected",
                    len(analysis["skills"])
                )

            with col3:
                st.metric(
                    "Word Count",
                    analysis["word_count"]
                )

            st.markdown("### 📈 Resume Completeness")

            st.progress(
                analysis["score"] / 100
            )

            st.write(
                f"Your resume completeness estimate is "
                f"**{analysis['score']}%**."
            )

            st.caption(
                "This is a heuristic score based on detected sections "
                "and skills, not an official ATS score."
            )

            if analysis["score"] >= 75:

                st.success(
                    "Good section coverage! Keep improving your project details."
                )

            elif analysis["score"] >= 50:

                st.info(
                    "Your resume has a moderate level of completeness. "
                    "Check the missing sections."
                )

            else:

                st.warning(
                    "Your resume needs more relevant sections and skills."
                )

            st.markdown("### 🏆 Top Job Matches")

            for item in analysis["recommendations"][:3]:

                st.write(
                    f"**{item['role']}** — "
                    f"{item['percentage']}% skill overlap"
                )

                st.progress(
                    item["percentage"] / 100
                )

        # ---------------------------------------------
        # SECTION ANALYSIS TAB
        # ---------------------------------------------

        elif selected_tab == "Section Analysis":

            st.subheader("📑 Resume Section Analysis")

            st.write(
                "The following sections were checked in your resume."
            )

            for section, present in analysis["sections"].items():

                col1, col2 = st.columns([4, 1])

                with col1:
                    st.write(f"**{section}**")

                with col2:

                    if present:
                        st.success("Present")
                    else:
                        st.error("Missing")

            present_count = sum(
                analysis["sections"].values()
            )

            total_count = len(analysis["sections"])

            st.markdown("---")

            st.metric(
                "Sections Detected",
                f"{present_count}/{total_count}"
            )

            st.progress(
                present_count / total_count
            )

        # ---------------------------------------------
        # SKILLS TAB
        # ---------------------------------------------

        elif selected_tab == "Skills":

            st.subheader("🛠️ Detected Skills")

            if analysis["skills"]:

                st.write(
                    f"**Total skills detected: "
                    f"{len(analysis['skills'])}**"
                )

                cols = st.columns(3)

                for index, skill in enumerate(
                    analysis["skills"]
                ):

                    with cols[index % 3]:

                        st.markdown(
                            f"""
                            <div style="
                                background:rgba(14,165,233,0.16);
                                border:1px solid #38bdf8;
                                border-radius:10px;
                                padding:12px;
                                margin:5px;
                                text-align:center;
                                color:white;">
                                ✨ {skill}
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

            else:

                st.warning(
                    "No skills from the predefined skills list were detected."
                )

            st.caption(
                "Skill detection uses predefined keywords. "
                "It may not identify every skill or understand context."
            )

        # ---------------------------------------------
        # JOB RECOMMENDATIONS TAB
        # ---------------------------------------------

        elif selected_tab == "Job Recommendations":

            st.subheader("🚀 Recommended Career Opportunities")

            st.write(
                "These recommendations are based on the overlap "
                "between detected resume skills and predefined job skills."
            )

            for item in analysis["recommendations"]:

                with st.container(border=True):

                    st.markdown(
                        f"### 💼 {item['role']}"
                    )

                    st.metric(
                        "Skill Overlap",
                        f"{item['percentage']}%"
                    )

                    st.progress(
                        item["percentage"] / 100
                    )

                    st.markdown("**Matched Skills**")

                    if item["matched"]:

                        st.write(
                            ", ".join(item["matched"])
                        )

                    else:

                        st.write("No matching skills detected.")

                    st.markdown("**Skills to Consider Learning**")

                    if item["missing"]:

                        st.write(
                            ", ".join(item["missing"])
                        )

                    else:

                        st.success(
                            "All listed skills matched."
                        )

        # ---------------------------------------------
        # NLP MATCHING TAB
        # ---------------------------------------------

        elif selected_tab == "NLP Matching":

            st.subheader("🧠 NLP-Based Job Matching")

            st.write(
                "TF-IDF and Cosine Similarity are used to compare "
                "resume text with predefined sample job descriptions."
            )

            if analysis["nlp_results"]:

                for item in analysis["nlp_results"]:

                    st.markdown(
                        f"**{item['role']}**"
                    )

                    st.progress(
                        item["score"] / 100
                    )

                    st.write(
                        f"Text similarity: {item['score']}%"
                    )

                    st.markdown("")

            else:

                st.warning(
                    "Unable to calculate text similarity for this resume."
                )

            st.caption(
                "Similarity is a text-comparison measure. "
                "It is not a hiring probability or an employer's ATS result."
            )

        # ---------------------------------------------
        # IMPROVE PROFILE TAB
        # ---------------------------------------------

        elif selected_tab == "Improve Profile":

            st.subheader("💡 Resume Improvement Suggestions")

            st.write(
                "Use these suggestions to improve the clarity "
                "and completeness of your resume."
            )

            for index, suggestion in enumerate(
                analysis["suggestions"],
                start=1
            ):

                st.markdown(
                    f"""
                    <div style="
                        background:rgba(30,64,110,0.45);
                        border-left:4px solid #38bdf8;
                        border-radius:8px;
                        padding:13px;
                        margin:8px 0;">
                        <span style="color:#7dd3fc;">
                            <b>{index}.</b>
                        </span>
                        {suggestion}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        # ---------------------------------------------
        # DOWNLOAD REPORT
        # ---------------------------------------------

        st.markdown("---")

        st.subheader("📥 Download Your Analysis Report")

        report = generate_report(analysis)

        st.download_button(
            label="⬇️ Download Resume Analysis Report",
            data=report,
            file_name="Resume_Analysis_Report.txt",
            mime="text/plain"
        )

        if st.button("🔄 Analyze Another Resume"):

            st.session_state.analysis = None
            st.session_state.resume_text = ""
            st.session_state.page = "Home"

            st.rerun()


# =====================================================
# ABOUT PROJECT PAGE
# =====================================================

elif st.session_state.page == "About":

    st.title("🌌 About AI-Powered Resume Analyzer")

    st.markdown(
        "### 📌 Project Description"
    )

    st.write(
        """
        AI-Powered Resume Analyzer is a Python-based web application
        designed to analyze PDF resumes and help users understand
        their resume completeness, skills and possible career paths.

        The application extracts resume text, identifies predefined
        skills, checks important resume sections and compares resume
        content with sample job descriptions.
        """
    )

    st.markdown("---")

    st.markdown("### 🎯 Project Objectives")

    objectives = [
        "Automate basic resume text extraction.",
        "Identify predefined technical and soft skills.",
        "Check the presence of important resume sections.",
        "Estimate resume completeness.",
        "Recommend career roles based on skill overlap.",
        "Compare resume text with sample job descriptions.",
        "Provide suggestions for resume improvement."
    ]

    for objective in objectives:

        st.markdown(f"✓ {objective}")

    st.markdown("---")

    st.markdown("### 🧰 Technologies Used")

    technologies = [
        ("Python", "Main programming language"),
        ("Streamlit", "Interactive web application framework"),
        ("PyPDF", "PDF text extraction"),
        ("Scikit-learn", "TF-IDF and Cosine Similarity"),
        ("Regular Expressions", "Keyword and skill detection")
    ]

    for technology, description in technologies:

        st.markdown(
            f"**{technology}** — {description}"
        )

    st.markdown("---")

    st.markdown("### ⚙️ Project Workflow")

    workflow = [
        "Upload PDF Resume",
        "Extract Resume Text",
        "Detect Skills and Sections",
        "Calculate Completeness Score",
        "Recommend Job Roles",
        "Perform NLP Text Matching",
        "Generate Improvement Suggestions",
        "Download Analysis Report"
    ]

    for index, step in enumerate(workflow, start=1):

        st.markdown(
            f"**Step {index}:** {step}"
        )

    st.markdown("---")

    st.markdown("### 👩‍💻 Developed By")

    st.markdown(
        """
        **R. V. N. V. Vardhini**

        B.Tech – Computer Science and Engineering

        BVC Engineering College
        """
    )

    st.caption(
        "Academic Project | 2026–2027"
    )

    st.markdown("---")

    st.info(
        "Project limitation: This application uses predefined "
        "skills and sample job descriptions. It does not connect "
        "to live job portals or provide official ATS verification."
    )


# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center;color:#7dd3fc;padding:10px;">
        🌌 AI-Powered Resume Analyzer |
        Built with Python, Streamlit and Scikit-learn
    </div>
    """,
    unsafe_allow_html=True
)
