


import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="Fake Job Detector",
    page_icon="🛡️",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background-color: #F4F7FC;
}
.main-title {
    font-size: 38px;
    font-weight: bold;
    color: #163B65;
}
.subtitle {
    color: #60758C;
    font-size: 17px;
}
div.stButton > button {
    background-color: #1769AA;
    color: white;
    border-radius: 9px;
    height: 48px;
    font-weight: bold;
    width: 100%;
}
div.stButton > button:hover {
    background-color: #0D4778;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ---------------- TRAIN MODEL ----------------

@st.cache_resource
def train_model():

    data = pd.read_csv("fake_job_postings_dataset.csv.csv")

    data = data.dropna(subset=["fraudulent"])

    data["title"] = data["title"].fillna("")
    data["description"] = data["description"].fillna("")

    X = data["title"] + " " + data["description"]
    y = data["fraudulent"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    tfidf = TfidfVectorizer(
        max_features=5000,
        stop_words="english"
    )

    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_tfidf, y_train)

    predictions = model.predict(X_test_tfidf)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "matrix": confusion_matrix(
            y_test, predictions
        )
    }

    return model, tfidf, data, metrics


# ---------------- LOAD MODEL ----------------

try:
    model, tfidf, data, metrics = train_model()

except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# ---------------- SIDEBAR ----------------

st.sidebar.title("🛡️ Job Detector")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Check a Job", "Model Performance", "About Project"]
)

st.sidebar.markdown("---")
st.sidebar.success("Machine Learning Model Ready")


# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.markdown(
        '<p class="main-title">FAKE JOB DETECTION</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">AI-powered job posting screening system</p>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Job Records", len(data))
    c2.metric("Genuine Jobs", int((data["fraudulent"] == 0).sum()))
    c3.metric("Fake Jobs", int((data["fraudulent"] == 1).sum()))

    st.markdown("### Welcome to Fake Job Detector")

    st.write(
        "This system uses Natural Language Processing "
        "and Machine Learning to identify potentially "
        "fraudulent job postings."
    )

    st.info(
        "Go to 'Check a Job' to analyze a job posting."
    )

    st.markdown("### How it works")

    st.write("""
    1. Enter the job title and description.
    2. The system processes the text using TF-IDF.
    3. Logistic Regression analyses the text.
    4. The system displays a prediction and risk score.
    """)


# ---------------- CHECK A JOB ----------------

elif page == "Check a Job":

    st.title("🔍 Check Job Authenticity")

    st.write("Enter the job details below.")

    title = st.text_input("Job Title")

    company = st.text_input("Company Name")

    location = st.text_input("Job Location")

    description = st.text_area(
        "Job Description",
        height=180,
        placeholder="Paste the complete job description here..."
    )

    if st.button("Analyze Job"):

        if not title.strip() or not description.strip():

            st.warning("Please enter the job title and description.")

        else:

            job_text = title + " " + description

            job_vector = tfidf.transform([job_text])

            prediction = model.predict(job_vector)[0]

            probabilities = model.predict_proba(job_vector)[0]

            fake_index = list(model.classes_).index(1)

            fake_score = probabilities[fake_index] * 100

            st.markdown("---")
            st.subheader("Analysis Result")

            if prediction == 1:

                st.error("🚨 POTENTIALLY FAKE JOB")

            else:

                st.success("✅ JOB APPEARS GENUINE")

            st.write(
                f"Model fake-score: {fake_score:.2f}%"
            )

            st.progress(float(fake_score / 100))

            st.caption(
                "This score is the model's estimate, not a verified "
                "probability of fraud."
            )

            # Suspicious phrase indicators

            text = (title + " " + description).lower()

            warning_phrases = [
                "registration fee",
                "pay money",
                "bank details",
                "guaranteed income",
                "no experience required",
                "earn money daily",
                "urgent hiring",
                "send money"
            ]

            found = [
                phrase for phrase in warning_phrases
                if phrase in text
            ]

            st.markdown("### ⚠️ Warning Indicators")

            if found:

                for phrase in found:
                    st.warning(f"Suspicious phrase found: {phrase}")

            else:

                st.info("No listed suspicious phrases were found.")

            st.markdown("### Job Information")

            st.write("**Title:**", title)
            st.write("**Company:**", company if company else "Not provided")
            st.write("**Location:**", location if location else "Not provided")

            # Download report

            report = f"""
FAKE JOB DETECTION REPORT

Job Title: {title}
Company: {company}
Location: {location}

Prediction: {"Potentially Fake" if prediction == 1 else "Appears Genuine"}

Model Fake-Score: {fake_score:.2f}%

Warning Indicators: {", ".join(found) if found else "None found"}

Note: This is an automated screening result, not proof of fraud.
Verify the employer independently before sharing money or personal details.
"""

            st.download_button(
                "📥 Download Analysis Report",
                data=report,
                file_name="job_analysis_report.txt",
                mime="text/plain"
            )


# ---------------- MODEL PERFORMANCE ----------------

elif page == "Model Performance":

    st.title("📊 Model Performance")

    st.write("Evaluation results on the held-out test dataset.")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")
    c2.metric("Precision", f"{metrics['precision']*100:.2f}%")
    c3.metric("Recall", f"{metrics['recall']*100:.2f}%")
    c4.metric("F1 Score", f"{metrics['f1']*100:.2f}%")

    st.subheader("Confusion Matrix")

    matrix = pd.DataFrame(
        metrics["matrix"],
        index=["Actual Real", "Actual Fake"],
        columns=["Predicted Real", "Predicted Fake"]
    )

    st.dataframe(matrix, use_container_width=True)

    st.caption(
        "These metrics describe performance on the test split, "
        "not guaranteed performance on every new job posting."
    )


# ---------------- ABOUT PROJECT ----------------

elif page == "About Project":

    st.title("📚 About Our Project")

    st.write("""
    Fake Job Detection is a Machine Learning project
    developed to identify potentially fraudulent job postings.

    Technologies Used:

    - Python
    - Pandas
    - Scikit-learn
    - TF-IDF Vectorization
    - Logistic Regression
    - Streamlit

    Main Objectives:

    - Analyze job descriptions.
    - Identify suspicious job postings.
    - Classify jobs as Real or Fake.
    - Help job seekers identify potential risks.
    """)

    st.info(
        "The system is an educational screening tool. "
        "It cannot independently verify a company's identity."
    )
