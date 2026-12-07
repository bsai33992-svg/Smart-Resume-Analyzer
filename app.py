
import streamlit as st
import joblib
from pypdf import PdfReader

st.set_page_config(
    page_title="Smart Resume Analyzer",
    page_icon="📄",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load("resume_analyzer.pkl")

model = load_model()

st.title("Smart Resume Analyzer")
st.subheader("AI-Based Resume Classification System")

st.write("Upload your resume to predict its job category.")

uploaded_file = st.file_uploader(
    "Upload Resume",
    type=["pdf", "txt"]
)

if uploaded_file is not None:

    if uploaded_file.name.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        resume_text = ""

        for page in reader.pages:
            resume_text += page.extract_text() or ""

    else:
        resume_text = uploaded_file.getvalue().decode(
            "utf-8", errors="ignore"
        )

    if len(resume_text.strip()) < 20:
        st.error("Please upload a readable resume.")

    else:
        st.success("Resume uploaded successfully!")

        if st.button("Analyze Resume"):
            prediction = model.predict([resume_text])[0]

            st.subheader("Prediction Result")
            st.success(f"Job Category: {prediction}")
