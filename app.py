
import streamlit as st
import joblib
import re

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Toxic Comment Detection",
    page_icon="🛡️",
    layout="centered"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.stApp {
    background-color: #87CEEB;
    color: black;
}

h1, h2, h3, p, label, span, div {
    color: black;
}

.main-title {
    text-align: center;
    font-size: 40px;
    font-weight: bold;
    color: black;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    color: black;
}

.stTextArea textarea {
    background-color: white;
    color: black;
    border: 2px solid #1565C0;
    border-radius: 10px;
}

.stButton button {
    background-color: #1565C0;
    color: white;
    border-radius: 10px;
    border: none;
    width: 100%;
    height: 45px;
    font-size: 18px;
    font-weight: bold;
}

.stButton button:hover {
    background-color: #0D47A1;
    color: white;
}

.result-box {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 2px solid #1565C0;
    text-align: center;
    margin-top: 20px;
}

.footer {
    text-align: center;
    font-size: 14px;
    margin-top: 40px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    return joblib.load("toxic_moderation_model.pkl")


try:
    model_data = load_model()
    vectorizer = model_data["vectorizer"]
    model = model_data["model"]

    low_threshold = model_data["low_threshold"]
    high_threshold = model_data["high_threshold"]

except Exception as e:
    st.error("Model file not found. Please run your Jupyter Notebook first.")
    st.stop()


# ---------------- TEXT CLEANING ----------------

def clean_text(text):

    text = str(text)
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ---------------- WEBSITE DESIGN ----------------

st.markdown(
    '<div class="main-title">🛡️ Toxic Comment Detection</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Machine Learning Based Comment Moderation System</div>',
    unsafe_allow_html=True
)

st.write("")

st.markdown("### Welcome!")

st.write(
    "This application detects whether a written comment "
    "is safe or contains toxic language using Machine Learning."
)

st.markdown("### Enter Your Comment")

user_comment = st.text_area(
    "Write your comment below:",
    placeholder="Type your comment here...",
    height=150
)

# ---------------- PREDICTION ----------------

if st.button("🔍 Predict Comment"):

    if user_comment.strip() == "":
        st.warning("Please enter a comment first.")

    else:

        cleaned_comment = clean_text(user_comment)

        comment_vector = vectorizer.transform(
            [cleaned_comment]
        )

        probability = model.predict_proba(
            comment_vector
        )[0][1]

        confidence = probability * 100

        st.markdown("---")
        st.markdown("### Prediction Result")

        if probability < low_threshold:

            st.success("✅ SAFE COMMENT")

            st.write(
                "This comment is classified as safe."
            )

        elif probability >= high_threshold:

            st.error("⚠️ TOXIC COMMENT")

            st.write(
                "This comment may contain toxic language."
            )

        else:

            st.warning("⚠️ REVIEW REQUIRED")

            st.write(
                "The prediction is uncertain. "
                "Manual review is recommended."
            )

        st.markdown(
            f"""
            <div class="result-box">
                <h3>Model Toxicity Confidence</h3>
                <h1>{confidence:.2f}%</h1>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.progress(float(probability))

        st.caption(
            "Confidence represents the model's estimated "
            "probability of the toxic class, not a guarantee."
        )


# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown(
    '<div class="footer">'
    'Toxic Comment Detection System | Powered by Machine Learning'
    '</div>',
    unsafe_allow_html=True
)