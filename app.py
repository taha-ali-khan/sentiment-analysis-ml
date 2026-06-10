import streamlit as st
import pandas as pd
import joblib
import re
import nltk
from nltk.corpus import stopwords
import matplotlib.pyplot as plt

nltk.download('stopwords')

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="AI Sentiment Analyzer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================
# UI STYLING
# =========================
st.markdown("""
<style>
    .main { background-color: #0e1117; }

    h1 {
        color: #00C2FF;
        text-align: center;
        font-size: 42px;
    }

    .stRadio > div {
        background: linear-gradient(135deg, #1e3a8a, #2563eb);
        padding: 18px;
        border-radius: 14px;
        box-shadow: 0px 4px 20px rgba(0, 194, 255, 0.25);
    }

    .stRadio label {
        color: white !important;
        font-weight: 500;
    }

    .stButton > button {
        background: linear-gradient(90deg, #00C2FF, #7C3AED);
        color: white;
        border-radius: 10px;
        padding: 10px 20px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# =========================
# LOAD MODEL
# =========================
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# =========================
# LOAD DATASET
# =========================
try:
    df = pd.read_csv(
        "Amazon_Reviews.csv",
        encoding="latin-1",
        on_bad_lines="skip",
        engine="python"
    )
    df.columns = df.columns.str.strip()
except:
    df = pd.DataFrame()

# =========================
# PREPROCESS
# =========================
stop_words = set(stopwords.words('english')) - {"not"}

def preprocess(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

# =========================
# PREDICT
# =========================
def predict_sentiment(text):
    cleaned = preprocess(text)
    vec = vectorizer.transform([cleaned])
    return model.predict(vec)[0]

# =========================
# VISUALIZATION FUNCTION
# =========================
def show_charts(results_df):

    counts = results_df["sentiment"].value_counts()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Sentiment Distribution (Bar)")
        fig, ax = plt.subplots()
        ax.bar(counts.index, counts.values)
        st.pyplot(fig)

    with col2:
        st.subheader("Sentiment Pie Chart")
        fig2, ax2 = plt.subplots()
        ax2.pie(counts, labels=counts.index, autopct='%1.1f%%')
        st.pyplot(fig2)

# =========================
# HEADER
# =========================
st.markdown("<h1>AI Sentiment Analysis System</h1>", unsafe_allow_html=True)
st.markdown("---")

# =========================
# NAVIGATION
# =========================
option = st.radio(
    "Choose Input Method",
    ["Manual Review", "Dataset Review", "CSV Upload"],
    horizontal=True
)

st.markdown("---")

# =========================
# OPTION 1
# =========================
if option == "Manual Review":

    review = st.text_area("Enter your review")

    if st.button("Analyze"):
        if review.strip():
            result = predict_sentiment(review)
            st.success(f"Sentiment: {result}")
        else:
            st.warning("Please enter text")

# =========================
# OPTION 2
# =========================
elif option == "Dataset Review":

    if df.empty:
        st.error("Dataset not loaded")
    elif "Review Text" not in df.columns:
        st.error("Column missing")
    else:

        review = st.selectbox(
            "Choose Review",
            df["Review Text"].dropna().astype(str).tolist()[:200]
        )

        if st.button("Analyze"):

            result = predict_sentiment(review)

            st.info("Selected Review:")
            st.write(review)

            st.success(f"Sentiment: {result}")

# =========================
# OPTION 3
# =========================
elif option == "CSV Upload":

    file = st.file_uploader("Upload CSV file", type=["csv"])

    if file:

        data = pd.read_csv(file, encoding="latin-1", on_bad_lines="skip", engine="python")
        data.columns = data.columns.str.strip()

        text_col = None
        for col in ["review_text", "Review Text", "text", "review"]:
            if col in data.columns:
                text_col = col
                break

        if text_col is None:
            st.error("No review column found")
        else:

            if st.button("Run Analysis"):

                results = []

                for r in data[text_col].dropna().astype(str):
                    try:
                        results.append({
                            "review": r,
                            "sentiment": predict_sentiment(r)
                        })
                    except:
                        pass

                result_df = pd.DataFrame(results)

                st.dataframe(result_df, use_container_width=True)

                st.markdown("## Insights Dashboard")
                show_charts(result_df)

                st.download_button(
                    "Download Results",
                    result_df.to_csv(index=False),
                    "results.csv",
                    "text/csv"
                )

st.markdown("---")
st.caption("Built with Streamlit | AI Sentiment Analyzer Project")