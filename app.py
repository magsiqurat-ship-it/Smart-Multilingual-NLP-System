
import re
import unicodedata
import pandas as pd
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="UniCrave? No - Smart Multilingual NLP",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #080d1b, #11172b);
    color: #f5f5f5;
}

[data-testid="stSidebar"] {
    background-color: #10172a;
}

.main-title {
    text-align: center;
    font-size: 38px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #aab4d0;
    font-size: 16px;
    margin-bottom: 30px;
}

.section-title {
    color: #c7a6ff;
    font-size: 23px;
    font-weight: 700;
    margin-top: 15px;
}

.result-card {
    background: linear-gradient(145deg, #19233e, #202b49);
    border: 1px solid #39466a;
    border-radius: 16px;
    padding: 25px 15px;
    text-align: center;
    min-height: 150px;
}

.result-label {
    color: #b9c3dc;
    font-size: 15px;
    margin-bottom: 15px;
}

.result-value {
    color: #d4b5ff;
    font-size: 24px;
    font-weight: 800;
    overflow-wrap: anywhere;
}

.info-card {
    background-color: #141e35;
    border: 1px solid #344363;
    border-radius: 12px;
    padding: 17px;
    margin-bottom: 12px;
}

.stButton > button {
    background: linear-gradient(90deg, #7544dc, #a34ee8);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: bold;
    min-height: 48px;
    width: 100%;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #8b5bea, #b96af0);
    color: white;
}

textarea {
    border-radius: 12px !important;
}

.footer {
    text-align: center;
    color: #8994b1;
    padding: 25px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# TEXT CLEANING
# ==========================================

def clean_text(text):
    text = unicodedata.normalize("NFC", str(text))
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ==========================================
# LOAD AND TRAIN ALL MODELS
# ==========================================

@st.cache_resource
def load_models():

    language_data = pd.read_csv(
        "dataset.csv",
        encoding="utf-8-sig"
    )

    sentiment_data = pd.read_csv(
        "sentiment_dataset.csv",
        encoding="utf-8-sig"
    )

    category_data = pd.read_csv(
        "category_dataset.csv",
        encoding="utf-8-sig"
    )

    required_columns = {
        "language": ["text", "language"],
        "sentiment": ["text", "sentiment"],
        "category": ["text", "category"]
    }

    datasets = {
        "language": language_data,
        "sentiment": sentiment_data,
        "category": category_data
    }

    for name, required in required_columns.items():
        if not all(column in datasets[name].columns for column in required):
            raise ValueError(
                f"Required columns are missing in the {name} dataset."
            )

    for data in datasets.values():
        data["text"] = data["text"].apply(clean_text)
        data.dropna(subset=["text"], inplace=True)
        data = data[data["text"] != ""]

    # LANGUAGE DETECTION

    language_model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(2, 5)
            )
        ),
        ("classifier", MultinomialNB())
    ])

    language_model.fit(
        language_data["text"],
        language_data["language"]
    )

    # SENTIMENT ANALYSIS

    sentiment_model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(2, 5)
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    ])

    sentiment_model.fit(
        sentiment_data["text"],
        sentiment_data["sentiment"]
    )

    # TEXT CLASSIFICATION

    category_model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(2, 5)
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    ])

    category_model.fit(
        category_data["text"],
        category_data["category"]
    )

    return (
        language_model,
        sentiment_model,
        category_model
    )


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("## 🧠 Smart NLP System")

    st.markdown("---")

    st.markdown("### Project Features")

    st.markdown("""
    - 🌐 English / Urdu Detection
    - ❤️ Sentiment Analysis
    - 📚 Education Classification
    - 💻 Technology Classification
    - 🍔 Food Classification
    - 🏏 Sports Classification
    - 🩺 Health Classification
    """)

    st.markdown("---")

    st.markdown("### Project Information")

    st.write("**Course:** Natural Language Processing")

    st.write("**Instructor:** Ma'am Mahnoor")

    st.write("**Group Members:**")
    st.write("- Quratulabsar Magsi")
    st.write("- Atka Rao")

    st.markdown("---")

    st.caption("Developed as an academic NLP project.")


# ==========================================
# MAIN HEADER
# ==========================================

st.markdown(
    '<div class="main-title">🧠 Smart Multilingual Text '
    'Detection and Classification System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'An NLP-based English and Urdu Text Intelligence System'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("---")


# ==========================================
# LOAD MODELS
# ==========================================

try:

    with st.spinner("Loading and training all three NLP models..."):

        language_model, sentiment_model, category_model = load_models()

    st.success("All three NLP models are ready!")

except Exception as error:

    st.error(f"Unable to load the models: {error}")

    st.info(
        "Please check that all three CSV datasets are in the "
        "same folder as app.py and have the correct column names."
    )

    st.stop()


# ==========================================
# INPUT SECTION
# ==========================================

st.markdown(
    '<div class="section-title">✍️ Enter Your Text</div>',
    unsafe_allow_html=True
)

st.write(
    "Write a sentence in English or Urdu to analyze its language, "
    "sentiment, and topic."
)

user_text = st.text_area(
    "Your sentence:",
    placeholder="Example: I love learning new technologies.\n"
                "مثال: مجھے نئی ٹیکنالوجی سیکھنا پسند ہے۔",
    height=150,
    key="user_input"
)

analyze_button = st.button(
    "🔍 Analyze My Text",
    use_container_width=True
)


# ==========================================
# ANALYSIS AND RESULTS
# ==========================================

if analyze_button:

    if not user_text.strip():

        st.warning("Please enter a sentence before analyzing.")

    else:

        cleaned_text = clean_text(user_text)

        language = language_model.predict([cleaned_text])[0]

        sentiment = sentiment_model.predict([cleaned_text])[0]

        category = category_model.predict([cleaned_text])[0]

        st.markdown("---")

        st.markdown(
            '<div class="section-title">📊 Analysis Results</div>',
            unsafe_allow_html=True
        )

        st.write("**Your Input:**")
        st.info(user_text)

        col1, col2, col3 = st.columns(3)

        with col1:

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">🌐 Detected Language</div>
                    <div class="result-value">{language}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col2:

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">❤️ Sentiment</div>
                    <div class="result-value">{sentiment}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col3:

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">📚 Text Category</div>
                    <div class="result-value">{category}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown("---")

        st.success("Text analysis completed successfully!")

        st.caption(
            "Note: Predictions are generated by machine-learning "
            "models trained on the project's available datasets. "
            "Results may not always be correct."
        )


# ==========================================
# ABOUT SECTION
# ==========================================

st.markdown("---")

st.markdown(
    '<div class="section-title">⚙️ About This Project</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <h4>🌐 Language Detection</h4>
        <p>TF-IDF Character N-grams + Multinomial Naive Bayes</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <h4>❤️ Sentiment Analysis</h4>
        <p>TF-IDF Character N-grams + Logistic Regression</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <h4>📚 Text Classification</h4>
        <p>TF-IDF Character N-grams + Logistic Regression</p>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    Smart Multilingual Text Detection and Classification System
    <br>
    Natural Language Processing | Academic Project | 2026
</div>
""", unsafe_allow_html=True)
