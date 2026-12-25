
import re
import unicodedata
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score


# ==========================================
# SMART MULTILINGUAL NLP SYSTEM
# ==========================================

print("\n" + "=" * 55)
print(" SMART MULTILINGUAL TEXT DETECTION AND CLASSIFICATION")
print("=" * 55)


# ==========================================
# 1. TEXT CLEANING
# ==========================================

def clean_text(text):
    text = unicodedata.normalize("NFC", str(text))
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ==========================================
# 2. LOAD ALL THREE DATASETS
# ==========================================

print("\nLoading datasets...")

language_data = pd.read_csv(
    "dataset.csv", encoding="utf-8-sig"
)

sentiment_data = pd.read_csv(
    "sentiment_dataset.csv", encoding="utf-8-sig"
)

category_data = pd.read_csv(
    "category_dataset.csv", encoding="utf-8-sig"
)

print("All datasets loaded successfully!")

print("\nDataset Information:")
print("Language examples:", len(language_data))
print("Sentiment examples:", len(sentiment_data))
print("Category examples:", len(category_data))


# ==========================================
# 3. PREPARE DATA
# ==========================================

language_data["text"] = language_data["text"].apply(clean_text)
sentiment_data["text"] = sentiment_data["text"].apply(clean_text)
category_data["text"] = category_data["text"].apply(clean_text)


# ==========================================
# 4. LANGUAGE DETECTION MODEL
# TF-IDF + Multinomial Naive Bayes
# ==========================================

print("\nTraining Language Detection Model...")

X_language = language_data["text"]
y_language = language_data["language"]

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

language_model.fit(X_language, y_language)

print("Language Detection Model ready!")


# ==========================================
# 5. SENTIMENT ANALYSIS MODEL
# TF-IDF + Logistic Regression
# ==========================================

print("\nTraining Sentiment Analysis Model...")

X_sentiment = sentiment_data["text"]
y_sentiment = sentiment_data["sentiment"]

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

sentiment_model.fit(X_sentiment, y_sentiment)

print("Sentiment Analysis Model ready!")


# ==========================================
# 6. TEXT CLASSIFICATION MODEL
# TF-IDF + Logistic Regression
# ==========================================

print("\nTraining Text Classification Model...")

X_category = category_data["text"]
y_category = category_data["category"]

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

category_model.fit(X_category, y_category)

print("Text Classification Model ready!")


# ==========================================
# 7. PREDICTION FUNCTION
# ==========================================

def analyze_text(user_text):

    cleaned_text = clean_text(user_text)

    language = language_model.predict(
        [cleaned_text]
    )[0]

    sentiment = sentiment_model.predict(
        [cleaned_text]
    )[0]

    category = category_model.predict(
        [cleaned_text]
    )[0]

    print("\n" + "=" * 55)
    print("             NLP ANALYSIS RESULTS")
    print("=" * 55)

    print("\nInput Text:")
    print(user_text)

    print("\nPredicted Language:", language)
    print("Predicted Sentiment:", sentiment)
    print("Predicted Category:", category)

    print("\n" + "=" * 55)


# ==========================================
# 8. INTERACTIVE USER INTERFACE
# ==========================================

print("\n" + "=" * 55)
print("       ALL THREE NLP MODELS ARE READY!")
print("=" * 55)

print("\nEnter an English or Urdu sentence.")
print("Type 'exit' to close the application.")

while True:

    user_text = input("\nEnter your sentence: ")

    if user_text.strip().lower() == "exit":
        print("\nThank you for using our NLP System!")
        print("Application closed successfully.")
        break

    if not user_text.strip():
        print("Please enter a sentence.")
        continue

    try:
        analyze_text(user_text)

    except Exception as error:
        print("An error occurred:", error)
