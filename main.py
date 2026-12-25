
import pandas as pd
import re
import unicodedata

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report


# ==========================================
# STEP 1: LOAD DATASET
# ==========================================

data = pd.read_csv("dataset.csv", encoding="utf-8-sig")

print("Dataset loaded successfully!")
print("Total sentences:", len(data))


# ==========================================
# STEP 2: TEXT PREPROCESSING
# ==========================================

def preprocess_text(text):

    text = unicodedata.normalize("NFC", str(text))

    text = text.lower()

    text = re.sub(r"\s+", " ", text).strip()

    return text


data["clean_text"] = data["text"].apply(preprocess_text)


# ==========================================
# STEP 3: SEPARATE INPUT AND OUTPUT
# ==========================================

X = data["clean_text"]
y = data["language"]


# ==========================================
# STEP 4: SPLIT DATASET
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)


# ==========================================
# STEP 5: TF-IDF FEATURE EXTRACTION
# ==========================================

vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(2, 5)
)

X_train_tfidf = vectorizer.fit_transform(X_train)

X_test_tfidf = vectorizer.transform(X_test)


# ==========================================
# STEP 6: TRAIN NAIVE BAYES MODEL
# ==========================================

model = MultinomialNB()

model.fit(X_train_tfidf, y_train)


# ==========================================
# STEP 7: TEST MODEL
# ==========================================

predictions = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, predictions)

print("\n================================")
print("LANGUAGE DETECTION MODEL RESULTS")
print("================================")

print("Model Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))


# ==========================================
# STEP 8: TEST YOUR OWN SENTENCES
# ==========================================

print("\n================================")
print("ENGLISH VS URDU LANGUAGE DETECTOR")
print("================================")

while True:

    sentence = input("\nEnter a sentence (or type exit): ")

    if sentence.lower() == "exit":
        print("Thank you for using our NLP project!")
        break

    if not sentence.strip():
        print("Please enter a sentence.")
        continue

    cleaned_sentence = preprocess_text(sentence)

    sentence_tfidf = vectorizer.transform([cleaned_sentence])

    prediction = model.predict(sentence_tfidf)[0]

    print("Detected Language:", prediction)
