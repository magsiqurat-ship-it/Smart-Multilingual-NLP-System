
import re
import unicodedata
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline


print("\n====================================")
print("       TEXT CLASSIFICATION SYSTEM")
print("====================================")

# Step 1: Load the category dataset
data = pd.read_csv("category_dataset.csv", encoding="utf-8-sig")

print("\nDataset loaded successfully!")
print("Total examples:", len(data))


# Step 2: Clean and normalize text
def clean_text(text):
    text = unicodedata.normalize("NFC", str(text))
    text = re.sub(r"\s+", " ", text)
    return text.strip()


data["text"] = data["text"].apply(clean_text)

X = data["text"]
y = data["category"]


# Step 3: Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)


# Step 4: Create the machine learning model
model = Pipeline([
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


# Step 5: Train the model
model.fit(X_train, y_train)

print("\nCategory model trained successfully!")


# Step 6: Evaluate model performance
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n====================================")
print("          MODEL PERFORMANCE")
print("====================================")

print("Model Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)


# Step 7: Predict the category of new sentences
print("\n====================================")
print("       TEXT CATEGORY PREDICTION")
print("====================================")

print("Enter an English or Urdu sentence.")
print("Type 'exit' to close the program.")

while True:

    user_text = input("\nEnter your sentence: ")

    if user_text.lower().strip() == "exit":
        print("\nText classification program closed.")
        break

    if not user_text.strip():
        print("Please enter a sentence.")
        continue

    cleaned_text = clean_text(user_text)

    result = model.predict([cleaned_text])[0]

    print("Predicted Category:", result)
