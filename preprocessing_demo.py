
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer

# Sample English sentence
sample_text = "The students are studying natural language processing and learning different techniques."

print("=" * 55)
print("       NLP TEXT PREPROCESSING DEMONSTRATION")
print("=" * 55)

# 1. TOKENIZATION
tokenizer = RegexpTokenizer(r"\w+")
tokens = tokenizer.tokenize(sample_text.lower())

print("\n1. TOKENIZATION")
print("Original Text:", sample_text)
print("Tokens:", tokens)

# 2. STOPWORD REMOVAL
english_stopwords = set(stopwords.words("english"))

filtered_tokens = [
    word for word in tokens
    if word not in english_stopwords
]

print("\n2. STOPWORD REMOVAL")
print("After removing stopwords:", filtered_tokens)

# 3. STEMMING
stemmer = PorterStemmer()

stemmed_words = [
    stemmer.stem(word)
    for word in filtered_tokens
]

print("\n3. STEMMING")
print("Stemmed Words:", stemmed_words)

# 4. LEMMATIZATION
lemmatizer = WordNetLemmatizer()

lemmatized_words = [
    lemmatizer.lemmatize(word, pos="v")
    for word in filtered_tokens
]

print("\n4. LEMMATIZATION")
print("Lemmatized Words:", lemmatized_words)

print("\n" + "=" * 55)
print("NLP PREPROCESSING COMPLETED SUCCESSFULLY!")
print("=" * 55)
