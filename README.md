# Smart Multilingual Text Detection and Classification System

### An NLP-Based English and Urdu Text Intelligence System

A machine-learning-based Natural Language Processing (NLP) project that analyzes English and Urdu text through three tasks:

1. **Language Detection:** Identifies whether the input text is English or Urdu.
2. **Sentiment Analysis:** Classifies text as Positive, Negative, or Neutral.
3. **Text Classification:** Categorizes text into Education, Technology, Food, Sports, or Health.

## Project Information

- **Course:** Natural Language Processing (NLP)
- **Instructor:** Ma'am Mahnoor
- **Group Members:**
  - Quratulabsar Magsi — BSE-23S-194
  - Atka Rao — BSE-23S-147
- **Year:** 2026

## Live Demo

[Open the Streamlit Application](https://smart-multilingual-nlp-system-nzcaxrjuenibhzmzpztwv5.streamlit.app/)

## Technologies Used

- Python
- Streamlit
- Pandas
- Scikit-learn
- NLTK
- TF-IDF Vectorization
- Machine Learning

## Machine Learning Algorithms

| Task | Algorithm |
|---|---|
| Language Detection | Multinomial Naive Bayes |
| Sentiment Analysis | Logistic Regression |
| Text Classification | Logistic Regression |

All three models use TF-IDF character n-gram features.

## Dataset Details

The project uses three manually prepared datasets:

| Dataset | Examples | Classes |
|---|---:|---|
| Language Detection | 200 | English, Urdu |
| Sentiment Analysis | 210 | Positive, Negative, Neutral |
| Text Classification | 225 | Education, Technology, Food, Sports, Health |

The category dataset was expanded with additional English and Urdu examples to improve food and reading-related predictions.

## Model Evaluation

Initial held-out test results:

| Model | Accuracy |
|---|---:|
| Language Detection | 100% |
| Sentiment Analysis | 66.04% |
| Text Classification | 62% |

**Note:** These results were obtained using the earlier dataset versions and test splits. The category dataset has since been expanded. These accuracy figures should not be interpreted as guaranteed performance on new or unseen real-world text.

## Project Features

- English and Urdu text input.
- Automatic language detection.
- Sentiment prediction.
- Topic/category prediction.
- Interactive Streamlit interface.
- Text preprocessing and cleaning.
- Separate datasets for each NLP task.

## How to Run the Project Locally

1. Clone this repository:

   ```bash
   git clone https://github.com/magsiqurat-ship-it/Smart-Multilingual-NLP-System.git
   ```

2. Open the project folder:

   ```bash
   cd Smart-Multilingual-NLP-System
   ```

3. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the Streamlit application:

   ```bash
   python -m streamlit run app.py
   ```

5. Open the local URL shown in the terminal.

## Project Limitations

- The datasets are relatively small and manually prepared.
- Predictions may not always understand the full context of a sentence.
- Sentiment and category predictions can be incorrect.
- The category model selects from five predefined categories, even when a sentence does not clearly belong to any of them.

## Future Improvements

- Expand the English and Urdu datasets.
- Improve sentiment analysis accuracy.
- Add an Other or General category.
- Explore advanced NLP and deep-learning models.
- Improve handling of mixed English and Urdu text.

## Conclusion

This project demonstrates how Natural Language Processing and machine learning can be used to detect languages, analyze sentiment, and classify text. It provides practical experience in dataset preparation, text processing, model training, evaluation, and Streamlit application development.

---

**Developed as an academic Natural Language Processing project — 2026.**
