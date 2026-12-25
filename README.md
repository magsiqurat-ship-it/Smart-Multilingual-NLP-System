# Smart Multilingual Text Detection and Classification System

### An NLP-Based English and Urdu Text Intelligence System

## Project Overview

This project is developed using Natural Language Processing (NLP) and Machine Learning techniques. It analyzes English and Urdu text and performs three main tasks:

1. **Language Detection:** Identifies whether the input text is English or Urdu.
2. **Sentiment Analysis:** Classifies text as Positive, Negative, or Neutral.
3. **Text Classification:** Categorizes text into Education, Technology, Food, Sports, or Health.

The project also demonstrates basic NLP preprocessing techniques and provides a web-based interface using Streamlit.

## Features

- English and Urdu language detection.
- Positive, Negative, and Neutral sentiment analysis.
- Five-category text classification.
- Text preprocessing demonstration.
- Integrated machine learning system.
- Interactive Streamlit web application.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- NLTK
- Streamlit
- TF-IDF Vectorization

## Machine Learning Algorithms

| Task | Algorithm |
|---|---|
| Language Detection | Multinomial Naive Bayes |
| Sentiment Analysis | Logistic Regression |
| Text Classification | Logistic Regression |

Character-level TF-IDF with N-grams is used for feature extraction.

## Project Files

- `main.py` – Language detection model.
- `sentiment_model.py` – Sentiment analysis model.
- `category_model.py` – Text classification model.
- `integrated_system.py` – Integrated NLP system.
- `preprocessing_demo.py` – NLP preprocessing demonstration.
- `app.py` – Streamlit web application.
- `dataset.csv` – Language detection dataset.
- `sentiment_dataset.csv` – Sentiment dataset.
- `category_dataset.csv` – Category classification dataset.

## Installation and Execution

### 1. Install Python

Install Python on your computer.

### 2. Install Required Libraries

Run this command in the terminal:

```bash
python -m pip install pandas scikit-learn nltk streamlit
```

### 3. Open the Project Folder

Open the project folder in Visual Studio Code.

### 4. Run the Web Application

Execute:

```bash
python -m streamlit run app.py
```

The application will open in your web browser.

## Model Evaluation

| Model | Test Accuracy |
|---|---:|
| Language Detection | 100% |
| Sentiment Analysis | 66.04% |
| Text Classification | 62% |

*These results are based on the test splits of our manually prepared datasets. Actual performance may vary on new and unseen text.*

## Limitations

- The datasets are relatively small.
- Sentiment and category predictions may sometimes be incorrect.
- More diverse training examples are required to improve performance.

## Future Improvements

- Expand the English and Urdu datasets.
- Improve model accuracy.
- Explore advanced machine learning and deep learning techniques.
- Add more languages and text categories.

## Project Information

Course: Natural Language Processing (NLP)  
Instructor: Maam Mahnoor

Group Members:
- Quratulabsar Magsi — BSE-23S-194
- Atka Rao — BSE-23S-147

---

