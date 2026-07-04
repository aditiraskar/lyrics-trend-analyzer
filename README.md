# Lyrics Trend Analyzer 🎵

A Python-based Streamlit application that analyzes and visualizes sentiment trends and distributions in song lyrics over time, across genres, and by language. It also features a machine learning model to predict the sentiment of any custom-entered song lyrics.

## 🚀 Getting Started

### 1. Prerequisites & Installation

Clone this repository and install the required dependencies:

```bash
pip install pandas streamlit matplotlib joblib scikit-learn textblob
```

*Note: You may also need to download the TextBlob corpora if it's your first time using it:*
```bash
python -m textblob.download_corpora
```

### 2. Preparing the Dataset 📂

Due to GitHub's 100MB file size limit, the processed and final datasets (`data/processed_lyrics.csv` and `data/final_lyrics.csv`) are excluded from this repository. 

To generate them from the base dataset (`data/lyrics.csv`), run the following scripts in order:

1. **Preprocess the lyrics** (lowercasing, cleaning text, extracting genres/languages/years):
   ```bash
   python src/preprocessing.py
   ```
2. **Calculate sentiment scores** (adds sentiment polarity using TextBlob):
   ```bash
   python src/sentiment_analysis.py
   ```

*(Optional)* If you wish to retrain the ML model (`model.pkl` and `vectorizer.pkl`), run:
```bash
python src/train_model.py
```

### 3. Running the Dashboard 📊

Once the datasets are prepared, start the Streamlit web application:

```bash
streamlit run app.py
```

---

## 🛠️ Project Structure

- `app.py` - Main Streamlit dashboard application.
- `model.pkl` & `vectorizer.pkl` - Trained Logistic Regression model & TF-IDF Vectorizer for lyrics sentiment prediction.
- `data/`
  - `lyrics.csv` - Base dataset (included).
  - `processed_lyrics.csv` - Preprocessed intermediate dataset (ignored/git-ignored).
  - `final_lyrics.csv` - Final dataset with sentiment scores (ignored/git-ignored).
- `src/`
  - `preprocessing.py` - Cleans raw text, detects language, and extracts features.
  - `sentiment_analysis.py` - Runs TextBlob sentiment analysis.
  - `train_model.py` - Trains the logistic regression classifier.
  - `quickanalysis.py` & `visualize.py` - Helper analysis scripts.
