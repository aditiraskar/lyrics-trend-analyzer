import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import os

import joblib

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.set_page_config(page_title="Lyrics Trend Analyzer", layout="wide")

# -------------------------------
# 📂 LOAD DATA
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(BASE_DIR, "data", "final_lyrics.csv")

df = pd.read_csv(file_path)

# Sentiment labels
df['sentiment_label'] = df['sentiment'].apply(
    lambda x: 'Positive' if x > 0 else ('Negative' if x < 0 else 'Neutral')
)

# -------------------------------
# 🎯 TITLE
# -------------------------------
st.title("🎵 Lyrics Trend Analyzer Dashboard")

# -------------------------------
# 🎛️ SIDEBAR FILTERS
# -------------------------------
st.sidebar.header("Filters")

# Genre filter
if 'genre' in df.columns:
    selected_genre = st.sidebar.multiselect(
        "Select Genre",
        df['genre'].unique(),
        default=df['genre'].unique()
    )
    df = df[df['genre'].isin(selected_genre)]

# Year filter
if 'year' in df.columns:
    year_range = st.sidebar.slider(
        "Select Year Range",
        int(df['year'].min()),
        int(df['year'].max()),
        (int(df['year'].min()), int(df['year'].max()))
    )
    df = df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])]

    # -------------------------------
# 🤖 SENTIMENT PREDICTION
# -------------------------------
st.subheader("🎤 Predict Song Sentiment")

user_input = st.text_area("Enter song lyrics:")

if st.button("Predict Sentiment"):
    if user_input.strip() != "":
        vec = vectorizer.transform([user_input])
        prediction = model.predict(vec)[0]

        st.success(f"Predicted Sentiment: {prediction.upper()}")
    else:
        st.warning("Please enter some lyrics")

# -------------------------------
# 📊 1. SENTIMENT DISTRIBUTION
# -------------------------------
st.subheader("Sentiment Distribution")

fig1, ax1 = plt.subplots()
df['sentiment_label'].value_counts().plot(kind='bar', ax=ax1)
ax1.set_xlabel("Sentiment")
ax1.set_ylabel("Number of Songs")
st.pyplot(fig1)

# -------------------------------
# 📈 2. YEARLY TREND
# -------------------------------
if 'year' in df.columns:
    st.subheader("Yearly Sentiment Trend")

    fig2, ax2 = plt.subplots()
    df.groupby('year')['sentiment'].mean().plot(ax=ax2)
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Average Sentiment")
    ax2.grid()
    st.pyplot(fig2)

# -------------------------------
# 🎼 3. GENRE VS SENTIMENT
# -------------------------------
if 'genre' in df.columns:
    st.subheader("Genre vs Sentiment")

    fig3, ax3 = plt.subplots()
    df.groupby('genre')['sentiment'].mean().sort_values().plot(kind='bar', ax=ax3)
    ax3.set_xlabel("Genre")
    ax3.set_ylabel("Sentiment Score")
    st.pyplot(fig3)

# -------------------------------
# 🎵 4. GENRE DISTRIBUTION
# -------------------------------
if 'genre' in df.columns:
    st.subheader("Genre Distribution")

    fig4, ax4 = plt.subplots()
    df['genre'].value_counts().plot(kind='bar', ax=ax4)
    ax4.set_xlabel("Genre")
    ax4.set_ylabel("Count")
    st.pyplot(fig4)

# -------------------------------
# 🌍 5. LANGUAGE ANALYSIS
# -------------------------------
if 'language' in df.columns:
    st.subheader("Language Distribution")

    fig5, ax5 = plt.subplots()
    df['language'].value_counts().plot(kind='bar', ax=ax5)
    ax5.set_xlabel("Language")
    ax5.set_ylabel("Count")
    st.pyplot(fig5)


