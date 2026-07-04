import pandas as pd
import matplotlib.pyplot as plt
import os

# Load dataset
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
file_path = os.path.join(BASE_DIR, "data", "final_lyrics.csv")

df = pd.read_csv(file_path)

# Create sentiment labels
df['sentiment_label'] = df['sentiment'].apply(
    lambda x: 'Positive' if x > 0 else ('Negative' if x < 0 else 'Neutral')
)

# -------------------------------
# 📊 1. SENTIMENT DISTRIBUTION
# -------------------------------
plt.figure()
df['sentiment_label'].value_counts().plot(kind='bar')
plt.title("Sentiment Distribution of Songs")
plt.xlabel("Sentiment Type")
plt.ylabel("Number of Songs")
plt.xticks(rotation=0)
plt.show()


# -------------------------------
# 📈 2. YEARLY SENTIMENT TREND
# -------------------------------
if 'year' in df.columns:
    plt.figure()
    df.groupby('year')['sentiment'].mean().plot()
    plt.title("Year-wise Average Sentiment Trend")
    plt.xlabel("Year")
    plt.ylabel("Average Sentiment Score")
    plt.grid()
    plt.show()


# -------------------------------
# 🎼 3. GENRE-WISE SENTIMENT ANALYSIS
# -------------------------------
if 'genre' in df.columns:
    plt.figure()
    df.groupby('genre')['sentiment'].mean().sort_values().plot(kind='bar')
    plt.title("Genre vs Average Sentiment")
    plt.xlabel("Genre")
    plt.ylabel("Average Sentiment")
    plt.xticks(rotation=45)
    plt.show()


# -------------------------------
# 🎵 4. GENRE DISTRIBUTION (IMPORTANT 🔥)
# -------------------------------
if 'genre' in df.columns:
    plt.figure()
    df['genre'].value_counts().plot(kind='bar')
    plt.title("Genre Distribution of Songs")
    plt.xlabel("Genre")
    plt.ylabel("Number of Songs")
    plt.xticks(rotation=45)
    plt.show()


# -------------------------------
# 🌍 5. LANGUAGE DISTRIBUTION
# -------------------------------
if 'language' in df.columns:
    plt.figure()
    df['language'].value_counts().plot(kind='bar')
    plt.title("Language Distribution")
    plt.xlabel("Language")
    plt.ylabel("Number of Songs")
    plt.xticks(rotation=0)
    plt.show()


# -------------------------------
# 📊 6. SENTIMENT BY LANGUAGE
# -------------------------------
if 'language' in df.columns:
    plt.figure()
    df.groupby('language')['sentiment'].mean().plot(kind='bar')
    plt.title("Average Sentiment by Language")
    plt.xlabel("Language")
    plt.ylabel("Sentiment Score")
    plt.show()


# -------------------------------
# 📉 7. SENTIMENT OVER TIME (SMOOTHED)
# -------------------------------
if 'year' in df.columns:
    plt.figure()
    trend = df.groupby('year')['sentiment'].mean().rolling(3).mean()
    trend.plot()
    plt.title("Smoothed Sentiment Trend Over Years")
    plt.xlabel("Year")
    plt.ylabel("Sentiment (3-Year Moving Avg)")
    plt.grid()
    plt.show()


# -------------------------------
# 📦 8. BOXPLOT (OUTLIERS ANALYSIS)
# -------------------------------
if 'genre' in df.columns:
    plt.figure()
    df.boxplot(column='sentiment', by='genre')
    plt.title("Sentiment Distribution by Genre")
    plt.suptitle("")  # removes default title
    plt.xlabel("Genre")
    plt.ylabel("Sentiment Score")
    plt.xticks(rotation=45)
    plt.show()


print("✅ All visualizations generated successfully!")