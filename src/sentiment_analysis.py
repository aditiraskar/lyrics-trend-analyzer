import pandas as pd
from textblob import TextBlob
import os

# Load dataset
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
file_path = os.path.join(BASE_DIR, "data", "processed_lyrics.csv")

df = pd.read_csv(file_path)

# Sentiment function
def get_sentiment(text):
    try:
        return TextBlob(str(text)).sentiment.polarity
    except:
        return 0

# Apply sentiment
df['sentiment'] = df['cleaned_lyrics'].apply(get_sentiment)

# Save updated file
output_path = os.path.join(BASE_DIR, "data", "final_lyrics.csv")
df.to_csv(output_path, index=False)

print("✅ Sentiment added & file saved as final_lyrics.csv")