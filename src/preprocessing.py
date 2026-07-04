try:
    import pandas as pd
    import re
except ImportError:
    raise ImportError("pandas is required. Install it using: pip install pandas")

# Load dataset
df = pd.read_csv("data/lyrics.csv")

# add year column
df = df.reset_index()
df['year'] = df['index'] // 100 + 2000

# add genre column
def detect_genre(text):
    text = str(text).lower()

    if 'love' in text:
        return 'romantic'
    elif 'party' in text:
        return 'party'
    elif 'sad' in text:
        return 'sad'
    elif 'god' in text or 'bhagwan' in text:
        return 'devotional'
    else:
        return 'other'

df['genre'] = df['text'].apply(detect_genre)

def clean_text(text):
    text = str(text).lower()                # lowercase
    text = re.sub(r'\W', ' ', text)         # remove special characters
    text = re.sub(r'\d', '', text)          # remove numbers
    text = text.strip()
   

    return text

# detect language
def detect_language(text):
    if any(char in text for char in "अआइईउऊएऐओऔ"):
        return "marathi"
    else:
        return "english"

df['language'] = df['text'].apply(detect_language)

# Apply cleaning
df['cleaned_lyrics'] = df['text'].apply(clean_text)

# Show result
print(df[['text', 'cleaned_lyrics', 'year', 'genre', 'language']].head(10))

df.to_csv("data/processed_lyrics.csv", index=False)

print("✅ Processed file saved!")