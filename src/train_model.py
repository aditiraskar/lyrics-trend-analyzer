import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# Load data
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
file_path = os.path.join(BASE_DIR, "data", "final_lyrics.csv")

df = pd.read_csv(file_path)


# Convert sentiment score → label
df['sentiment_label'] = df['sentiment'].apply(
    lambda x: 'positive' if x > 0 else ('negative' if x < 0 else 'neutral')
)


# Features & labels
if 'cleaned_lyrics' in df.columns:
    X = df['cleaned_lyrics']
elif 'processed_lyrics' in df.columns:
    X = df['processed_lyrics']
elif 'text' in df.columns:
    X = df['text']
else:
    raise ValueError("❌ No valid text column found!")

X = X.fillna("")
y = df['sentiment_label']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Model
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# Predictions
y_pred = model.predict(X_test_vec)

# Evaluation
print("\n📊 Model Performance:\n")
print(classification_report(y_test, y_pred))

# Save model
joblib.dump(model, os.path.join(BASE_DIR, "model.pkl"))
joblib.dump(vectorizer, os.path.join(BASE_DIR, "vectorizer.pkl"))

print("✅ Model saved successfully!")