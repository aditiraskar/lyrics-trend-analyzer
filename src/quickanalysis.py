import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
file_path = os.path.join(BASE_DIR, "data", "final_lyrics.csv")

df = pd.read_csv(file_path)

print("\n📊 DATASET OVERVIEW")
print("-"*50)
print("Total Songs:", len(df))

print("\n😊 SENTIMENT STATS")
print("-"*50)
print("Average:", df['sentiment'].mean())

print("\n🎵 TOP POSITIVE SONGS")
print(df.sort_values(by='sentiment', ascending=False).head(5)[['genre','sentiment']])

print("\n🎵 TOP NEGATIVE SONGS")
print(df.sort_values(by='sentiment').head(5)[['genre','sentiment']])

print("\n🎼 GENRE ANALYSIS")
print(df.groupby('genre')['sentiment'].mean())

print("\n📈 YEAR TREND")
print(df.groupby('year')['sentiment'].mean())

print("\n🌍 LANGUAGE ANALYSIS")
print(df.groupby('language')['sentiment'].mean())