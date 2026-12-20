import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# 1. Load & standardize WELFake dataset (0 = Fake, 1 = Reliable)
welfake = pd.read_csv("data/WELFake_Dataset.csv")[["title", "label"]].dropna()
welfake.columns = ["headline", "label"]
welfake["label"] = welfake["label"].map({0: "Fake", 1: "Reliable"})

# 2. Load & standardize Clickbait dataset (1 = Clickbait, 0 = Reliable)
clickbait = pd.read_csv("data/clickbait_data.csv")[["headline", "clickbait"]].dropna()
clickbait.columns = ["headline", "label"]
clickbait["label"] = clickbait["label"].map({1: "Clickbait", 0: "Reliable"})

# 3. Combine, clean whitespace, and remove duplicates
df = pd.concat([welfake, clickbait], ignore_index=True)
df["headline"] = df["headline"].astype(str).str.strip()
df = df[df["headline"].str.len() > 10].drop_duplicates(subset=["headline"])

# Optional: Balance classes so 'Reliable' doesn't outnumber 'Clickbait' 2-to-1
min_count = df["label"].value_counts().min()
df = df.groupby("label", group_keys=False).sample(n=min_count, random_state=42)

print("Dataset distribution after balancing:\n", df["label"].value_counts(), "\n")

# 4. Train / Test Split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    df["headline"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

# 5. Build & Train Pipeline
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=25000, stop_words="english")),
    ("clf", LogisticRegression(max_iter=1000))
])

print("Training model...")
pipeline.fit(X_train, y_train)

# 6. Evaluate Performance
y_pred = pipeline.predict(X_test)
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# 7. Save Model
os.makedirs("model", exist_ok=True)
joblib.dump(pipeline, "model/headline_model.joblib")
print("Model saved successfully to model/headline_model.joblib!")
