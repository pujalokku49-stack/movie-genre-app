import ast
import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report


def extract_genre(text):
    if not isinstance(text, str):
        return None
    try:
        genres = ast.literal_eval(text)
        if isinstance(genres, list):
            for item in genres:
                if isinstance(item, dict) and "name" in item:
                    return item["name"]
    except (ValueError, SyntaxError):
        return None
    return None


print("Loading dataset...")
df = pd.read_csv("movies_metadata.csv", low_memory=False)
df["genre"] = df["genres"].apply(extract_genre)
df["overview"] = df["overview"].fillna("").astype(str)
df = df[df["overview"].str.len() > 20]
df = df[df["genre"].notna()]

# Train on the most common genres so the model has enough examples.
top_genres = df["genre"].value_counts().head(10).index.tolist()
print("Top genres:", top_genres)
df = df[df["genre"].isin(top_genres)]

X = df["overview"]
y = df["genre"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=10000,
    ngram_range=(1, 2),
    sublinear_tf=True,
)

X_train_vec = vectorizer.fit_transform(X_train)

model = LogisticRegression(max_iter=500, class_weight="balanced")
model.fit(X_train_vec, y_train)

X_test_vec = vectorizer.transform(X_test)
y_pred = model.predict(X_test_vec)

print("Evaluation results:")
print(classification_report(y_test, y_pred, zero_division=0))

with open("model.pkl", "wb") as f:
    pickle.dump((model, vectorizer), f)

print("Model trained successfully!")
