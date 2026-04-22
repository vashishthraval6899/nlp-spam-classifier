import pandas as pd
import pickle
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def load_and_prepare_data(path="data/spam.csv"):
    df = pd.read_csv(path)

    print("Columns in dataset:", df.columns.tolist())

    # Handle dataset formats
    if 'label' in df.columns and 'text' in df.columns:
        X = df['text']
        y = df['label']

    elif 'v1' in df.columns and 'v2' in df.columns:
        X = df['v2']
        y = df['v1']

    elif 'Category' in df.columns and 'Message' in df.columns:
        X = df['Message']
        y = df['Category']

    else:
        raise Exception(f"Unknown dataset format: {df.columns.tolist()}")

    # Clean text
    X = X.astype(str).fillna("")

    # Clean labels
    y = y.astype(str).str.lower().str.strip()

    print("Unique labels BEFORE mapping:", y.unique())

    # Handle both label formats
    if set(y.unique()).issubset({'spam', 'ham'}):
        y = y.map({'spam': 1, 'ham': 0})

    elif set(y.unique()).issubset({'1', '0'}):
        y = y.astype(int)

    else:
        raise Exception(f"Unexpected label values: {y.unique()}")

    print("Unique labels AFTER mapping:", y.unique())

    return X, y


def train_model():
    # Load data
    X, y = load_and_prepare_data()

    # Vectorization
    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    X_vec = vectorizer.fit_transform(X)

    # Model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_vec, y)

    # Create artifacts directory if not exists
    os.makedirs("artifacts", exist_ok=True)

    # Save artifacts
    with open("artifacts/model.pkl", "wb") as f:
        pickle.dump(model, f)

    with open("artifacts/vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    print("✅ Model training complete and artifacts saved!")


if __name__ == "__main__":
    train_model()