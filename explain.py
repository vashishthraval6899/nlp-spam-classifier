import pickle
import numpy as np

model = pickle.load(open("artifacts/model.pkl", "rb"))
vectorizer = pickle.load(open("artifacts/vectorizer.pkl", "rb"))

feature_names = vectorizer.get_feature_names_out()
coefficients = model.coef_[0]

def explain_text(text):
    try:
        vec = vectorizer.transform([text]).toarray()[0]

        # If input has no known words
        if np.sum(vec) == 0:
            return [{"word": "N/A", "impact": 0.0}]

        contributions = vec * coefficients

        top_indices = np.argsort(np.abs(contributions))[-5:][::-1]

        explanation = []
        for i in top_indices:
            if vec[i] > 0:
                explanation.append({
                    "word": str(feature_names[i]),
                    "impact": float(contributions[i])  # convert to python float
                })

        # fallback if empty
        if not explanation:
            return [{"word": "N/A", "impact": 0.0}]

        return explanation

    except Exception as e:
        return [{"error": str(e)}]