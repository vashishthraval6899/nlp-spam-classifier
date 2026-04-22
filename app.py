from fastapi import FastAPI, HTTPException
import pickle
from explain import explain_text

# Initialize app
app = FastAPI(
    title="Spam Classifier API",
    description="NLP Model Deployment with Explainability",
    version="1.0"
)

# Load artifacts
try:
    model = pickle.load(open("artifacts/model.pkl", "rb"))
    vectorizer = pickle.load(open("artifacts/vectorizer.pkl", "rb"))
except Exception as e:
    raise RuntimeError(f"Error loading model/vectorizer: {e}")


@app.get("/")
def home():
    return {"message": "Spam Classifier API Running"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/predict")
def predict(text: str):
    try:
        # Input validation
        if not text or text.strip() == "":
            raise HTTPException(status_code=400, detail="Input text cannot be empty")

        # Vectorize input
        vec = vectorizer.transform([text])

        # Prediction
        pred = model.predict(vec)[0]

        # Explainability
        explanation = explain_text(text)

        return {
            "input_text": text,
            "prediction": "spam" if pred == 1 else "ham",
            "explanation": explanation
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))