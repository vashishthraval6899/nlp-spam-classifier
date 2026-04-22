# 📩 NLP Spam Classification API with Explainability

## 🚀 Overview

This project implements an end-to-end NLP system that classifies text messages as **Spam** or **Ham (Not Spam)** and provides **human-understandable explanations** for each prediction.

The system is deployed as an API and fully containerized using Docker.

---

## 🧠 Features

* Text classification using **TF-IDF + Logistic Regression**
* REST API using **FastAPI**
* Explainability using **feature contribution (model coefficients)**
* Fully containerized with **Docker**
* Modular and clean system design

---

## 🏗️ Project Structure

```
nlp-spam-classifier/
│
├── app.py                # API layer
├── model.py              # Training logic
├── explain.py            # Explainability
├── requirements.txt
├── Dockerfile
│
├── artifacts/            # Saved model + vectorizer
├── data/                 # Dataset (optional)
└── README.md
```

---

## ⚙️ Installation & Setup

### 1. Clone Repository

```
git clone https://github.com/<your-username>/nlp-spam-classifier.git
cd nlp-spam-classifier
```

---

### 2. Build Docker Image

```
docker build -t nlp-app .
```

---

### 3. Run Container

```
docker run -p 5000:5000 nlp-app
```

---

## 🌐 API Usage

### Base URL

```
http://localhost:5000
```

### Swagger UI

```
http://localhost:5000/docs
```

---

### 🔮 Prediction Endpoint

**POST /predict**

#### Input:

```
text=Win a free lottery now!!!
```

#### Output:

```json
{
  "input_text": "Win a free lottery now!!!",
  "prediction": "spam",
  "explanation": [
    {"word": "free", "impact": 0.82},
    {"word": "win", "impact": 0.75}
  ]
}
```

---

## 🔍 Explainability

The model explanations are generated using:

> **Feature contribution scores derived from TF-IDF weighted Logistic Regression coefficients**

This highlights the most influential words in each prediction.

---

## 🐳 Docker Commands

```
docker build -t nlp-app .
docker run -p 5000:5000 nlp-app
```

---

## ✅ Acceptance Criteria Met

* ✔️ Spam vs Ham classification
* ✔️ Functional API
* ✔️ Explainability implemented
* ✔️ Docker containerized
* ✔️ Modular system design
* ✔️ Clean and readable code

---

## 🎯 Future Improvements

* Add SHAP/LIME visual explanations
* Deploy on cloud (Render/AWS)
* Add logging and monitoring
* Improve model with deep learning

---

## 👨‍💻 Author

Vashishth Raval
