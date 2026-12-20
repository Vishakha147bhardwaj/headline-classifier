from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load fine-tuned DistilBERT model
classifier = pipeline(
    "text-classification",
    model="model/bert_headline_model",
    top_k=None
)

class HeadlineRequest(BaseModel):
    text: str

@app.get("/")
def read_root():
    return {"status": "online", "model": "distilbert-base-uncased"}

@app.post("/predict")
def predict_headline(request: HeadlineRequest):
    results = classifier(request.text)[0]
    scores = {item["label"]: round(item["score"] * 100, 2) for item in results}
    top_prediction = max(scores, key=scores.get)

    return {
        "headline": request.text,
        "prediction": top_prediction,
        "confidence_scores": scores
    }
