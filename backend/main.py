import joblib
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI()

# Allow requests from Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load("model/headline_model.joblib")

class HeadlineRequest(BaseModel):
    text: str

@app.get("/")
def read_root():
    return {"status": "online", "message": "Headline Classifier API is running"}

@app.post("/predict")
def predict_headline(request: HeadlineRequest):
    prediction = model.predict([request.text])[0]
    probabilities = model.predict_proba([request.text])[0]
    classes = model.classes_
    
    scores = {cls: round(float(prob) * 100, 2) for cls, prob in zip(classes, probabilities)}
    
    return {
        "headline": request.text,
        "prediction": prediction,
        "confidence_scores": scores
    }
