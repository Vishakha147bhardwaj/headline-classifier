import gradio as gr
from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="vishakhabhardwaj/headline-bert-classifier",
    top_k=None
)

def predict_headline(text: str):
    if not text.strip():
        return {"error": "Empty headline"}
    results = classifier(text)[0]
    scores = {item["label"]: round(item["score"] * 100, 2) for item in results}
    top_prediction = max(scores, key=scores.get)
    return {
        "headline": text,
        "prediction": top_prediction,
        "confidence_scores": scores
    }

demo = gr.Interface(
    fn=predict_headline,
    inputs=gr.Textbox(label="News Headline"),
    outputs=gr.JSON(label="Prediction"),
    api_name="predict"
)

if __name__ == "__main__":
    demo.launch()
