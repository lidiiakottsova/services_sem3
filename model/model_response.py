from typing import Dict
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class ModelPredictor:
    def __init__(self, model_name: str):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    def predict(self, text: str) -> int:
        inputs = self.tokenizer(
            text, 
            return_tensors="pt", 
            truncation=True, 
            max_length=512,
            padding=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
        
        predicted_class_id = outputs.logits.argmax(dim=1).item()
        return predicted_class_id
try:
    predictor = ModelPredictor("deepvk/USER-base")
except OSError:
    print("Please ensure the model path is correct.")
    predictor = None

def get_prediction(text: str) -> int:
    if predictor is None:
        raise RuntimeError("Model not initialized")
    return predictor.predict(text)
