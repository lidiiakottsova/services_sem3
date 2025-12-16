from typing import Dict
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

class ModelPredictor:
    def __init__(self, model_path: str):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float32 if self.device == "cpu" else torch.bfloat16
        )
        self.model.to(self.device)
        self.model.eval()

    def predict(self, text: str, max_new_tokens: int = 100) -> str:
        inputs = self.tokenizer(
            text, 
            return_tensors="pt", 
            truncation=True, 
            max_length=512
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.1
            )
        
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = generated_text[len(text):].strip()
        
        return response

try:
    predictor = ModelPredictor("ai-forever/rugpt3small_based_on_gpt2")
    print("Model loaded successfully!")
except Exception as e:
    print(f"Warning: Could not load model. Error: {e}")
    print("Please ensure the model path is correct.")
    predictor = None

def get_prediction(text: str) -> str:
    if predictor is None:
        raise RuntimeError("Model not initialized")
    return predictor.predict(text)
