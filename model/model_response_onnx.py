"""
ONNX Model Response Module
Uses ONNX Runtime for faster inference
"""
import json
import os
from typing import Dict

ONNX_MODEL_PATH = "model/model_onnx"
METADATA_FILE = os.path.join(ONNX_MODEL_PATH, "metadata.json")


class ONNXModelPredictor:
    def __init__(self, model_path: str):
        from optimum.onnxruntime import ORTModelForCausalLM
        from transformers import AutoTokenizer
        
        self.model_path = model_path
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = ORTModelForCausalLM.from_pretrained(model_path)
        
        self.metadata = self._load_metadata()

    def _load_metadata(self) -> Dict:
        """Load model metadata from JSON file."""
        metadata_path = os.path.join(self.model_path, "metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, "r") as f:
                return json.load(f)
        return {}

    def predict(self, text: str, max_new_tokens: int = 100) -> str:
        """Generate text using ONNX model."""
        inputs = self.tokenizer(
            text, 
            return_tensors="pt", 
            truncation=True, 
            max_length=512
        )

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

    def get_metadata(self) -> Dict:
        """Return model metadata."""
        return self.metadata


onnx_predictor = None


def init_onnx_predictor():
    """Initialize the ONNX predictor."""
    global onnx_predictor
    try:
        onnx_predictor = ONNXModelPredictor(ONNX_MODEL_PATH)
        print("ONNX Model loaded successfully!")
        return True
    except Exception as e:
        print(f"Warning: Could not load ONNX model. Error: {e}")
        print("Please ensure the ONNX model exists at:", ONNX_MODEL_PATH)
        onnx_predictor = None
        return False


def get_onnx_prediction(text: str) -> str:
    """Get prediction from ONNX model."""
    if onnx_predictor is None:
        raise RuntimeError("ONNX Model not initialized")
    return onnx_predictor.predict(text)


def get_onnx_metadata() -> Dict:
    """Get ONNX model metadata."""
    if onnx_predictor is None:
        if os.path.exists(METADATA_FILE):
            with open(METADATA_FILE, "r") as f:
                return json.load(f)
        raise RuntimeError("ONNX Model not initialized and metadata file not found")
    return onnx_predictor.get_metadata()


try:
    init_onnx_predictor()
except Exception as e:
    print(f"ONNX model initialization skipped: {e}")

