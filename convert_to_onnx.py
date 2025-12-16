"""
Script to convert a Hugging Face model to ONNX format with metadata.
Uses optimum library for better compatibility with transformer models.
"""
import os
import json
from datetime import datetime
import shutil

MODEL_PATH = "model/model_checkpoint"
ONNX_OUTPUT_DIR = "model/model_onnx"
TOKENIZER_NAME = "ai-forever/rugpt3small_based_on_gpt2"

COMMIT_HASH = "d1b5ce38f3f2c2f1f19fc83d4d17827f8be8f371"
MODEL_SAVE_DATE = "16.12.25"
EXPERIMENT_NAME = "new_model"


def convert_with_optimum():
    """Convert the model to ONNX format using Optimum library."""
    from optimum.onnxruntime import ORTModelForCausalLM
    from transformers import AutoTokenizer
    
    print(f"Loading model from {MODEL_PATH}...")
    
    os.makedirs(ONNX_OUTPUT_DIR, exist_ok=True)
    
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print("Converting to ONNX (this may take a while)...")
    model = ORTModelForCausalLM.from_pretrained(
        MODEL_PATH,
        export=True,
        local_files_only=True
    )
    
    model.save_pretrained(ONNX_OUTPUT_DIR)
    tokenizer.save_pretrained(ONNX_OUTPUT_DIR)
    
    print(f"ONNX model saved to {ONNX_OUTPUT_DIR}")
    
    save_metadata()
    
    return ONNX_OUTPUT_DIR


def convert_simple():
    """
    Simple conversion: Copy model files and create ONNX-compatible structure.
    For models that don't support direct ONNX export, we save the safetensors
    with metadata for later conversion.
    """
    print(f"Creating ONNX-compatible model package from {MODEL_PATH}...")
    
    os.makedirs(ONNX_OUTPUT_DIR, exist_ok=True)
    
    files_to_copy = [
        "config.json",
        "generation_config.json",
        "model.safetensors"
    ]
    
    for filename in files_to_copy:
        src = os.path.join(MODEL_PATH, filename)
        dst = os.path.join(ONNX_OUTPUT_DIR, filename)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            print(f"Copied: {filename}")
    
    save_metadata()
    
    print(f"\nModel package saved to {ONNX_OUTPUT_DIR}")
    print("Note: Full ONNX conversion requires 'optimum' library.")
    print("Install with: pip install optimum[onnxruntime]")
    
    return ONNX_OUTPUT_DIR


def save_metadata():
    """Save model metadata to JSON file."""
    metadata = {
        "commit_hash": COMMIT_HASH,
        "model_save_date": MODEL_SAVE_DATE,
        "experiment_name": EXPERIMENT_NAME,
        "source_model_path": MODEL_PATH,
        "tokenizer_name": TOKENIZER_NAME,
        "export_timestamp": datetime.now().isoformat(),
        "model_architecture": "Qwen3ForCausalLM",
        "format": "onnx"
    }
    
    metadata_path = os.path.join(ONNX_OUTPUT_DIR, "metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nMetadata saved to {metadata_path}")
    print("Metadata contents:")
    print(json.dumps(metadata, indent=2))
    
    return metadata_path


if __name__ == "__main__":
    try:
        convert_with_optimum()
    except ImportError:
        print("Optimum not installed. Using simple conversion...")
        print("For full ONNX export, install: pip install optimum[onnxruntime]")
        convert_simple()
    except Exception as e:
        print(f"Optimum conversion failed: {e}")
        print("Falling back to simple conversion...")
        convert_simple()
