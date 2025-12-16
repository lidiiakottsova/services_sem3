"""
ONNX Model Router
API endpoints for ONNX model inference and metadata
"""
from typing import Any, Dict
import time
from fastapi import APIRouter, Body, HTTPException
from prometheus_client import Counter, Histogram

router = APIRouter()

onnx_prediction_counter = Counter(
    'onnx_predictions_total', 
    'Total number of ONNX predictions',
    ['status']
)

onnx_prediction_latency = Histogram(
    'onnx_prediction_latency_seconds',
    'Time spent on ONNX model prediction',
    buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0]
)


@router.post("/predict")
async def onnx_predict(payload: Dict[str, Any] = Body(...)):
    """
    Get prediction from ONNX model.
    
    Request body:
    ```json
    {
        "text": "Your input text here"
    }
    ```
    """
    from model.model_response_onnx import get_onnx_prediction
    
    text = payload.get("text")
    if not text:
        onnx_prediction_counter.labels(status='error').inc()
        raise HTTPException(status_code=400, detail="Field 'text' is required")
    
    start_time = time.time()
    try:
        generated_text = get_onnx_prediction(text)
        latency = time.time() - start_time
        
        onnx_prediction_latency.observe(latency)
        onnx_prediction_counter.labels(status='success').inc()
        
        return {
            "status": "success",
            "model": "onnx",
            "generated_text": generated_text,
            "latency_seconds": round(latency, 3)
        }
    except RuntimeError as e:
        onnx_prediction_counter.labels(status='error').inc()
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        onnx_prediction_counter.labels(status='error').inc()
        raise HTTPException(status_code=500, detail=f"ONNX prediction failed: {str(e)}")


@router.get("/metadata")
async def get_metadata():
    """
    Get ONNX model metadata.
    
    Returns metadata including:
    - commit_hash
    - model_save_date
    - experiment_name
    - model_architecture
    - export_timestamp
    """
    from model.model_response_onnx import get_onnx_metadata
    
    try:
        metadata = get_onnx_metadata()
        return {
            "status": "success",
            "metadata": metadata
        }
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get metadata: {str(e)}")


@router.get("/health")
async def health_check():
    """Check if ONNX model is loaded and ready."""
    from model.model_response_onnx import onnx_predictor
    
    if onnx_predictor is None:
        return {
            "status": "not_loaded",
            "message": "ONNX model is not loaded"
        }
    
    return {
        "status": "healthy",
        "model_path": onnx_predictor.model_path,
        "metadata": onnx_predictor.get_metadata()
    }

