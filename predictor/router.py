from typing import Any, Dict
import time
from fastapi import APIRouter, Body, HTTPException
from prometheus_client import Counter, Histogram, Gauge
from model.model_response import get_prediction

try:
    from feature_store.repository import log_prediction
    DB_LOGGING_ENABLED = True
except ImportError:
    DB_LOGGING_ENABLED = False

router = APIRouter()

prediction_counter = Counter(
    'ml_predictions_total', 
    'Total number of predictions',
    ['status']
)

prediction_latency = Histogram(
    'ml_prediction_latency_seconds',
    'Time spent on model prediction',
    buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0]
)

input_text_length = Histogram(
    'ml_input_text_length',
    'Length of input text in characters',
    buckets=[10, 50, 100, 200, 500, 1000, 2000]
)

output_text_length = Histogram(
    'ml_output_text_length',
    'Length of generated text in characters',
    buckets=[10, 50, 100, 200, 500, 1000, 2000]
)

active_requests = Gauge(
    'ml_active_requests',
    'Number of active prediction requests'
)

@router.post("/forward")
async def forward_request(payload: Dict[str, Any] = Body(...)):
    text = payload.get("text")
    
    if not text:
        prediction_counter.labels(status='error').inc()
        raise HTTPException(status_code=400, detail="bad request")
    
    input_text_length.observe(len(text))
    
    active_requests.inc()
    
    start_time = time.time()
    try:
        generated_text = get_prediction(text)
        
        latency = time.time() - start_time
        prediction_latency.observe(latency)
        
        output_text_length.observe(len(generated_text))
        
        prediction_counter.labels(status='success').inc()
        
        if DB_LOGGING_ENABLED:
            try:
                log_prediction(text, generated_text, latency, "success")
            except Exception:
                pass
        
        return {
            "status": "success", 
            "generated_text": generated_text,
            "latency_seconds": round(latency, 3)
        }
    except Exception as e:
        prediction_counter.labels(status='error').inc()
        if DB_LOGGING_ENABLED:
            try:
                log_prediction(text, str(e), time.time() - start_time, "error")
            except Exception:
                pass
        raise HTTPException(status_code=403, detail="модель не смогла обработать данные")
    finally:
        active_requests.dec()
