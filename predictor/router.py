from typing import Any, Dict
from fastapi import APIRouter, Body, HTTPException
from model.model_response import get_prediction

router = APIRouter()

@router.post("/forward")
async def forward_request(payload: Dict[str, Any] = Body(...)):
    text = payload.get("text")
    if not text:
        raise HTTPException(status_code=400, detail="Field 'text' is required in the request body")
    
    try:
        prediction = get_prediction(text)
        return {"status": "success", "prediction": prediction}
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
         raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
