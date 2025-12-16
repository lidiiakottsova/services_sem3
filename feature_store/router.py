from typing import List, Optional
from fastapi import APIRouter, HTTPException, Body
from pydantic import BaseModel
import pandas as pd

from feature_store.repository import (
    save_training_data,
    get_training_data,
    get_prediction_logs
)

router = APIRouter()


class TrainingDataItem(BaseModel):
    id: Optional[int] = None
    text: str
    label: Optional[str] = None


class TrainingDataBatch(BaseModel):
    data: List[TrainingDataItem]


class TrainingDataResponse(BaseModel):
    message: str
    rows_inserted: int


@router.post("/training-data", response_model=TrainingDataResponse)
async def add_training_data(batch: TrainingDataBatch):
    """
    Add training data to the feature store.
    
    Example request:
    ```json
    {
        "data": [
            {"id": 1, "text": "hello world", "label": "greeting"},
            {"id": 2, "text": "как дела?", "label": "greeting"}
        ]
    }
    ```
    """
    try:
        df = pd.DataFrame([item.model_dump() for item in batch.data])
        
        rows_inserted = save_training_data(df)
        
        return TrainingDataResponse(
            message="Training data saved successfully",
            rows_inserted=rows_inserted
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save training data: {str(e)}")


@router.get("/training-data")
async def list_training_data(limit: int = 100):
    """
    Get training data from the feature store.
    
    Args:
        limit: Maximum number of rows to return (default: 100)
    """
    try:
        df = get_training_data(limit=limit)
        return {
            "count": len(df),
            "data": df.to_dict('records')
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get training data: {str(e)}")


@router.get("/prediction-logs")
async def list_prediction_logs(limit: int = 100):
    """
    Get prediction logs from the feature store.
    
    Args:
        limit: Maximum number of rows to return (default: 100)
    """
    try:
        df = get_prediction_logs(limit=limit)
        return {
            "count": len(df),
            "data": df.to_dict('records')
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get prediction logs: {str(e)}")

