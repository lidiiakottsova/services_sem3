from typing import Union
from contextlib import asynccontextmanager

from fastapi import FastAPI
from predictor.router import router as predictor_router
from predictor.router_onnx import router as onnx_router
from feature_store.router import router as feature_store_router
from prometheus_fastapi_instrumentator import Instrumentator

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        from feature_store.repository import init_db
        init_db()
        print("Feature store database initialized!")
    except Exception as e:
        print(f"Warning: Could not initialize database: {e}")
    
    yield
    
    print("Shutting down...")

app = FastAPI(lifespan=lifespan)
Instrumentator().instrument(app).expose(app)

app.include_router(predictor_router)
app.include_router(onnx_router, prefix="/onnx", tags=["ONNX Model"])
app.include_router(feature_store_router, prefix="/features", tags=["Feature Store"])


@app.get("/")
def read_root():
    return {"Hello": "World"}


@app.get("/items/{item_id}")
def read_item(item_id: int, q: Union[str, None] = None):
    return {"item_id": item_id, "q": q}
