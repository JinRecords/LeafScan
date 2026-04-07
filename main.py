import os
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List

app = FastAPI(title="LeafScan Gateway")

# Restirct the origins
origins = [
    'https://leafscan.web.app',
    'https://leafscan.firebaseapp.com',
    'https://leafscan-f2620.web.app',
    'https://leafscan-f2620.firebaseapp.com',
    'http://localhost:5173',   # Vite dev server
    'http://localhost:3000',
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_SERVICE_URL = os.getenv("MODEL_SERVICE_URL", "http://localhost:8081")

# API Spec

class TopKResult(BaseModel):
    label: str
    confidence: float

class ClassificationResult(BaseModel):
    label: str
    confidence: float
    top_k: List[TopKResult]

class LeafScanRequest(BaseModel):
    image_url: str
    filename: str
    timestamp: str

class LeafScanResponse(BaseModel):
    filename: str
    timestamp: str
    plant: ClassificationResult
    disease: ClassificationResult

# Endpoints

@app.get("/health")
async def health_check():
    """Checks if the gateway and the downstream model service are alive."""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{MODEL_SERVICE_URL}/health")
            model_status = resp.json()
        return {"status": "online", "model_service": model_status}
    except Exception as e:
        return {"status": "degraded", "error": f"Model service unreachable: {str(e)}"}

@app.post("/predict", response_model=LeafScanResponse)
async def predict(request: LeafScanRequest):
    """
    Proxies the prediction request to the internal Model Service sidecar.
    """
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            # Forwarding the spec-compliant payload
            response = await client.post(
                f"{MODEL_SERVICE_URL}/predict",
                json=request.dict(), # Sends image_url, filename, and timestamp
            )
            response.raise_for_status()
            model_result = response.json()

        return LeafScanResponse(
            filename=request.filename,
            timestamp=model_result.get('timestamp', request.timestamp),
            plant=model_result['plant'],
            disease=model_result['disease']
        )

    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail='Model inference timed out')
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=502, detail=f'Model service error: {e.response.text}')
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'Internal Gateway Error: {str(e)}')