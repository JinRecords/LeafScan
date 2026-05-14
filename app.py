from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from datetime import datetime
from model import leaf_model, MODEL_WEIGHTS_PATH, LABEL_SCHEMA_PATH

app = FastAPI(title="LeafScan AI Model Service", version="2.0.0")


# ── Request Model ─────────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    image_url: str    # Public or Firebase Storage URL of the leaf image
    filename:  str    # Original filename (echoed back in response)
    top_k:     int = 3  # Number of top predictions (default 3)


# ── Health Check ──────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    """
    Health check for Cloud Run container dependency probing.
    The gateway container waits for this endpoint to return 200 before
    accepting traffic (configured via run.googleapis.com/container-dependencies).
    """
    return {
        "status":         "ok",
        "service":        "ai-model",
        "model_ready":    leaf_model.is_ready,
        "inference_mode": "real" if leaf_model.is_ready else "simulated",
        "weights_path":   MODEL_WEIGHTS_PATH,
        "schema_path":    LABEL_SCHEMA_PATH,
        "device":         str(leaf_model.device) if leaf_model.device else "not loaded",
    }


# ── Predict Endpoint ──────────────────────────────────────────────────────────
@app.post("/predict")
async def predict(request: PredictRequest):
    """
    Internal inference endpoint — called only by the FastAPI gateway service.
    Not exposed to the public internet.

    Response format:
        {
            "filename":  "leaf.jpg",
            "timestamp": "2024-01-01T00:00:00Z",
            "plant": {
                "label":      "tomato",
                "confidence": 0.9732,
                "top_k": [
                    {"label": "tomato",      "confidence": 0.9732},
                    {"label": "potato",      "confidence": 0.0183},
                    {"label": "bell_pepper", "confidence": 0.0051}
                ]
            },
            "disease": {
                "label":      "late_blight",
                "confidence": 0.8811,
                "top_k": [
                    {"label": "late_blight",  "confidence": 0.8811},
                    {"label": "early_blight", "confidence": 0.0724},
                    {"label": "healthy",      "confidence": 0.0201}
                ]
            }
        }
    """
    try:
        model_result = await leaf_model.predict(
            image_url=request.image_url,
            top_k=request.top_k,
        )

        return {
            "filename":  request.filename,
            "timestamp": datetime.utcnow().isoformat() + "Z",
            **model_result,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8081)
