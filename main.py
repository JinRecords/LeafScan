from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, HttpUrl
from model import leaf_model  # Importing your separate model.py
from datetime import datetime

app = FastAPI(title="LeafScan API")

# --- 1. CORS CONFIGURATION ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 2. API MODELS ---
class LeafScanRequest(BaseModel):
    image_url: HttpUrl
    filename: str
    timestamp: str

# --- 3. THE POST ENDPOINT (For the Vue.js App) ---
@app.post("/predict")
async def predict(request: LeafScanRequest):
    try:
        # Passes the frontend data to the model
        result = await leaf_model.predict(
            image_url=str(request.image_url), 
            filename=request.filename
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# --- 4. THE GET ENDPOINT (For Browser Testing) ---
@app.get("/test-predict")
async def test_predict():
    """
    Visit http://localhost:8080/test-predict in your browser 
    to trigger a dummy run with your specific Firebase data.
    """
    test_data = {
        "image_url": "https://firebasestorage.googleapis.com/v0/b/leafscan-f2620.firebasestorage.app/o/leaf-55859_1920-e1573817301194.jpg?alt=media&token=84602fb1-ffa9-4f21-9871-b58fdde10d36",
        "filename": "leaf-55859_1920-e1573817301194.jpg",
        "timestamp": datetime.utcnow().isoformat() + "Z"
    }
    
    return test_data

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)