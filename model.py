import asyncio
from datetime import datetime
from typing import Dict

class LeafModel:
    def __init__(self):
        # In the future, you will load your weights here:
        # self.model = torch.load("model_weights.pth")
        self.is_ready = True

    async def predict(self, image_url: str, filename: str) -> Dict:
        """
        Simulates the model processing a leaf image.
        """
        # 1. Simulate the 2-second 'Processing' delay
        await asyncio.sleep(2)

        # 2. Return the exact JSON structure from your specification
        return {
            "filename": filename,
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "plant": {
                "label": "Tomato",
                "confidence": 0.9732,
                "top_k": [
                    { "label": "Tomato", "confidence": 0.9732 },
                    { "label": "Potato", "confidence": 0.0183 },
                    { "label": "Pepper_bell", "confidence": 0.0051 }
                ]
            },
            "disease": {
                "label": "late_blight",
                "confidence": 0.8811,
                "top_k": [
                    { "label": "late_blight", "confidence": 0.8811 },
                    { "label": "early_blight", "confidence": 0.0724 },
                    { "label": "healthy", "confidence": 0.0201 }
                ]
            }
        }

# Initialize a single instance of the model to be used by the API
leaf_model = LeafModel()