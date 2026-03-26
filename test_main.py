from fastapi.testclient import TestClient
from main import app
import io

client = TestClient(app)

def test_predict_endpoint():
    # 1. Create a "fake" image in memory to send
    file_name = "https://firebasestorage.googleapis.com/v0/b/leafscan-f2620.firebasestorage.app/o/leaf-55859_1920-e1573817301194.jpg?alt=media&token=84602fb1-ffa9-4f21-9871-b58fdde10d36"
    file_content = b"fake image data"  # In a real test, you could read a real jpg
    file_tuple = (file_name, io.BytesIO(file_content), "image/jpeg")

    # 2. Send the request to your /predict endpoint
    response = client.post(
    	"/predict", 
    	files={"file": file_tuple}
    )

    # 3. Assertions (The "Checks")
    assert response.status_code == 200
    data = response.json()
    
    assert "plant_name" in data
    assert "plant_disease" in data
    assert "confidence" in data
    assert isinstance(data["confidence"], float)
    
    print("\nUnit Test Passed: Endpoint returned correct JSON structure!")

if __name__ == "__main__":
    test_predict_endpoint()