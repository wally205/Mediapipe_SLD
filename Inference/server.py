from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, validator
import numpy as np
import joblib
import os
import uvicorn
from typing import List, Dict

# Initialize FastAPI app
app = FastAPI(
    title="Hand Gesture Recognition API",
    description="API để nhận diện cử chỉ tay từ MediaPipe landmarks",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Cho phép mọi origin (dev only)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model
MODEL_PATH = '../model/xgboost.joblib'  # Đường dẫn tới model đã train
try:
    model = joblib.load(MODEL_PATH)
    print(f"✅ Model loaded successfully from {MODEL_PATH}")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print(f"   Make sure model exists at: {os.path.abspath(MODEL_PATH)}")
    model = None

# Define labels (0-9)
unique_labels = [str(i) for i in range(10)]

# Pydantic models for request/response validation
class LandmarksRequest(BaseModel):
    landmarks: List[float]
    
    @validator('landmarks')
    def validate_landmarks_length(cls, v):
        if len(v) != 42:
            raise ValueError(f'Expected 42 values, got {len(v)}')
        return v

class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
    all_probabilities: Dict[str, float]

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_path: str

class ErrorResponse(BaseModel):
    error: str
    message: str

def normalize_landmarks(landmarks):
    """
    Chuẩn hoá landmarks giống như trong training
    Input: 42 giá trị (21 điểm × 2 tọa độ x,y)
    Output: 42 giá trị đã chuẩn hoá
    """
    # Tách x và y
    x_coords = landmarks[::2]   # [0, 2, 4, ...]
    y_coords = landmarks[1::2]  # [1, 3, 5, ...]
    
    # Min-max normalization (giống như trong training)
    min_x, max_x = min(x_coords), max(x_coords)
    min_y, max_y = min(y_coords), max(y_coords)
    
    norm_x = [(x - min_x) / (max_x - min_x + 1e-6) for x in x_coords]
    norm_y = [(y - min_y) / (max_y - min_y + 1e-6) for y in y_coords]
    
    # Ghép lại
    normalized = [val for pair in zip(norm_x, norm_y) for val in pair]
    
    return normalized

@app.post('/predict', response_model=PredictionResponse)
async def predict(request: LandmarksRequest):
    """
    API endpoint để nhận landmarks và trả về prediction
    
    Request Body:
    {
        "landmarks": [x1, y1, x2, y2, ..., x21, y21]  # 42 giá trị
    }
    
    Response:
    {
        "prediction": "5",
        "confidence": 0.95,
        "all_probabilities": {...}
    }
    """
    try:
        # Check if model is loaded
        if model is None:
            raise HTTPException(
                status_code=500,
                detail={
                    'error': 'Model not loaded',
                    'message': 'Model file not found or failed to load'
                }
            )
        
        landmarks = request.landmarks
        
        # Normalize landmarks (same as training)
        normalized_landmarks = normalize_landmarks(landmarks)
        
        # Reshape for prediction
        X = np.array(normalized_landmarks).reshape(1, -1)
        
        # Predict
        prediction_idx = model.predict(X)[0]
        prediction_label = unique_labels[prediction_idx]
        
        # Get probabilities
        probabilities = model.predict_proba(X)[0]
        confidence = float(probabilities[prediction_idx])
        
        # Create probability dict for all classes
        all_probs = {
            unique_labels[i]: float(probabilities[i]) 
            for i in range(len(unique_labels))
        }
        
        # Return prediction
        return PredictionResponse(
            prediction=prediction_label,
            confidence=confidence,
            all_probabilities=all_probs
        )
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        raise HTTPException(
            status_code=500,
            detail={
                'error': 'Prediction failed',
                'message': str(e)
            }
        )

@app.get('/health', response_model=HealthResponse)
async def health():
    """Health check endpoint"""
    return HealthResponse(
        status='ok',
        model_loaded=model is not None,
        model_path=MODEL_PATH
    )

@app.get('/')
async def root():
    """Root endpoint"""
    return {
        'message': 'Hand Gesture Recognition API',
        'endpoints': {
            '/predict': 'POST - Predict gesture from landmarks',
            '/health': 'GET - Check server health',
            '/docs': 'GET - API documentation (Swagger UI)'
        },
        'model_loaded': model is not None
    }

if __name__ == '__main__':
    import uvicorn
    print("=" * 50)
    print("🚀 Hand Gesture Recognition Backend Server (FastAPI)")
    print("=" * 50)
    print(f"📍 Server: http://localhost:5000")
    print(f"📚 API Docs: http://localhost:5000/docs")
    print(f"📊 Model: {MODEL_PATH}")
    print(f"✅ Model status: {'Loaded' if model else 'Not loaded'}")
    print("=" * 50)
    print("\n💡 Endpoints:")
    print("   POST /predict - Predict gesture")
    print("   GET  /health  - Health check")
    print("   GET  /        - API info")
    print("   GET  /docs    - Swagger UI documentation")
    print("\n🌐 Open index.html in browser to test client\n")
    
    # Run FastAPI server with uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)
