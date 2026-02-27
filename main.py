from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from ml_services import get_disease_prediction

import logging

app = FastAPI(title="Smart Farming Assistant API")

# Configure CORS for frontend access (Allow all for production testing)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"message": "Welcome to Smart Farming Assistant API"}

@app.post("/predict-disease")
async def predict_disease_route(file: UploadFile = File(...)):
    """
    Endpoint for plant disease prediction.
    Expects an image file upload.
    Returns disease name, confidence, top 3 predictions, and additional info.
    """
    try:
        # Read the image bytes
        image_bytes = await file.read()
        
        # Get prediction
        result = get_disease_prediction(image_bytes)
        
        return result
        
    except Exception as e:
        logging.error(f"Error in predict_disease_route: {e}")
        return {"error": "Internal server error during disease prediction"}

@app.post("/predict-yield")
async def predict_yield_route(data: dict):
    """
    Endpoint for yield estimation.
    Expects JSON data with parameters (crop, land_size, rainfall, etc.).
    Returns estimated yield and revenue.
    """
    try:
        # Extract inputs (defaults provided if missing for safety)
        crop = data.get("crop", "Unknown")
        land_size = float(data.get("land_size", 1.0))
        rainfall = float(data.get("rainfall", 100.0))
        temperature = float(data.get("temperature", 25.0))
        humidity = float(data.get("humidity", 50.0))
        price_per_ton = float(data.get("price_per_ton", 20000.0))
        
        # Simple simulated yield calculation for demonstration purposes
        # A real application would use a dedicated ML model or formula here
        base_yield_per_acre = {
            "Rice": 2.5,
            "Maize": 3.0,
            "Wheat": 2.0,
            "Banana": 15.0,
            "Cotton": 1.5
        }
        
        crop_base = base_yield_per_acre.get(crop, 2.0)
        
        # Adjust based on simple factors (just a simulation)
        weather_factor = 1.0
        if 20 <= temperature <= 30 and 40 <= humidity <= 80:
            weather_factor = 1.1
        elif temperature > 35 or rainfall < 50:
             weather_factor = 0.8
             
        estimated_yield_tons = crop_base * land_size * weather_factor
        estimated_revenue = estimated_yield_tons * price_per_ton
        
        return {
            "estimated_yield": round(estimated_yield_tons, 2),
            "estimated_revenue": round(estimated_revenue, 2),
            "currency": "INR",
            "unit": "Tons"
        }
        
    except Exception as e:
        logging.error(f"Error in predict_yield_route: {e}")
        return {"error": "Internal server error during yield prediction"}

@app.get("/health")
def health():
    return {"status": "API running"}

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
