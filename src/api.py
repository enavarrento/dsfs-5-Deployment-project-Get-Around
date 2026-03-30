from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Union, Any
import joblib
import pandas as pd
import os

# Define the precise column order expected by the trained pipeline
EXPECTED_COLUMNS = [
    "model_key", "mileage", "engine_power", "fuel", "paint_color", 
    "car_type", "private_parking_available", "has_gps", 
    "has_air_conditioning", "automatic_car", "has_getaround_connect", 
    "has_speed_regulator", "winter_tires"
]

# --- API Documentation Configuration ---
api_description = """
# GetAround Pricing Optimization API
This API serves the Machine Learning model developed for predicting optimal car rental prices. 

### Endpoints
* **`/predict`** (POST): Accepts a JSON payload containing car features and returns the predicted daily rental price.
  * **Required Input:** JSON format with an `input` key containing a list of lists. Each inner list represents one car's features in the exact following order: `[model_key, mileage, engine_power, fuel, paint_color, car_type, private_parking_available, has_gps, has_air_conditioning, automatic_car, has_getaround_connect, has_speed_regulator, winter_tires]`.
  * **Expected Output:** JSON format with a `prediction` key containing a list of predicted prices (e.g., `{"prediction": [125.5, 98.0]}`).
"""

app = FastAPI(
    title="GetAround Pricing API",
    description=api_description,
    version="1.0.0",
    docs_url="/docs" # Explicitly setting the documentation endpoint
)

# --- Pydantic Schema ---
class PredictionRequest(BaseModel):
    # Accepts a 2D list of mixed types to accommodate categorical, numerical, and boolean data
    input: List[List[Union[int, float, str, bool]]]

# --- Model Loading ---
MODEL_PATH = "models/pricing_model.joblib"
try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    print(f"Error: Model file not found at {MODEL_PATH}. Ensure Phase 2 was executed.")
    model = None

# --- Endpoints ---
@app.get("/", tags=["Health"])
async def root():
    """Health check endpoint."""
    return {"message": "GetAround Pricing API is live. Navigate to /docs for documentation."}

@app.post("/predict", tags=["Machine Learning"])
async def predict(payload: PredictionRequest):
    """
    Receives formatted data, converts it to a DataFrame, 
    passes it through the scikit-learn pipeline, and returns predictions.
    """
    # Convert the 2D list into a DataFrame with the correct column names
    input_data = pd.DataFrame(payload.input, columns=EXPECTED_COLUMNS)
    
    # Generate predictions
    predictions = model.predict(input_data)
    
    # Return as standard Python list within the required JSON structure
    return {"prediction": predictions.tolist()}