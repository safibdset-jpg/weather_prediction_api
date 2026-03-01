### app.py file

from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import numpy as np

# --------------------------------------------------
# Load model & scaler
# --------------------------------------------------

model = joblib.load("./Weather_model.joblib")
scaler = joblib.load("./scaler.joblib")

# --------------------------------------------------
# Initialize FastAPI
# --------------------------------------------------

app = FastAPI(title="Weather Prediction API")

# --------------------------------------------------
# Input schema
# --------------------------------------------------

class WeatherInput(BaseModel):
    Location: float = Field(..., example=4)
    MinTemp: float = Field(..., example=18.4)
    MaxTemp: float = Field(..., example=28.9)
    Rainfall: float = Field(..., example=0.0)
    Evaporation: float = Field(..., example=14.8)
    Sunshine: float = Field(..., example=13.0)
    WindGustDir: float = Field(..., example=8)
    WindGustSpeed: float = Field(..., example=37.0)
    WindDir9am: float = Field(..., example=10)
    WindDir3pm: float = Field(..., example=9)
    WindSpeed9am: float = Field(..., example=13.0)
    WindSpeed3pm: float = Field(..., example=19.0)
    Humidity9am: float = Field(..., example=30.0)
    Humidity3pm: float = Field(..., example=8.0)
    Pressure9am: float = Field(..., example=1012.9)
    Pressure3pm: float = Field(..., example=1012.1)
    Cloud9am: float = Field(..., example=1.0)
    Cloud3pm: float = Field(..., example=1.0)
    Temp9am: float = Field(..., example=20.3)
    Temp3pm: float = Field(..., example=27.0)

# --------------------------------------------------
# Home Route
# --------------------------------------------------

@app.get("/")
def home():
    return {"message": "Weather Prediction API is running"}

# --------------------------------------------------
# Prediction Route
# --------------------------------------------------

@app.post("/predict")
def predict_weather(data: WeatherInput):

    # Convert input to numpy array (correct feature order)
    input_data = np.array([[
        data.Location,
        data.MinTemp,
        data.MaxTemp,
        data.Rainfall,
        data.Evaporation,
        data.Sunshine,
        data.WindGustDir,
        data.WindGustSpeed,
        data.WindDir9am,
        data.WindDir3pm,
        data.WindSpeed9am,
        data.WindSpeed3pm,
        data.Humidity9am,
        data.Humidity3pm,
        data.Pressure9am,
        data.Pressure3pm,
        data.Cloud9am,
        data.Cloud3pm,
        data.Temp9am,
        data.Temp3pm
    ]])

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Make prediction
    prediction = model.predict(input_scaled)

    result = "Rain Tomorrow" if prediction[0] == 1 else "No Rain Tomorrow"

    return {
        "prediction": result
    }
