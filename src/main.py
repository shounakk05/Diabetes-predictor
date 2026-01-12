import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
from .schemas import DiabetesInput, DiabetesOutput

ml_models = {} #Lifespan

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        # Load ML models at startup
        ml_models['scaler'] = joblib.load('models/scaler.joblib')
        ml_models['model'] = joblib.load('models/diabetes_model.joblib')
    except Exception as e:
        print(f"Error loading models: {e}")
        raise RuntimeError("Failed to load ML models. Did you run train.py?")
    yield
    ml_models.clear()

app = FastAPI(title="Diabetes Predictor API", lifespan=lifespan)

@app.get("/")
def read_root():
    return {"status":"Online", "message": "Welcome to the Diabetes Predictor API. Use the /predict endpoint to get predictions."}

@app.post("/predict", response_model=DiabetesOutput)
def predict_diabetes(data: DiabetesInput):
    features = np.array([[
        data.pregnancies, data.glucose, data.blood_pressure,
        data.skin_thickness, data.insulin, data.bmi, data.dpf, data.age
    ]])

    try:
        scaled_features = ml_models['scaler'].transform(features)
        prediction = ml_models['model'].predict(scaled_features)

        result = "Diabetic" if prediction[0] == 1 else "Non-Diabetic"
        return DiabetesOutput(prediction=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")
    
    