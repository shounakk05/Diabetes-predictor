# Pydantic for Validation
from pydantic import BaseModel, Field

class DiabetesInput(BaseModel):
    "schema for input data"
    pregnancies: int = Field(..., description = "Number of times pregnant")
    glucose: int = Field(..., ge=0, description="Plasma glucose concentration")
    blood_pressure: int = Field(..., ge=0, description="Diastolic blood pressure (mm Hg)")
    skin_thickness: int = Field(..., ge=0, description="Triceps skin fold thickness (mm)")
    insulin: int = Field(..., ge=0, description="2-Hour serum insulin (mu U/ml)")
    bmi: float = Field(..., ge=0, description="Body mass index")
    dpf: float = Field(..., ge=0, description="Diabetes pedigree function")
    age: int = Field(..., ge=0, description="Age in years")

class DiabetesOutput(BaseModel):
    "schema for API response"
    prediction: str
    status: int = 200