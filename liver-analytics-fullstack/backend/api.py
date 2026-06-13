from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import pandas as pd
import numpy as np
import joblib
import os

app = FastAPI(title="Liver Disease Prediction API", version="1.0.0")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the trained model
model = None
scaler = None
feature_columns = None

def load_model():
    global model, scaler, feature_columns
    try:
        if os.path.exists("liver_disease_model.pkl"):
            model = joblib.load("liver_disease_model.pkl")
            scaler = joblib.load("scaler.pkl")
            feature_columns = joblib.load("feature_columns.pkl")
            print("✅ Model loaded successfully!")
            return True
        else:
            print("❌ Model not found. Please train the model first.")
            return False
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False

class PatientData(BaseModel):
    Age: int
    Gender: str
    Total_Bilirubin: float
    Direct_Bilirubin: float
    Alkaline_Phosphatase: float
    Alamine_Aminotransferase: float
    Aspartate_Aminotransferase: float
    Total_Proteins: float
    Albumin: float
    Albumin_and_Globulin_Ratio: float

@app.on_event("startup")
async def startup_event():
    load_model()

@app.get("/")
async def root():
    return {
        "message": "Liver Disease Prediction API",
        "status": "running",
        "model_loaded": model is not None
    }

@app.get("/api/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }

@app.get("/api/statistics")
async def get_statistics():
    """Get dataset statistics"""
    try:
        column_names = [
            "Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin", 
            "Alkaline_Phosphatase", "Alamine_Aminotransferase", 
            "Aspartate_Aminotransferase", "Total_Proteins", "Albumin", 
            "Albumin_and_Globulin_Ratio", "Dataset"
        ]
        
        df = pd.read_csv("Indian_Liver_Patient_Dataset__ILPD_.csv", 
                        header=None, 
                        names=column_names)
        
        for col in column_names:
            if col != "Gender":
                df[col] = pd.to_numeric(df[col], errors="coerce")
        
        stats = {
            "total_samples": len(df),
            "features": column_names[:-1],
            "basic_stats": df[column_names[:-1]].describe().to_dict()
        }
        
        return stats
    except Exception as e:
        return {"error": str(e)}

@app.get("/api/insights")
async def get_insights():
    """Get data insights for visualization"""
    try:
        column_names = [
            "Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin", 
            "Alkaline_Phosphatase", "Alamine_Aminotransferase", 
            "Aspartate_Aminotransferase", "Total_Proteins", "Albumin", 
            "Albumin_and_Globulin_Ratio", "Dataset"
        ]
        
        df = pd.read_csv("Indian_Liver_Patient_Dataset__ILPD_.csv", 
                        header=None, 
                        names=column_names)
        
        for col in column_names:
            if col != "Gender":
                df[col] = pd.to_numeric(df[col], errors="coerce")
        
        # Convert Gender to string for counting
        df['Gender'] = df['Gender'].map({1: 'Male', 0: 'Female', 'Male': 'Male', 'Female': 'Female'})
        
        # Split by disease status (1 = liver disease, 2 = no disease)
        disease_group = df[df['Dataset'] == 1]
        normal_group = df[df['Dataset'] == 2]
        
        insights = {
            "avg_age_disease": float(disease_group['Age'].mean()),
            "avg_age_normal": float(normal_group['Age'].mean()),
            "avg_bilirubin_disease": float(disease_group['Total_Bilirubin'].mean()),
            "avg_bilirubin_normal": float(normal_group['Total_Bilirubin'].mean()),
            "avg_alt_disease": float(disease_group['Alamine_Aminotransferase'].mean()),
            "avg_alt_normal": float(normal_group['Alamine_Aminotransferase'].mean()),
            "avg_ast_disease": float(disease_group['Aspartate_Aminotransferase'].mean()),
            "avg_ast_normal": float(normal_group['Aspartate_Aminotransferase'].mean()),
            "avg_albumin_disease": float(disease_group['Albumin'].mean()),
            "avg_albumin_normal": float(normal_group['Albumin'].mean()),
            "male_count": int((df['Gender'] == 'Male').sum()),
            "female_count": int((df['Gender'] == 'Female').sum()),
            "disease_count": int(len(disease_group)),
            "normal_count": int(len(normal_group))
        }
        
        return insights
    except Exception as e:
        return {"error": str(e)}

@app.post("/api/predict")
async def predict(patient: PatientData):
    try:
        if model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        
        patient_dict = patient.dict()
        gender_value = 1 if patient_dict["Gender"] == "Male" else 0
        
        features = [
            patient_dict["Age"],
            gender_value,
            patient_dict["Total_Bilirubin"],
            patient_dict["Direct_Bilirubin"],
            patient_dict["Alkaline_Phosphatase"],
            patient_dict["Alamine_Aminotransferase"],
            patient_dict["Aspartate_Aminotransferase"],
            patient_dict["Total_Proteins"],
            patient_dict["Albumin"],
            patient_dict["Albumin_and_Globulin_Ratio"]
        ]
        
        X = pd.DataFrame([features], columns=feature_columns)
        X_scaled = scaler.transform(X)
        
        prediction = model.predict(X_scaled)[0]
        probability = model.predict_proba(X_scaled)[0]
        
        risk_score = float(probability[1])
        confidence = float(max(probability) * 100)
        
        if risk_score > 0.7:
            risk_level = "High Risk"
            recommendations = [
                "⚠️ Consult a hepatologist immediately",
                "📋 Complete liver function tests",
                "🩺 Ultrasound recommended",
                "🥗 Strict dietary modifications"
            ]
        elif risk_score > 0.3:
            risk_level = "Moderate Risk"
            recommendations = [
                "📅 Schedule follow-up in 3 months",
                "🏃 Start regular exercise",
                "🥦 Adopt liver-friendly diet",
                "🍷 Avoid alcohol"
            ]
        else:
            risk_level = "Low Risk"
            recommendations = [
                "✅ Maintain healthy lifestyle",
                "🏋️ Regular exercise",
                "🥗 Balanced diet",
                "📅 Annual health checkup"
            ]
        
        return {
            "success": True,
            "prediction": "Liver Disease" if prediction == 1 else "No Liver Disease",
            "risk_score": risk_score,
            "confidence": confidence,
            "risk_level": risk_level,
            "recommendations": recommendations
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
