from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Dict, Any
import pandas as pd
import numpy as np
from model import LiverDiseasePredictor
import json

app = FastAPI(title="Liver Disease Analytics API", version="2.0.0")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the predictor
predictor = LiverDiseasePredictor()

# Try to load existing model or train new one
try:
    if not predictor.load_model():
        print("Training new model...")
        accuracy = predictor.train()
        predictor.save_model()
        print(f"Model trained with accuracy: {accuracy:.2%}")
    else:
        print("Model loaded successfully!")
except Exception as e:
    print(f"Error initializing model: {e}")
    print("Will use rule-based fallback")

# Define the input data model
class PatientData(BaseModel):
    Age: int
    Gender: str  # Male/Female
    Total_Bilirubin: float
    Direct_Bilirubin: float
    Alkaline_Phosphatase: float
    Alamine_Aminotransferase: float  # SGPT
    Aspartate_Aminotransferase: float  # SGOT
    Total_Proteins: float
    Albumin: float
    Albumin_and_Globulin_Ratio: float
    
    class Config:
        json_schema_extra = {
            "example": {
                "Age": 45,
                "Gender": "Male",
                "Total_Bilirubin": 1.2,
                "Direct_Bilirubin": 0.5,
                "Alkaline_Phosphatase": 290,
                "Alamine_Aminotransferase": 45,
                "Aspartate_Aminotransferase": 40,
                "Total_Proteins": 6.8,
                "Albumin": 3.5,
                "Albumin_and_Globulin_Ratio": 1.1
            }
        }

@app.get("/")
async def root():
    return {
        "message": "Liver Disease Analytics API",
        "version": "2.0.0",
        "endpoints": {
            "predict": "/api/predict (POST)",
            "health": "/api/health (GET)",
            "statistics": "/api/statistics (GET)"
        }
    }


@app.get("/api/insights")
async def get_insights():
    return {
        "message": "Insights endpoint",
        "data": "Add your logic here"
    }

@app.get("/api/health")
async def health_check():
    """Check if the API and model are ready"""
    return {
        "status": "healthy",
        "model_loaded": predictor.model is not None,
        "features": predictor.feature_columns
    }

@app.post("/api/predict")
async def predict_liver_disease(patient: PatientData):
    """
    Predict liver disease based on patient data using ML model
    """
    try:
        # Convert the input data to dictionary
        patient_dict = patient.dict()
        
        # Encode Gender
        if patient_dict.get('Gender') == 'Male':
            patient_dict['Gender'] = 1
        else:
            patient_dict['Gender'] = 0
        
        # Make prediction
        if predictor.model is not None:
            result = predictor.predict(patient_dict)
            
            # Add recommendations based on prediction
            recommendations = get_recommendations(result['prediction'], patient_dict)
            
            return {
                "success": True,
                "prediction": result['prediction'],
                "risk_score": result['risk_score'],
                "confidence": result['confidence'],
                "recommendations": recommendations,
                "interpretation": get_interpretation(result['risk_score'])
            }
        else:
            # Fallback to rule-based if ML model not available
            return rule_based_prediction(patient_dict)
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.get("/api/statistics")
async def get_statistics():
    """Get dataset statistics"""
    try:
        df = pd.read_csv('Indian_Liver_Patient_Dataset__ILPD_.csv')
        stats = {
            "total_samples": len(df),
            "features": df.columns.tolist(),
            "missing_values": df.isnull().sum().to_dict(),
            "basic_stats": df.describe().to_dict()
        }
        return stats
    except Exception as e:
        return {"error": str(e)}

def rule_based_prediction(patient):
    """Fallback rule-based prediction"""
    risk_score = 0
    
    # Bilirubin
    if patient.get('Total_Bilirubin', 0) > 1.2:
        risk_score += 1
    if patient.get('Direct_Bilirubin', 0) > 0.3:
        risk_score += 1
    
    # Liver enzymes
    if patient.get('Alamine_Aminotransferase', 0) > 40:
        risk_score += 1
    if patient.get('Aspartate_Aminotransferase', 0) > 40:
        risk_score += 1
    
    # Alkaline phosphatase
    if patient.get('Alkaline_Phosphatase', 0) > 120:
        risk_score += 1
    
    # Albumin
    if patient.get('Albumin', 0) < 3.5:
        risk_score += 1
    
    # Age (older patients at higher risk)
    if patient.get('Age', 0) > 50:
        risk_score += 1
    
    # Determine risk level
    if risk_score >= 4:
        prediction = "High Risk - Likely Liver Disease"
        confidence = 75 + (risk_score - 4) * 5
    elif risk_score >= 2:
        prediction = "Moderate Risk - Further Tests Recommended"
        confidence = 50 + (risk_score - 2) * 12.5
    else:
        prediction = "Low Risk - Normal"
        confidence = 85
    
    return {
        "success": True,
        "prediction": prediction,
        "risk_score": risk_score / 7,  # Normalize to 0-1
        "confidence": min(confidence, 99),
        "recommendations": get_recommendations(prediction, patient),
        "interpretation": get_interpretation(risk_score / 7),
        "note": "Using rule-based prediction (ML model not available)"
    }

def get_recommendations(prediction, patient_data):
    """Generate personalized recommendations"""
    recommendations = []
    
    if "High Risk" in prediction or "Liver Disease" in prediction:
        recommendations.extend([
            "⚠️ Consult a hepatologist immediately",
            "📋 Complete liver function tests",
            "🩺 Ultrasound or FibroScan recommended",
            "💊 Follow prescribed medication",
            "🥗 Strict dietary modifications"
        ])
    elif "Moderate Risk" in prediction:
        recommendations.extend([
            "📅 Schedule follow-up in 3 months",
            "🏃 Start regular exercise (30 min/day)",
            "🥦 Adopt liver-friendly diet",
            "🍷 Avoid alcohol completely",
            "💉 Get hepatitis vaccination"
        ])
    else:
        recommendations.extend([
            "✅ Maintain healthy lifestyle",
            "🏋️ Regular exercise (3-4 times/week)",
            "🥗 Balanced diet with fruits & vegetables",
            "💧 Stay hydrated",
            "📅 Annual health checkup"
        ])
    
    # Add specific recommendations based on values
    if patient_data.get('Alamine_Aminotransferase', 0) > 40:
        recommendations.append("📊 Elevated SGPT - Reduce fatty foods")
    if patient_data.get('Total_Bilirubin', 0) > 1.2:
        recommendations.append("🟡 High bilirubin - Check for jaundice")
    if patient_data.get('Albumin', 0) < 3.5:
        recommendations.append("🥚 Low albumin - Increase protein intake")
    
    return recommendations[:5]  # Return top 5 recommendations

def get_interpretation(risk_score):
    """Provide interpretation of risk score"""
    if risk_score > 0.7:
        return "High probability of liver disease. Immediate medical attention recommended."
    elif risk_score > 0.4:
        return "Moderate risk. Lifestyle changes and regular monitoring advised."
    elif risk_score > 0.2:
        return "Low risk. Maintain healthy habits."
    else:
        return "Very low risk. Continue healthy lifestyle."

@app.get("/api/feature-importance")
async def get_feature_importance():
    """Get feature importance from the ML model"""
    if predictor.model and predictor.feature_columns:
        importance = predictor.model.feature_importances_
        features = predictor.feature_columns
        
        importance_list = [
            {"feature": feature, "importance": float(imp)}
            for feature, imp in zip(features, importance)
        ]
        importance_list.sort(key=lambda x: x['importance'], reverse=True)
        
        return {"feature_importance": importance_list}
    else:
        return {"error": "Model not available"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
