import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

class LiverDiseasePredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_columns = None
        
    def load_and_prepare_data(self):
        """Load and prepare the liver disease dataset"""
        # Define column names
        column_names = [
            "Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin", 
            "Alkaline_Phosphatase", "Alamine_Aminotransferase", 
            "Aspartate_Aminotransferase", "Total_Proteins", "Albumin", 
            "Albumin_and_Globulin_Ratio", "Dataset"
        ]
        
        # Load the dataset WITHOUT header (since first row is data)
        df = pd.read_csv("Indian_Liver_Patient_Dataset__ILPD_.csv", 
                        header=None, 
                        names=column_names)
        
        print("="*60)
        print("DATASET INFO")
        print("="*60)
        print(f"Dataset shape: {df.shape}")
        print(f"\nFirst 5 rows:")
        print(df.head())
        
        # Convert Gender to numeric
        df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})
        
        # Convert all columns to numeric
        for col in column_names:
            if col != "Gender":
                df[col] = pd.to_numeric(df[col], errors="coerce")
        
        # Remove any rows with missing values
        before_drop = len(df)
        df = df.dropna()
        print(f"\nRows removed due to missing values: {before_drop - len(df)}")
        
        # Separate features and target
        X = df.drop("Dataset", axis=1)
        y = df["Dataset"]
        
        # Convert target to binary (1 = liver disease, 0 = no disease)
        y = (y == 1).astype(int)
        
        # Store feature columns
        self.feature_columns = X.columns.tolist()
        
        print(f"\nFinal dataset shape: {X.shape}")
        print(f"\nTarget distribution:")
        print(f"  Liver Disease (1): {(y == 1).sum()} ({(y==1).sum()/len(y)*100:.1f}%)")
        print(f"  No Disease (0): {(y == 0).sum()} ({(y==0).sum()/len(y)*100:.1f}%)")
        print(f"\nFeatures: {self.feature_columns}")
        
        return X, y
    
    def train(self):
        """Train the model"""
        print("\n" + "="*60)
        print("TRAINING MODEL")
        print("="*60)
        
        X, y = self.load_and_prepare_data()
        
        if len(X) == 0:
            raise ValueError("No data available after cleaning!")
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"\nTraining set size: {len(X_train)}")
        print(f"Test set size: {len(X_test)}")
        
        # Scale features
        print("\nScaling features...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train Random Forest model
        print("Training Random Forest model...")
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        )
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        
        print("\n" + "="*60)
        print("MODEL PERFORMANCE")
        print("="*60)
        print(f"Model Accuracy: {accuracy:.2%}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=["No Disease", "Liver Disease"]))
        
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(f"  True Negatives: {cm[0,0]:4d}  |  False Positives: {cm[0,1]:4d}")
        print(f"  False Negatives: {cm[1,0]:4d}  |  True Positives: {cm[1,1]:4d}")
        
        # Feature importance
        feature_importance = pd.DataFrame({
            "feature": self.feature_columns,
            "importance": self.model.feature_importances_
        }).sort_values("importance", ascending=False)
        
        print("\n" + "="*60)
        print("FEATURE IMPORTANCE")
        print("="*60)
        for i, row in feature_importance.head(10).iterrows():
            print(f"  {row['feature']:30s}: {row['importance']:.4f}")
        
        return accuracy
    
    def save_model(self):
        """Save the trained model"""
        if self.model:
            joblib.dump(self.model, "liver_disease_model.pkl")
            joblib.dump(self.scaler, "scaler.pkl")
            joblib.dump(self.feature_columns, "feature_columns.pkl")
            joblib.dump(self.label_encoder, "label_encoder.pkl")
            print("\n✅ Model saved successfully!")
            print("   Files created:")
            print("   - liver_disease_model.pkl")
            print("   - scaler.pkl")
            print("   - feature_columns.pkl")
    
    def load_model(self):
        """Load a trained model"""
        if os.path.exists("liver_disease_model.pkl"):
            self.model = joblib.load("liver_disease_model.pkl")
            self.scaler = joblib.load("scaler.pkl")
            self.feature_columns = joblib.load("feature_columns.pkl")
            self.label_encoder = joblib.load("label_encoder.pkl")
            print("✅ Model loaded successfully!")
            return True
        return False
    
    def predict(self, patient_data):
        """Make prediction for a single patient"""
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        
        df = pd.DataFrame([patient_data])
        
        for col in self.feature_columns:
            if col not in df.columns:
                df[col] = 0
        
        df = df[self.feature_columns]
        df_scaled = self.scaler.transform(df)
        
        prediction = self.model.predict(df_scaled)[0]
        probability = self.model.predict_proba(df_scaled)[0]
        
        return {
            "prediction": "Liver Disease" if prediction == 1 else "No Liver Disease",
            "risk_score": float(probability[1]),
            "confidence": float(max(probability) * 100),
            "prediction_code": int(prediction)
        }

if __name__ == "__main__":
    print("\n" + "="*60)
    print("LIVER DISEASE PREDICTION SYSTEM")
    print("="*60)
    
    predictor = LiverDiseasePredictor()
    
    if not predictor.load_model():
        print("\n🆕 Training new model...")
        try:
            accuracy = predictor.train()
            predictor.save_model()
            
            # Test with sample data
            print("\n" + "="*60)
            print("TESTING WITH SAMPLE PATIENT")
            print("="*60)
            
            sample_patient = {
                "Age": 45,
                "Gender": 1,
                "Total_Bilirubin": 1.2,
                "Direct_Bilirubin": 0.5,
                "Alkaline_Phosphatase": 290,
                "Alamine_Aminotransferase": 45,
                "Aspartate_Aminotransferase": 40,
                "Total_Proteins": 6.8,
                "Albumin": 3.5,
                "Albumin_and_Globulin_Ratio": 1.1
            }
            
            result = predictor.predict(sample_patient)
            print(f"\n📊 Sample Patient Data:")
            for key, value in sample_patient.items():
                print(f"  {key}: {value}")
            print(f"\n🎯 Prediction Result:")
            print(f"  Diagnosis: {result['prediction']}")
            print(f"  Risk Score: {result['risk_score']:.2%}")
            print(f"  Confidence: {result['confidence']:.1f}%")
            
            print("\n" + "="*60)
            print("✅ MODEL READY FOR USE!")
            print("="*60)
            
        except Exception as e:
            print(f"\n❌ Error during training: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("\n✅ Using existing trained model")
        print(f"Features used: {predictor.feature_columns}")
