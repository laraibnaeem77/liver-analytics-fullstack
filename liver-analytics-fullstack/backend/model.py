import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os


class LiverDiseasePredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_columns = None

    def load_and_prepare_data(self):
        """Load and prepare the liver disease dataset"""
        # Load the dataset
        df = pd.read_csv('Indian_Liver_Patient_Dataset__ILPD_.csv')

        # Check column names (adjust based on your dataset)
        # Typical columns: Age, Gender, Total_Bilirubin, Direct_Bilirubin, Alkaline_Phosphatase,
        # Alamine_Aminotransferase, Aspartate_Aminotransferase, Total_Proteins, Albumin,
        # Albumin_and_Globulin_Ratio, Dataset (1 = liver patient, 2 = not a patient)

        print("Dataset columns:", df.columns.tolist())
        print("Dataset shape:", df.shape)
        print("\nFirst few rows:")
        print(df.head())

        # Clean the data
        df = df.dropna()  # Remove missing values

        # Encode Gender (assuming 'Gender' column exists)
        if 'Gender' in df.columns:
            df['Gender'] = self.label_encoder.fit_transform(df['Gender'])

        # Separate features and target
        # Assuming last column is target (1 = liver disease, 2 = no disease)
        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]

        # Convert target to binary (1 = disease, 0 = no disease)
        y = (y == 1).astype(int)

        # Store feature columns
        self.feature_columns = X.columns.tolist()

        return X, y

    def train(self):
        """Train the model"""
        print("Loading data...")
        X, y = self.load_and_prepare_data()

        print(f"Features: {self.feature_columns}")
        print(f"Target distribution:\n{y.value_counts()}")

        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Train Random Forest model
        print("Training Random Forest model...")
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            class_weight='balanced'
        )
        self.model.fit(X_train_scaled, y_train)

        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)

        print(f"\nModel Accuracy: {accuracy:.2%}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred,
              target_names=['No Disease', 'Liver Disease']))

        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)

        print("\nTop 10 Important Features:")
        print(feature_importance.head(10))

        return accuracy

    def save_model(self):
        """Save the trained model"""
        if self.model:
            joblib.dump(self.model, 'liver_disease_model.pkl')
            joblib.dump(self.scaler, 'scaler.pkl')
            joblib.dump(self.feature_columns, 'feature_columns.pkl')
            print("Model saved successfully!")

    def load_model(self):
        """Load a trained model"""
        if os.path.exists('liver_disease_model.pkl'):
            self.model = joblib.load('liver_disease_model.pkl')
            self.scaler = joblib.load('scaler.pkl')
            self.feature_columns = joblib.load('feature_columns.pkl')
            print("Model loaded successfully!")
            return True
        return False

    def predict(self, patient_data, threshold=0.7):
        """Make prediction for a single patient with adjustable threshold
        threshold: 0.5 = default, 0.7 = 70% cutoff (more conservative)
        """
        if self.model is None:
            raise ValueError("Model not trained or loaded")

        # Convert input to DataFrame
        df = pd.DataFrame([patient_data])

        # Ensure all features are present
        for col in self.feature_columns:
            if col not in df.columns:
                df[col] = 0

        # Select only the features we need
        df = df[self.feature_columns]

        # Scale the features
        df_scaled = self.scaler.transform(df)

        # Get probability instead of raw prediction
        probability = self.model.predict_proba(df_scaled)[0]
        # Probability of Liver Disease
        risk_probability = float(probability[1])

        # Apply threshold (default 0.7 = 70%)
        prediction = 1 if risk_probability >= threshold else 0

        return {
            'prediction': 'Liver Disease' if prediction == 1 else 'No Liver Disease',
            'risk_score': risk_probability,
            'confidence': float(max(probability) * 100),
            'prediction_code': int(prediction),
            'threshold_used': threshold
        }


# Train the model if run directly
if __name__ == "__main__":
    predictor = LiverDiseasePredictor()

    # Try to load existing model, train if not exists
    if not predictor.load_model():
        print("Training new model...")
        accuracy = predictor.train()
        predictor.save_model()

    # Test with sample data
    print("\n" + "="*50)
    print("Testing with sample prediction...")

    # Create sample patient data (adjust based on your feature columns)
    if predictor.feature_columns:
        sample_patient = {col: 0 for col in predictor.feature_columns}
        # Set some realistic values
        if 'Age' in sample_patient:
            sample_patient['Age'] = 45
        if 'Gender' in sample_patient:
            sample_patient['Gender'] = 1  # Assuming 1 for male, 0 for female
        if 'Total_Bilirubin' in sample_patient:
            sample_patient['Total_Bilirubin'] = 1.2
        if 'Alkaline_Phosphatase' in sample_patient:
            sample_patient['Alkaline_Phosphatase'] = 290

        result = predictor.predict(sample_patient)
        print(f"Sample Prediction: {result}")
