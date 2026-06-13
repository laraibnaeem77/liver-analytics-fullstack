import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
import warnings
warnings.filterwarnings('ignore')

class AdvancedLiverDiseasePredictor:
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.preprocessing_pipeline = None
        self.feature_selector = None
        self.selected_features = None
        self.feature_names = None
        
    def advanced_preprocessing(self, df):
        """Advanced data preprocessing"""
        print("🔧 Applying advanced preprocessing...")
        
        # Make a copy
        df_processed = df.copy()
        
        # 1. Handle missing values with KNN imputation
        numeric_cols = df_processed.select_dtypes(include=[np.number]).columns
        if df_processed[numeric_cols].isnull().any().any():
            print("   - Applying KNN imputation for missing values")
            knn_imputer = KNNImputer(n_neighbors=5)
            df_processed[numeric_cols] = knn_imputer.fit_transform(df_processed[numeric_cols])
        
        # 2. Handle categorical variables
        if 'Gender' in df_processed.columns:
            print("   - Encoding categorical variables")
            df_processed['Gender'] = df_processed['Gender'].map({'Male': 1, 'Female': 0, 'male': 1, 'female': 0})
        
        # 3. Remove outliers using IQR method
        print("   - Removing outliers")
        for col in numeric_cols:
            Q1 = df_processed[col].quantile(0.25)
            Q3 = df_processed[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 3 * IQR  # Using 3 IQR for conservative outlier removal
            upper_bound = Q3 + 3 * IQR
            df_processed[col] = df_processed[col].clip(lower_bound, upper_bound)
        
        return df_processed
    
    def create_features(self, df):
        """Feature engineering - create new features"""
        print("🔨 Creating engineered features...")
        
        df_fe = df.copy()
        
        # 1. Liver function ratios
        if 'Total_Bilirubin' in df_fe.columns and 'Direct_Bilirubin' in df_fe.columns:
            df_fe['Bilirubin_Ratio'] = df_fe['Direct_Bilirubin'] / (df_fe['Total_Bilirubin'] + 1e-6)
            df_fe['Bilirubin_Difference'] = df_fe['Total_Bilirubin'] - df_fe['Direct_Bilirubin']
        
        # 2. Enzyme ratios (De Ritis ratio - AST/ALT)
        if 'Aspartate_Aminotransferase' in df_fe.columns and 'Alamine_Aminotransferase' in df_fe.columns:
            df_fe['De_Ritis_Ratio'] = df_fe['Aspartate_Aminotransferase'] / (df_fe['Alamine_Aminotransferase'] + 1e-6)
            df_fe['Enzyme_Product'] = df_fe['Aspartate_Aminotransferase'] * df_fe['Alamine_Aminotransferase']
            df_fe['Enzyme_Sum'] = df_fe['Aspartate_Aminotransferase'] + df_fe['Alamine_Aminotransferase']
        
        # 3. Protein ratios
        if 'Albumin' in df_fe.columns and 'Total_Proteins' in df_fe.columns:
            df_fe['Albumin_Protein_Ratio'] = df_fe['Albumin'] / (df_fe['Total_Proteins'] + 1e-6)
            df_fe['Non_Albumin_Protein'] = df_fe['Total_Proteins'] - df_fe['Albumin']
        
        # 4. Age groups (categorization)
        if 'Age' in df_fe.columns:
            df_fe['Age_Group'] = pd.cut(df_fe['Age'], 
                                       bins=[0, 30, 40, 50, 60, 100], 
                                       labels=[0, 1, 2, 3, 4])
            df_fe['Age_Squared'] = df_fe['Age'] ** 2
            df_fe['Age_Log'] = np.log1p(df_fe['Age'])
        
        # 5. Risk scores
        if all(col in df_fe.columns for col in ['Alamine_Aminotransferase', 'Aspartate_Aminotransferase', 'Alkaline_Phosphatase']):
            df_fe['Liver_Enzyme_Score'] = (
                (df_fe['Alamine_Aminotransferase'] > 40).astype(int) +
                (df_fe['Aspartate_Aminotransferase'] > 40).astype(int) +
                (df_fe['Alkaline_Phosphatase'] > 120).astype(int)
            )
        
        if 'Total_Bilirubin' in df_fe.columns:
            df_fe['Bilirubin_Risk'] = (df_fe['Total_Bilirubin'] > 1.2).astype(int)
        
        # 6. Interaction features
        if 'Albumin' in df_fe.columns and 'Aspartate_Aminotransferase' in df_fe.columns:
            df_fe['Albumin_AST_Interaction'] = df_fe['Albumin'] * df_fe['Aspartate_Aminotransferase']
        
        if 'Age' in df_fe.columns and 'Alamine_Aminotransferase' in df_fe.columns:
            df_fe['Age_ALT_Interaction'] = df_fe['Age'] * df_fe['Alamine_Aminotransferase']
        
        print(f"   - Created {len(df_fe.columns) - len(df.columns)} new features")
        print(f"   - Total features: {len(df_fe.columns)}")
        
        return df_fe
    
    def handle_imbalanced_data(self, X, y):
        """Handle imbalanced dataset using SMOTE"""
        print("⚖️ Handling imbalanced data with SMOTE...")
        print(f"   - Original class distribution: {dict(pd.Series(y).value_counts())}")
        
        smote = SMOTE(random_state=42, sampling_strategy='auto')
        X_resampled, y_resampled = smote.fit_resample(X, y)
        
        print(f"   - Resampled class distribution: {dict(pd.Series(y_resampled).value_counts())}")
        return X_resampled, y_resampled
    
    def train_models(self, X_train, y_train):
        """Train multiple algorithms and compare performance"""
        print("\n🤖 Training multiple algorithms...")
        
        # Define models with hyperparameters
        models = {
            'Random Forest': RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),
            'XGBoost': XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                use_label_encoder=False,
                eval_metric='logloss'
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=150,
                max_depth=5,
                learning_rate=0.1,
                subsample=0.8,
                random_state=42
            ),
            'Support Vector Machine': SVC(
                kernel='rbf',
                C=10,
                gamma='scale',
                probability=True,
                random_state=42
            ),
            'Logistic Regression': LogisticRegression(
                C=1,
                max_iter=1000,
                random_state=42,
                class_weight='balanced'
            )
        }
        
        results = {}
        
        for name, model in models.items():
            print(f"\n   Training {name}...")
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
            
            # Train on full training set
            model.fit(X_train, y_train)
            
            results[name] = {
                'model': model,
                'cv_auc_mean': cv_scores.mean(),
                'cv_auc_std': cv_scores.std()
            }
            
            print(f"      CV ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        return results
    
    def hyperparameter_tuning(self, X_train, y_train):
        """Hyperparameter tuning for best models"""
        print("\n🎯 Performing hyperparameter tuning...")
        
        # XGBoost tuning
        print("\n   Tuning XGBoost...")
        xgb_params = {
            'n_estimators': [100, 200, 300],
            'max_depth': [4, 6, 8],
            'learning_rate': [0.05, 0.1, 0.15],
            'subsample': [0.7, 0.8, 0.9]
        }
        
        xgb = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')
        xgb_grid = GridSearchCV(xgb, xgb_params, cv=5, scoring='roc_auc', n_jobs=-1, verbose=0)
        xgb_grid.fit(X_train, y_train)
        
        print(f"      Best XGBoost params: {xgb_grid.best_params_}")
        print(f"      Best XGBoost score: {xgb_grid.best_score_:.4f}")
        
        # Random Forest tuning
        print("\n   Tuning Random Forest...")
        rf_params = {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 15, 20],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        
        rf = RandomForestClassifier(random_state=42, n_jobs=-1)
        rf_grid = GridSearchCV(rf, rf_params, cv=5, scoring='roc_auc', n_jobs=-1, verbose=0)
        rf_grid.fit(X_train, y_train)
        
        print(f"      Best Random Forest params: {rf_grid.best_params_}")
        print(f"      Best Random Forest score: {rf_grid.best_score_:.4f}")
        
        return {
            'xgb_best': xgb_grid.best_estimator_,
            'rf_best': rf_grid.best_estimator_,
            'xgb_score': xgb_grid.best_score_,
            'rf_score': rf_grid.best_score_
        }
    
    def create_ensemble(self, best_models):
        """Create an ensemble model from best performing algorithms"""
        print("\n🌟 Creating ensemble model...")
        
        ensemble = VotingClassifier(
            estimators=[
                ('xgb', best_models['xgb_best']),
                ('rf', best_models['rf_best']),
                ('gb', GradientBoostingClassifier(n_estimators=150, max_depth=5, random_state=42))
            ],
            voting='soft',  # Use probability averaging
            weights=[2, 1, 1]  # Give more weight to XGBoost
        )
        
        return ensemble
    
    def select_features(self, X, y, n_features=15):
        """Feature selection using multiple methods"""
        print(f"\n🔍 Selecting top {n_features} features...")
        
        # Method 1: ANOVA F-test
        selector_f = SelectKBest(score_func=f_classif, k=n_features)
        selector_f.fit(X, y)
        f_scores = pd.DataFrame({
            'feature': X.columns,
            'f_score': selector_f.scores_
        }).sort_values('f_score', ascending=False)
        
        # Method 2: Random Forest importance
        rf_temp = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf_temp.fit(X, y)
        rf_importance = pd.DataFrame({
            'feature': X.columns,
            'rf_importance': rf_temp.feature_importances_
        }).sort_values('rf_importance', ascending=False)
        
        # Combine methods
        combined = f_scores.merge(rf_importance, on='feature')
        combined['combined_score'] = (
            combined['f_score'] / combined['f_score'].max() +
            combined['rf_importance'] / combined['rf_importance'].max()
        ) / 2
        combined = combined.sort_values('combined_score', ascending=False)
        
        selected_features = combined.head(n_features)['feature'].tolist()
        
        print(f"   Selected features: {selected_features}")
        print(f"\n   Feature ranking:")
        for i, row in combined.head(10).iterrows():
            print(f"      {row['feature']}: {row['combined_score']:.3f}")
        
        return selected_features, combined
    
    def train_pipeline(self, df, target_col):
        """Complete training pipeline"""
        print("="*60)
        print("🚀 STARTING ADVANCED TRAINING PIPELINE")
        print("="*60)
        
        # Step 1: Advanced preprocessing
        df_clean = self.advanced_preprocessing(df)
        
        # Step 2: Feature engineering
        df_features = self.create_features(df_clean)
        
        # Step 3: Separate features and target
        if target_col in df_features.columns:
            y = df_features[target_col]
            X = df_features.drop(columns=[target_col])
        else:
            # Assume last column is target
            y = df_features.iloc[:, -1]
            X = df_features.iloc[:, :-1]
        
        # Convert target to binary
        if y.dtype == 'object':
            y = (y == 'Yes').astype(int)
        else:
            y = (y == 1).astype(int) if y.max() > 2 else y
        
        # Step 4: Feature selection
        self.selected_features, self.feature_ranking = self.select_features(X, y)
        X_selected = X[self.selected_features]
        
        # Step 5: Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_selected, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Step 6: Handle imbalance with SMOTE
        X_train_resampled, y_train_resampled = self.handle_imbalanced_data(X_train, y_train)
        
        # Step 7: Scale features
        scaler = RobustScaler()  # More robust to outliers
        X_train_scaled = scaler.fit_transform(X_train_resampled)
        X_test_scaled = scaler.transform(X_test)
        
        # Store preprocessing pipeline
        self.preprocessing_pipeline = {
            'scaler': scaler,
            'selected_features': self.selected_features,
            'feature_ranking': self.feature_ranking
        }
        
        # Step 8: Train and tune models
        results = self.train_models(X_train_scaled, y_train_resampled)
        
        # Step 9: Hyperparameter tuning
        tuned_models = self.hyperparameter_tuning(X_train_scaled, y_train_resampled)
        
        # Step 10: Create ensemble
        self.best_model = self.create_ensemble(tuned_models)
        
        # Train ensemble
        print("\n🎯 Training ensemble model...")
        self.best_model.fit(X_train_scaled, y_train_resampled)
        
        # Step 11: Evaluate on test set
        y_pred = self.best_model.predict(X_test_scaled)
        y_pred_proba = self.best_model.predict_proba(X_test_scaled)[:, 1]
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        print("\n" + "="*60)
        print("📊 MODEL PERFORMANCE ON TEST SET")
        print("="*60)
        for metric, value in metrics.items():
            print(f"   {metric.upper()}: {value:.4f}")
        
        print("\n📈 Confusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(f"   TN: {cm[0,0]:4d}  FP: {cm[0,1]:4d}")
        print(f"   FN: {cm[1,0]:4d}  TP: {cm[1,1]:4d}")
        
        # Compare with individual models
        print("\n📊 Model Comparison:")
        for name in results:
            train_pred = results[name]['model'].predict(X_test_scaled)
            train_auc = roc_auc_score(y_test, results[name]['model'].predict_proba(X_test_scaled)[:, 1])
            print(f"   {name:20s} - CV AUC: {results[name]['cv_auc_mean']:.4f}, Test AUC: {train_auc:.4f}")
        
        print(f"\n   {'ENSEMBLE':20s} - Test AUC: {metrics['roc_auc']:.4f}")
        
        self.metrics = metrics
        return metrics
    
    def save_advanced_model(self):
        """Save all model components"""
        if self.best_model:
            joblib.dump(self.best_model, 'advanced_liver_model.pkl')
            joblib.dump(self.preprocessing_pipeline, 'preprocessing_pipeline.pkl')
            joblib.dump(self.metrics, 'model_metrics.pkl')
            print("\n💾 Advanced model saved successfully!")
            return True
        return False
    
    def load_advanced_model(self):
        """Load advanced model"""
        import os
        if os.path.exists('advanced_liver_model.pkl'):
            self.best_model = joblib.load('advanced_liver_model.pkl')
            self.preprocessing_pipeline = joblib.load('preprocessing_pipeline.pkl')
            self.metrics = joblib.load('model_metrics.pkl')
            self.selected_features = self.preprocessing_pipeline['selected_features']
            print("\n✅ Advanced model loaded successfully!")
            print(f"   Previous performance: {self.metrics}")
            return True
        return False
    
    def predict_advanced(self, patient_data):
        """Make prediction with advanced preprocessing"""
        if self.best_model is None:
            raise ValueError("Model not trained or loaded")
        
        # Convert to DataFrame
        df = pd.DataFrame([patient_data])
        
        # Apply same preprocessing as training
        df_clean = self.advanced_preprocessing(df)
        df_features = self.create_features(df_clean)
        
        # Select only the features used in training
        for col in self.selected_features:
            if col not in df_features.columns:
                df_features[col] = 0
        
        df_selected = df_features[self.selected_features]
        
        # Scale features
        df_scaled = self.preprocessing_pipeline['scaler'].transform(df_selected)
        
        # Make prediction
        prediction = self.best_model.predict(df_scaled)[0]
        probability = self.best_model.predict_proba(df_scaled)[0]
        
        # Get feature importance for this prediction (using SHAP values would be better)
        feature_contribution = {}
        if hasattr(self.best_model, 'estimators_'):
            # Get average feature importance from ensemble
            for i, feature in enumerate(self.selected_features):
                importance = 0
                count = 0
                for estimator in self.best_model.estimators_:
                    if hasattr(estimator, 'feature_importances_'):
                        importance += estimator.feature_importances_[i]
                        count += 1
                if count > 0:
                    feature_contribution[feature] = float(importance / count)
        
        return {
            'prediction': 'Liver Disease' if prediction == 1 else 'No Liver Disease',
            'risk_score': float(probability[1]),
            'confidence': float(max(probability) * 100),
            'prediction_code': int(prediction),
            'feature_importance': feature_contribution,
            'model_type': 'Advanced Ensemble (XGBoost + Random Forest + GBM)',
            'model_accuracy': self.metrics.get('accuracy', 0),
            'model_auc': self.metrics.get('roc_auc', 0)
        }

# Train the model
if __name__ == "__main__":
    predictor = AdvancedLiverDiseasePredictor()
    
    # Load data
    print("📂 Loading dataset...")
    df = pd.read_csv('Indian_Liver_Patient_Dataset__ILPD_.csv')
    print(f"   Dataset shape: {df.shape}")
    print(f"   Columns: {df.columns.tolist()}")
    
    # Check if model exists
    if not predictor.load_advanced_model():
        print("\n🆕 Training new advanced model...")
        metrics = predictor.train_pipeline(df, target_col='Dataset')  # Adjust target column name
        predictor.save_advanced_model()
        
        print("\n" + "="*60)
        print("✅ TRAINING COMPLETE!")
        print("="*60)
        
        # Test with sample
        print("\n🧪 Testing with sample patient...")
        sample_patient = {
            'Age': 45,
            'Gender': 'Male',
            'Total_Bilirubin': 1.2,
            'Direct_Bilirubin': 0.5,
            'Alkaline_Phosphatase': 290,
            'Alamine_Aminotransferase': 45,
            'Aspartate_Aminotransferase': 40,
            'Total_Proteins': 6.8,
            'Albumin': 3.5,
            'Albumin_and_Globulin_Ratio': 1.1
        }
        
        result = predictor.predict_advanced(sample_patient)
        print(f"\n📋 Prediction Result:")
        for key, value in result.items():
            print(f"   {key}: {value}")
    else:
        print("\n✅ Using existing advanced model")
