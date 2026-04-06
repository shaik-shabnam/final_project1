"""
Train Risk Prediction Model (Classification)
Predicts Low Risk vs High Risk based on patient vital signs
"""
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import xgboost as xgb
from tensorflow import keras
from tensorflow.keras import layers
import warnings
warnings.filterwarnings('ignore')

def load_and_preprocess_data(dataset_path='data/human_vital_signs_dataset_2024.csv'):
    """Load and preprocess data for risk classification"""
    print("Loading dataset for risk prediction...")
    
    if not os.path.exists(dataset_path):
        print(f"Dataset not found at {dataset_path}")
        return None, None, None
    
    df = pd.read_csv(dataset_path)
    print(f"Dataset shape: {df.shape}")
    
    # Generate risk category based on vital signs
    # High risk if: abnormal vital signs, older age, high BMI, or longer recovery time
    print("Generating risk categories...")
    
    risk_scores = np.zeros(len(df))
    
    # Age factor (older = higher risk)
    age_factor = (df['Age'].values - 50) / 30.0
    risk_scores += np.clip(age_factor, 0, 1) * 0.3
    
    # Heart rate factor (abnormal = higher risk)
    hr_normal = 70
    hr_factor = np.abs(df['Heart Rate'].values - hr_normal) / 30.0
    risk_scores += np.clip(hr_factor, 0, 1) * 0.2
    
    # SpO2 factor (lower = higher risk)
    spo2_factor = (100 - df['Oxygen Saturation'].values) / 10.0
    risk_scores += np.clip(spo2_factor, 0, 1) * 0.25
    
    # BP factor (abnormal = higher risk)
    bp_factor = np.abs(df['Systolic Blood Pressure'].values - 120) / 40.0
    risk_scores += np.clip(bp_factor, 0, 1) * 0.15
    
    # BMI factor (high BMI = higher risk)
    if 'Derived_BMI' in df.columns:
        bmi_factor = (df['Derived_BMI'].values - 25) / 10.0
    else:
        height_m = df['Height (m)'].values
        weight_kg = df['Weight (kg)'].values
        bmi = weight_kg / (height_m ** 2)
        bmi_factor = (bmi - 25) / 10.0
    risk_scores += np.clip(bmi_factor, 0, 1) * 0.1
    
    # Normalize risk scores to 0-1
    risk_scores = np.clip(risk_scores, 0, 1)
    
    # Convert to categories: Low Risk (< 0.5), High Risk (>= 0.5)
    y = np.where(risk_scores < 0.5, 0, 1)  # 0 = Low Risk, 1 = High Risk
    
    print(f"Risk distribution: Low Risk={np.sum(y==0)}, High Risk={np.sum(y==1)}")
    
    # Prepare features (same as recovery time model)
    X = df.drop(['Patient ID', 'Timestamp', 'Recovery Time'], axis=1, errors='ignore')
    
    # Encode Gender
    if 'Gender' in X.columns:
        X['Gender'] = X['Gender'].str.lower().str[0].map({'m': 1, 'f': 0})
    
    # Handle missing values
    X = X.fillna(X.mean())
    
    # Convert Height from meters to cm if needed
    if 'Height (m)' in X.columns:
        X['Height (cm)'] = X['Height (m)'] * 100
        X = X.drop('Height (m)', axis=1)
    
    # Feature mapping
    feature_mapping = {
        'Height (cm)': ['Height (cm)', 'Height'],
        'Weight (kg)': ['Weight (kg)', 'Weight'],
        'Derived_BMI': ['Derived_BMI', 'BMI'],
        'Heart Rate': ['Heart Rate', 'HR'],
        'Respiratory Rate': ['Respiratory Rate', 'RR'],
        'Oxygen Saturation': ['Oxygen Saturation', 'SpO2', 'SpO₂'],
        'Systolic Blood Pressure': ['Systolic Blood Pressure', 'Systolic BP', 'SBP'],
        'Diastolic Blood Pressure': ['Diastolic Blood Pressure', 'Diastolic BP', 'DBP'],
        'Derived_MAP': ['Derived_MAP', 'MAP'],
        'Derived_Pulse_Pressure': ['Derived_Pulse_Pressure', 'Pulse Pressure', 'PP']
    }
    
    selected_features = []
    for target_name, possible_names in feature_mapping.items():
        found = False
        for name in possible_names:
            if name in X.columns:
                if name != target_name:
                    X = X.rename(columns={name: target_name})
                selected_features.append(target_name)
                found = True
                break
    
    if 'Age' in X.columns and 'Age' not in selected_features:
        selected_features.insert(0, 'Age')
    if 'Gender' in X.columns and 'Gender' not in selected_features:
        selected_features.insert(1, 'Gender')
    
    X = X[selected_features]
    
    # Rename columns
    column_mapping = {
        'Age': 'age',
        'Gender': 'gender',
        'Height (cm)': 'height',
        'Weight (kg)': 'weight',
        'Derived_BMI': 'bmi',
        'Heart Rate': 'heart_rate',
        'Respiratory Rate': 'respiratory_rate',
        'Oxygen Saturation': 'spo2',
        'Systolic Blood Pressure': 'systolic_bp',
        'Diastolic Blood Pressure': 'diastolic_bp',
        'Derived_MAP': 'map',
        'Derived_Pulse_Pressure': 'pulse_pressure'
    }
    
    X = X.rename(columns=column_mapping)
    
    print(f"Selected features: {X.columns.tolist()}")
    
    return X, y, X.columns.tolist()

def create_ann_classifier(input_dim):
    """Create ANN classifier for risk prediction"""
    model = keras.Sequential([
        layers.Dense(128, activation='relu', input_dim=input_dim),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def train_and_evaluate_models(X_train, X_test, y_train, y_test, feature_order):
    """Train multiple classification models and select best"""
    print("\n" + "="*60)
    print("Training Risk Prediction Models")
    print("="*60)
    
    models = {}
    results = []
    
    # 1. Logistic Regression
    print("\n[1/5] Training Logistic Regression...")
    lr = LogisticRegression(max_iter=500, random_state=42)
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)
    acc_lr = accuracy_score(y_test, y_pred_lr)
    f1_lr = f1_score(y_test, y_pred_lr)
    models['Logistic Regression'] = lr
    results.append({
        'Model': 'Logistic Regression',
        'Accuracy': acc_lr,
        'F1 Score': f1_lr
    })
    print(f"  Accuracy: {acc_lr:.4f}, F1 Score: {f1_lr:.4f}")
    
    # 2. Random Forest
    print("\n[2/5] Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    acc_rf = accuracy_score(y_test, y_pred_rf)
    f1_rf = f1_score(y_test, y_pred_rf)
    models['Random Forest'] = rf
    results.append({
        'Model': 'Random Forest',
        'Accuracy': acc_rf,
        'F1 Score': f1_rf
    })
    print(f"  Accuracy: {acc_rf:.4f}, F1 Score: {f1_rf:.4f}")
    
    # 3. XGBoost
    print("\n[3/5] Training XGBoost...")
    xgb_model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        n_jobs=-1
    )
    xgb_model.fit(X_train, y_train)
    y_pred_xgb = xgb_model.predict(X_test)
    acc_xgb = accuracy_score(y_test, y_pred_xgb)
    f1_xgb = f1_score(y_test, y_pred_xgb)
    models['XGBoost'] = xgb_model
    results.append({
        'Model': 'XGBoost',
        'Accuracy': acc_xgb,
        'F1 Score': f1_xgb
    })
    print(f"  Accuracy: {acc_xgb:.4f}, F1 Score: {f1_xgb:.4f}")
    
    # 4. SVM
    print("\n[4/5] Training SVM...")
    svm = SVC(kernel='rbf', C=100, gamma='scale', probability=True, random_state=42)
    svm.fit(X_train, y_train)
    y_pred_svm = svm.predict(X_test)
    acc_svm = accuracy_score(y_test, y_pred_svm)
    f1_svm = f1_score(y_test, y_pred_svm)
    models['SVM'] = svm
    results.append({
        'Model': 'SVM',
        'Accuracy': acc_svm,
        'F1 Score': f1_svm
    })
    print(f"  Accuracy: {acc_svm:.4f}, F1 Score: {f1_svm:.4f}")
    
    # 5. ANN
    print("\n[5/5] Training ANN...")
    ann = create_ann_classifier(X_train.shape[1])
    early_stopping = keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True
    )
    ann.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=100,
        batch_size=32,
        callbacks=[early_stopping],
        verbose=0
    )
    y_pred_ann = (ann.predict(X_test, verbose=0) > 0.5).astype(int).flatten()
    acc_ann = accuracy_score(y_test, y_pred_ann)
    f1_ann = f1_score(y_test, y_pred_ann)
    models['ANN'] = ann
    results.append({
        'Model': 'ANN',
        'Accuracy': acc_ann,
        'F1 Score': f1_ann
    })
    print(f"  Accuracy: {acc_ann:.4f}, F1 Score: {f1_ann:.4f}")
    
    # Select best model (highest F1 score)
    results_df = pd.DataFrame(results)
    print("\n" + "="*60)
    print("Model Evaluation Results")
    print("="*60)
    print(results_df.to_string(index=False))
    
    best_model_name = results_df.loc[results_df['F1 Score'].idxmax(), 'Model']
    best_model = models[best_model_name]
    best_metrics = results_df[results_df['Model'] == best_model_name].iloc[0]
    
    print("\n" + "="*60)
    print(f"Best Model: {best_model_name}")
    print(f"  Accuracy: {best_metrics['Accuracy']:.4f}")
    print(f"  F1 Score: {best_metrics['F1 Score']:.4f}")
    print("="*60)
    
    return best_model, best_model_name, results_df

def main():
    """Main training function"""
    print("="*60)
    print("Risk Prediction Model Training")
    print("="*60)
    
    X, y, feature_order = load_and_preprocess_data()
    
    if X is None:
        return
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    print(f"\nTraining set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train models
    best_model, best_model_name, results_df = train_and_evaluate_models(
        X_train_scaled, X_test_scaled, y_train, y_test, feature_order
    )
    
    # Save model and scaler
    print("\nSaving risk prediction model...")
    joblib.dump(best_model, 'models/risk_model.pkl')
    joblib.dump(scaler, 'models/risk_scaler.pkl')
    joblib.dump(feature_order, 'models/risk_feature_order.pkl')
    results_df.to_csv('models/risk_model_evaluation_results.csv', index=False)
    
    print(f"\n[OK] Best risk model ({best_model_name}) saved to models/risk_model.pkl")
    print("[OK] Risk scaler saved to models/risk_scaler.pkl")
    print("[OK] Evaluation results saved to models/risk_model_evaluation_results.csv")

if __name__ == '__main__':
    os.makedirs('models', exist_ok=True)
    main()
