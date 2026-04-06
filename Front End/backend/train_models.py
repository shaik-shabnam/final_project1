"""
Model Training Script for Anesthesia Recovery Time Prediction
Trains multiple ML/DL models and selects the best performing one
"""

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
import xgboost as xgb
from tensorflow import keras
from tensorflow.keras import layers
import warnings
warnings.filterwarnings('ignore')

# Create models directory if it doesn't exist
os.makedirs('models', exist_ok=True)

def load_and_preprocess_data(dataset_path='data/human_vital_signs_dataset_2024.csv'):
    """
    Load and preprocess the dataset for regression
    If Recovery Time column doesn't exist, generate it based on features
    """
    print("Loading dataset...")
    
    # Check if dataset exists
    if not os.path.exists(dataset_path):
        print(f"Dataset not found at {dataset_path}")
        print("Please place 'human_vital_signs_dataset_2024.csv' in the 'data' directory")
        print("Or update the dataset_path in train_models.py")
        return None, None, None
    
    df = pd.read_csv(dataset_path)
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # Check if Recovery Time column exists
    recovery_time_cols = [col for col in df.columns if 'recovery' in col.lower() or 'recovery_time' in col.lower()]
    
    if recovery_time_cols:
        # Use existing recovery time column
        y = df[recovery_time_cols[0]].values
        print(f"Using existing Recovery Time column: {recovery_time_cols[0]}")
    else:
        # Generate synthetic recovery time based on features
        # Recovery time is influenced by age, vital signs, BMI, etc.
        print("Recovery Time column not found. Generating synthetic recovery time...")
        
        # Base recovery time (30-90 minutes)
        base_recovery = 45
        
        # Age factor (older patients take longer)
        age_factor = df['Age'].values / 50.0
        
        # Vital signs factors
        hr_factor = (df['Heart Rate'].values - 70) / 20.0  # Normal HR ~70
        spo2_factor = (100 - df['Oxygen Saturation'].values) / 10.0  # Lower SpO2 = longer recovery
        bp_factor = (df['Systolic Blood Pressure'].values - 120) / 20.0  # Normal BP ~120
        
        # BMI factor (higher BMI = longer recovery)
        if 'Derived_BMI' in df.columns:
            bmi_factor = (df['Derived_BMI'].values - 25) / 5.0
        else:
            # Calculate BMI if not present
            height_m = df['Height (m)'].values
            weight_kg = df['Weight (kg)'].values
            bmi = weight_kg / (height_m ** 2)
            bmi_factor = (bmi - 25) / 5.0
        
        # Gender factor (slight difference)
        gender_factor = np.where(df['Gender'].str.lower().str[0] == 'm', 1.05, 1.0)
        
        # Generate recovery time (minutes)
        y = base_recovery + (age_factor * 10) + (hr_factor * 5) + (spo2_factor * 8) + \
            (abs(bp_factor) * 5) + (bmi_factor * 3)
        y = np.clip(y, 15, 120)  # Clamp between 15-120 minutes
        y = y * gender_factor
        
        print(f"Generated recovery time range: {y.min():.1f} - {y.max():.1f} minutes")
    
    # Prepare features
    # Drop non-informative columns
    X = df.drop(['Patient ID', 'Timestamp', 'Risk Category'], axis=1, errors='ignore')
    
    # Drop recovery time if it exists as a column
    if recovery_time_cols:
        X = X.drop(recovery_time_cols, axis=1)
    
    # Encode Gender: Male=1, Female=0
    if 'Gender' in X.columns:
        X['Gender'] = X['Gender'].str.lower().str[0].map({'m': 1, 'f': 0})
    
    # Handle missing values
    X = X.fillna(X.mean())
    
    # Convert Height from meters to cm if needed
    if 'Height (m)' in X.columns:
        X['Height (cm)'] = X['Height (m)'] * 100
        X = X.drop('Height (m)', axis=1)
    
    # Ensure we have the required features
    required_features = [
        'Age', 'Gender', 'Height (cm)', 'Weight (kg)', 'Derived_BMI',
        'Heart Rate', 'Respiratory Rate', 'Oxygen Saturation',
        'Systolic Blood Pressure', 'Diastolic Blood Pressure',
        'Derived_MAP', 'Derived_Pulse_Pressure'
    ]
    
    # Map column names (handle variations)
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
    
    # Select and rename columns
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
        if not found:
            print(f"Warning: {target_name} not found in dataset")
    
    # Add Age and Gender if not already added
    if 'Age' in X.columns and 'Age' not in selected_features:
        selected_features.insert(0, 'Age')
    if 'Gender' in X.columns and 'Gender' not in selected_features:
        selected_features.insert(1, 'Gender')
    
    # Check if we have all required features
    missing_features = [f for f in selected_features if f not in X.columns]
    if missing_features:
        print(f"Error: Missing required features: {missing_features}")
        print(f"Available columns: {X.columns.tolist()}")
        return None, None, None
    
    # Select only the features we need
    X = X[selected_features]
    
    # Rename columns to match API expectations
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
    print(f"Feature count: {len(X.columns)}")
    
    return X, y, X.columns.tolist()

def create_ann_model(input_dim):
    """Create a Feed Forward Neural Network"""
    model = keras.Sequential([
        layers.Dense(128, activation='relu', input_dim=input_dim),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='linear')
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    
    return model

def train_and_evaluate_models(X_train, X_test, y_train, y_test, feature_order):
    """Train multiple models and evaluate them"""
    
    print("\n" + "="*60)
    print("Training and Evaluating Models")
    print("="*60)
    
    models = {}
    results = []
    
    # 1. Linear Regression
    print("\n[1/5] Training Linear Regression...")
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)
    rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
    mae_lr = mean_absolute_error(y_test, y_pred_lr)
    r2_lr = r2_score(y_test, y_pred_lr)
    models['Linear Regression'] = lr
    results.append({
        'Model': 'Linear Regression',
        'RMSE': rmse_lr,
        'MAE': mae_lr,
        'R²': r2_lr
    })
    print(f"  RMSE: {rmse_lr:.2f}, MAE: {mae_lr:.2f}, R²: {r2_lr:.4f}")
    
    # 2. Random Forest
    print("\n[2/5] Training Random Forest...")
    rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
    mae_rf = mean_absolute_error(y_test, y_pred_rf)
    r2_rf = r2_score(y_test, y_pred_rf)
    models['Random Forest'] = rf
    results.append({
        'Model': 'Random Forest',
        'RMSE': rmse_rf,
        'MAE': mae_rf,
        'R²': r2_rf
    })
    print(f"  RMSE: {rmse_rf:.2f}, MAE: {mae_rf:.2f}, R²: {r2_rf:.4f}")
    
    # 3. XGBoost
    print("\n[3/5] Training XGBoost...")
    xgb_model = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        n_jobs=-1
    )
    xgb_model.fit(X_train, y_train)
    y_pred_xgb = xgb_model.predict(X_test)
    rmse_xgb = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
    mae_xgb = mean_absolute_error(y_test, y_pred_xgb)
    r2_xgb = r2_score(y_test, y_pred_xgb)
    models['XGBoost'] = xgb_model
    results.append({
        'Model': 'XGBoost',
        'RMSE': rmse_xgb,
        'MAE': mae_xgb,
        'R²': r2_xgb
    })
    print(f"  RMSE: {rmse_xgb:.2f}, MAE: {mae_xgb:.2f}, R²: {r2_xgb:.4f}")
    
    # 4. SVR
    print("\n[4/5] Training SVR...")
    svr = SVR(kernel='rbf', C=100, gamma='scale', epsilon=0.1)
    svr.fit(X_train, y_train)
    y_pred_svr = svr.predict(X_test)
    rmse_svr = np.sqrt(mean_squared_error(y_test, y_pred_svr))
    mae_svr = mean_absolute_error(y_test, y_pred_svr)
    r2_svr = r2_score(y_test, y_pred_svr)
    models['SVR'] = svr
    results.append({
        'Model': 'SVR',
        'RMSE': rmse_svr,
        'MAE': mae_svr,
        'R²': r2_svr
    })
    print(f"  RMSE: {rmse_svr:.2f}, MAE: {mae_svr:.2f}, R²: {r2_svr:.4f}")
    
    # 5. ANN (Feed Forward Neural Network)
    print("\n[5/5] Training ANN (Feed Forward Neural Network)...")
    ann = create_ann_model(X_train.shape[1])
    # Train with early stopping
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
    y_pred_ann = ann.predict(X_test, verbose=0).flatten()
    rmse_ann = np.sqrt(mean_squared_error(y_test, y_pred_ann))
    mae_ann = mean_absolute_error(y_test, y_pred_ann)
    r2_ann = r2_score(y_test, y_pred_ann)
    models['ANN'] = ann
    results.append({
        'Model': 'ANN',
        'RMSE': rmse_ann,
        'MAE': mae_ann,
        'R²': r2_ann
    })
    print(f"  RMSE: {rmse_ann:.2f}, MAE: {mae_ann:.2f}, R²: {r2_ann:.4f}")
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    print("\n" + "="*60)
    print("Model Evaluation Results")
    print("="*60)
    print(results_df.to_string(index=False))
    
    # Select best model (lowest RMSE)
    best_model_name = results_df.loc[results_df['RMSE'].idxmin(), 'Model']
    best_model = models[best_model_name]
    best_metrics = results_df[results_df['Model'] == best_model_name].iloc[0]
    
    print("\n" + "="*60)
    print(f"Best Model: {best_model_name}")
    print(f"  RMSE: {best_metrics['RMSE']:.2f}")
    print(f"  MAE: {best_metrics['MAE']:.2f}")
    print(f"  R²: {best_metrics['R²']:.4f}")
    print("="*60)
    
    return best_model, best_model_name, results_df

def main():
    """Main training function"""
    print("="*60)
    print("Anesthesia Recovery Time Prediction - Model Training")
    print("="*60)
    
    # Load and preprocess data
    X, y, feature_order = load_and_preprocess_data()
    
    if X is None:
        return
    
    # Split data
    print("\nSplitting data into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Scale features
    print("\nScaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train and evaluate models
    best_model, best_model_name, results_df = train_and_evaluate_models(
        X_train_scaled, X_test_scaled, y_train, y_test, feature_order
    )
    
    # Save best model, scaler, and feature order
    print("\nSaving best model and preprocessing artifacts...")
    joblib.dump(best_model, 'models/best_model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(feature_order, 'models/feature_order.pkl')
    
    # Save results
    results_df.to_csv('models/model_evaluation_results.csv', index=False)
    
    print(f"\n✓ Best model ({best_model_name}) saved to models/best_model.pkl")
    print("✓ Scaler saved to models/scaler.pkl")
    print("✓ Feature order saved to models/feature_order.pkl")
    print("✓ Evaluation results saved to models/model_evaluation_results.csv")
    print("\nTraining complete! You can now start the Flask API with 'python app.py'")

if __name__ == '__main__':
    main()
