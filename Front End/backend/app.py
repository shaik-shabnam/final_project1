from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import joblib
import os
import traceback

app = Flask(__name__)
# Enable CORS for all routes and origins
CORS(app, resources={r"/*": {"origins": "*"}})

# Paths relative to backend directory
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'best_model.pkl')
SCALER_PATH = os.path.join(os.path.dirname(__file__), 'models', 'scaler.pkl')
FEATURE_ORDER_PATH = os.path.join(os.path.dirname(__file__), 'models', 'feature_order.pkl')

# Risk prediction model paths
RISK_MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'risk_model.pkl')
RISK_SCALER_PATH = os.path.join(os.path.dirname(__file__), 'models', 'risk_scaler.pkl')
RISK_FEATURE_ORDER_PATH = os.path.join(os.path.dirname(__file__), 'models', 'risk_feature_order.pkl')

# Global variables for models, scalers, and feature orders
model = None
scaler = None
feature_order = None
risk_model = None
risk_scaler = None
risk_feature_order = None

def load_models():
    """Load models if they exist"""
    global model, scaler, feature_order, risk_model, risk_scaler, risk_feature_order
    recovery_loaded = False
    risk_loaded = False
    
    try:
        # Load recovery time prediction model
        if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
            model = joblib.load(MODEL_PATH)
            scaler = joblib.load(SCALER_PATH)
            
            if os.path.exists(FEATURE_ORDER_PATH):
                feature_order = joblib.load(FEATURE_ORDER_PATH)
            else:
                feature_order = ['age', 'gender', 'height', 'weight', 'bmi', 
                                'heart_rate', 'respiratory_rate', 'spo2',
                                'systolic_bp', 'diastolic_bp', 'map', 'pulse_pressure']
            
            recovery_loaded = True
            print(f"[OK] Recovery time model loaded. Feature order: {feature_order}")
        else:
            print("[WARNING] Recovery time models not found.")
            print(f"  Looking for: {MODEL_PATH}")
        
        # Load risk prediction model
        if os.path.exists(RISK_MODEL_PATH) and os.path.exists(RISK_SCALER_PATH):
            risk_model = joblib.load(RISK_MODEL_PATH)
            risk_scaler = joblib.load(RISK_SCALER_PATH)
            
            if os.path.exists(RISK_FEATURE_ORDER_PATH):
                risk_feature_order = joblib.load(RISK_FEATURE_ORDER_PATH)
            else:
                risk_feature_order = feature_order  # Use same order if not saved
            
            risk_loaded = True
            print(f"[OK] Risk prediction model loaded.")
        else:
            print("[WARNING] Risk prediction models not found.")
            print(f"  Run: python train_risk_model.py to train risk model")
        
        return recovery_loaded or risk_loaded
        
    except Exception as e:
        print(f"[ERROR] Error loading models: {str(e)}")
        traceback.print_exc()
        return False

# Try to load models at startup
load_models()

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    recovery_loaded = model is not None and scaler is not None
    risk_loaded = risk_model is not None and risk_scaler is not None
    return jsonify({
        "status": "healthy" if (recovery_loaded or risk_loaded) else "models_not_loaded",
        "message": "Anesthesia Recovery Time & Risk Prediction API",
        "recovery_model_loaded": recovery_loaded,
        "risk_model_loaded": risk_loaded
    })

@app.route('/predict', methods=['POST', 'OPTIONS'])
def predict():
    """
    Predict anesthesia recovery time from patient data
    
    Expected JSON input:
    {
        "patient_id": "string",
        "age": number,
        "gender": "Male" or "Female",
        "height": number (cm),
        "weight": number (kg),
        "bmi": number,
        "heart_rate": number,
        "respiratory_rate": number,
        "spo2": number,
        "systolic_bp": number,
        "diastolic_bp": number,
        "map": number,
        "pulse_pressure": number
    }
    """
    # Handle CORS preflight
    if request.method == 'OPTIONS':
        return jsonify({}), 200
    
    # Check if at least one model is loaded
    if (model is None or scaler is None) and (risk_model is None or risk_scaler is None):
        return jsonify({
            "error": "Models not loaded. Please train models first:\n- Recovery time: python train_models.py\n- Risk prediction: python train_risk_model.py"
        }), 503
    
    try:
        # Get JSON data from request
        data = request.get_json()
        
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400
        
        # Extract and validate required fields
        required_fields = [
            'age', 'gender', 'height', 'weight', 'bmi',
            'heart_rate', 'respiratory_rate', 'spo2',
            'systolic_bp', 'diastolic_bp', 'map', 'pulse_pressure'
        ]
        
        # Body temperature is optional for backward compatibility
        optional_fields = ['body_temperature']
        
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            return jsonify({
                "error": f"Missing required fields: {', '.join(missing_fields)}"
            }), 400
        
        # Validate numeric fields
        numeric_fields = ['age', 'height', 'weight', 'bmi', 'heart_rate', 
                         'respiratory_rate', 'spo2', 'systolic_bp', 
                         'diastolic_bp', 'map', 'pulse_pressure']
        for field in numeric_fields:
            try:
                value = float(data[field])
                if value <= 0:
                    return jsonify({
                        "error": f"Invalid value for {field}: must be greater than 0"
                    }), 400
            except (ValueError, TypeError):
                return jsonify({
                    "error": f"Invalid value for {field}: must be a number"
                }), 400
        
        # Validate body temperature if provided (optional)
        if 'body_temperature' in data:
            try:
                temp = float(data['body_temperature'])
                if temp < 35.0 or temp > 40.0:
                    return jsonify({
                        "error": "Body temperature must be between 35.0°C and 40.0°C"
                    }), 400
            except (ValueError, TypeError):
                return jsonify({
                    "error": "Invalid body temperature: must be a number"
                }), 400
        
        # Validate gender
        gender = str(data['gender']).strip()
        if gender.lower() not in ['male', 'female', 'm', 'f']:
            return jsonify({
                "error": "Invalid gender. Must be 'Male' or 'Female'"
            }), 400
        
        # Prepare feature vector in the correct order
        # Gender encoding: Male=1, Female=0
        gender_encoded = 1 if gender.lower() in ['male', 'm'] else 0
        
        # Use the feature order from training
        feature_dict = {
            'age': float(data['age']),
            'gender': gender_encoded,
            'height': float(data['height']),
            'weight': float(data['weight']),
            'bmi': float(data['bmi']),
            'heart_rate': float(data['heart_rate']),
            'respiratory_rate': float(data['respiratory_rate']),
            'spo2': float(data['spo2']),
            'systolic_bp': float(data['systolic_bp']),
            'diastolic_bp': float(data['diastolic_bp']),
            'map': float(data['map']),
            'pulse_pressure': float(data['pulse_pressure'])
        }
        
        # Create feature array in the correct order
        features = np.array([[feature_dict[f] for f in feature_order]], dtype=np.float64)
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Make prediction
        prediction = model.predict(features_scaled)
        
        # Handle different model output formats
        if isinstance(prediction, np.ndarray):
            prediction_value = float(prediction[0])
        else:
            prediction_value = float(prediction)
        
        # Ensure prediction is positive and reasonable (in minutes)
        recovery_time = max(15, min(120, prediction_value))  # Clamp between 15-120 minutes
        
        # Format response
        response = {
            "predicted_recovery_time": f"{recovery_time:.1f} minutes",
            "recovery_time_minutes": round(recovery_time, 1)
        }
        
        # Add risk prediction if model is available
        if risk_model is not None and risk_scaler is not None:
            try:
                # Use same features for risk prediction
                risk_features = np.array([[feature_dict[f] for f in risk_feature_order]], dtype=np.float64)
                risk_features_scaled = risk_scaler.transform(risk_features)
                
                # Get risk prediction - handle different model types
                risk_probability = None
                
                if hasattr(risk_model, 'predict_proba'):
                    # For sklearn models with predict_proba
                    risk_proba = risk_model.predict_proba(risk_features_scaled)
                    # Handle different output shapes
                    if isinstance(risk_proba, np.ndarray):
                        if risk_proba.ndim == 2:
                            # 2D array: [[prob_class_0, prob_class_1]]
                            # Use item() to convert numpy scalar to Python scalar
                            risk_probability = float(risk_proba[0, 1].item())
                        elif risk_proba.ndim == 1:
                            # 1D array: [prob_class_0, prob_class_1]
                            risk_probability = float(risk_proba[1].item())
                        else:
                            # Flatten and take last element, convert to scalar
                            risk_proba_flat = risk_proba.flatten()
                            risk_probability = float(risk_proba_flat[-1].item())
                    else:
                        # Not a numpy array, try direct conversion
                        try:
                            risk_probability = float(risk_proba[1] if len(risk_proba) > 1 else risk_proba[0])
                        except (TypeError, IndexError):
                            # If that fails, try item() if available
                            if hasattr(risk_proba, 'item'):
                                risk_probability = float(risk_proba.item())
                            else:
                                risk_probability = float(risk_proba)
                        
                elif hasattr(risk_model, 'predict'):
                    # For models with only predict (binary output)
                    risk_pred = risk_model.predict(risk_features_scaled)
                    
                    # Handle different output formats
                    if isinstance(risk_pred, np.ndarray):
                        # Convert array to scalar properly
                        if risk_pred.ndim == 0:
                            # 0-dimensional array - use item()
                            risk_pred_value = int(risk_pred.item())
                        elif risk_pred.size == 1:
                            # Single element array - use item() to convert to Python scalar
                            risk_pred_value = int(risk_pred.item())
                        else:
                            # Multiple elements - take first and convert
                            risk_pred_value = int(risk_pred.flatten()[0].item())
                    else:
                        # Already a scalar
                        risk_pred_value = int(risk_pred)
                    
                    # Convert binary prediction (0 or 1) to probability
                    # If prediction is 1 (High Risk), use 0.75 confidence
                    # If prediction is 0 (Low Risk), use 0.25 (meaning 75% confident it's Low Risk)
                    if risk_pred_value == 1:
                        risk_probability = 0.75  # High risk with 75% confidence
                    else:
                        risk_probability = 0.25  # Low risk (75% confidence it's low)
                else:
                    raise ValueError("Risk model doesn't have predict or predict_proba method")
                
                # Ensure we have a valid probability
                if risk_probability is None:
                    raise ValueError("Could not extract risk probability from model")
                
                # Clamp probability to [0, 1]
                risk_probability = max(0.0, min(1.0, float(risk_probability)))
                
                # Determine risk category
                risk_category = "High Risk" if risk_probability >= 0.5 else "Low Risk"
                risk_confidence = risk_probability if risk_probability >= 0.5 else (1 - risk_probability)
                
                response["risk_category"] = risk_category
                response["risk_confidence"] = round(risk_confidence * 100, 1)
                response["risk_probability"] = round(risk_probability * 100, 1)
                
                print(f"[INFO] Risk prediction: {risk_category} (confidence: {risk_confidence*100:.1f}%)")
                
            except Exception as e:
                error_msg = f"Risk prediction failed: {str(e)}"
                print(f"[ERROR] {error_msg}")
                traceback.print_exc()
                response["risk_error"] = error_msg
                # Continue without risk prediction
        else:
            print("[INFO] Risk model not loaded - skipping risk prediction")
            response["risk_available"] = False
        
        return jsonify(response), 200
        
    except ValueError as e:
        return jsonify({"error": f"Invalid input data: {str(e)}"}), 400
    except KeyError as e:
        return jsonify({"error": f"Missing required field: {str(e)}"}), 400
    except Exception as e:
        error_msg = f"Prediction error: {str(e)}"
        print(f"[ERROR] {error_msg}")
        traceback.print_exc()
        return jsonify({"error": error_msg}), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500

if __name__ == '__main__':
    # Check if models directory exists
    models_dir = os.path.join(os.path.dirname(__file__), 'models')
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
        print(f"[INFO] Created models directory: {models_dir}")
    
    print("="*60)
    print("Starting Flask server...")
    print("="*60)
    
    if model is None or scaler is None:
        print("[WARNING] Models not loaded!")
        print("  Please train models first: python train_models.py")
        print("  The server will start but predictions will fail.")
    else:
        print("[OK] Models loaded and ready for predictions")
    
    print(f"[INFO] Server will run on http://localhost:5000")
    print(f"[INFO] Health check: http://localhost:5000/health")
    print("="*60)
    
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
