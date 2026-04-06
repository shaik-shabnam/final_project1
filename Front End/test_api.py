"""
Simple test script to verify the API is working
Run this after starting the Flask server
"""

import requests
import json

API_URL = "http://localhost:5000"

def test_health():
    """Test health endpoint"""
    print("Testing health endpoint...")
    try:
        response = requests.get(f"{API_URL}/health")
        print(f"✓ Health check: {response.status_code}")
        print(f"  Response: {response.json()}")
        return True
    except Exception as e:
        print(f"✗ Health check failed: {e}")
        return False

def test_predict():
    """Test prediction endpoint"""
    print("\nTesting prediction endpoint...")
    
    test_data = {
        "patient_id": "TEST001",
        "age": 45,
        "gender": "Male",
        "height": 175,
        "weight": 75,
        "bmi": 24.5,
        "heart_rate": 72,
        "respiratory_rate": 16,
        "spo2": 98,
        "systolic_bp": 120,
        "diastolic_bp": 80,
        "map": 93.3,
        "pulse_pressure": 40
    }
    
    try:
        response = requests.post(
            f"{API_URL}/predict",
            json=test_data,
            headers={"Content-Type": "application/json"}
        )
        
        print(f"✓ Prediction request: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print(f"  Predicted Recovery Time: {result.get('predicted_recovery_time', 'N/A')}")
            return True
        else:
            print(f"  Error: {response.json()}")
            return False
    except Exception as e:
        print(f"✗ Prediction failed: {e}")
        print("  Make sure the Flask server is running on http://localhost:5000")
        return False

if __name__ == "__main__":
    print("="*60)
    print("API Test Script")
    print("="*60)
    print("\nMake sure the Flask server is running before testing!")
    print("Start server with: cd backend && python app.py\n")
    
    health_ok = test_health()
    predict_ok = test_predict()
    
    print("\n" + "="*60)
    if health_ok and predict_ok:
        print("✓ All tests passed!")
    else:
        print("✗ Some tests failed. Check the errors above.")
    print("="*60)
