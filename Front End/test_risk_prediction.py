"""
Test script to verify risk prediction is working
"""
import requests
import json

API_URL = "http://localhost:5000"

print("="*60)
print("Testing Risk Prediction")
print("="*60)

# Test data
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
    "pulse_pressure": 40,
    "body_temperature": 37.0
}

try:
    response = requests.post(
        f"{API_URL}/predict",
        json=test_data,
        headers={"Content-Type": "application/json"}
    )
    
    print(f"\nStatus Code: {response.status_code}")
    data = response.json()
    print(f"\nResponse:")
    print(json.dumps(data, indent=2))
    
    print("\n" + "="*60)
    if 'risk_category' in data:
        print(f"[OK] Risk prediction is working!")
        print(f"  Risk Category: {data['risk_category']}")
        print(f"  Confidence: {data.get('risk_confidence', 'N/A')}%")
    else:
        print("[WARNING] Risk prediction not in response")
        if 'risk_available' in data:
            print("  Risk model not trained")
        if 'risk_error' in data:
            print(f"  Error: {data['risk_error']}")
    print("="*60)
    
except Exception as e:
    print(f"[ERROR] {e}")
