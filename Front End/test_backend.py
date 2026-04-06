"""
Quick test script to verify backend is working correctly
"""
import requests
import json

API_URL = "http://localhost:5000"

print("="*60)
print("Testing Backend API")
print("="*60)

# Test 1: Health Check
print("\n[1] Testing Health Endpoint...")
try:
    response = requests.get(f"{API_URL}/health")
    print(f"   Status Code: {response.status_code}")
    data = response.json()
    print(f"   Response: {json.dumps(data, indent=2)}")
    if data.get('models_loaded'):
        print("   [OK] Models are loaded!")
    else:
        print("   [WARNING] Models not loaded")
except Exception as e:
    print(f"   [ERROR] {e}")

# Test 2: Prediction
print("\n[2] Testing Prediction Endpoint...")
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
    print(f"   Status Code: {response.status_code}")
    data = response.json()
    print(f"   Response: {json.dumps(data, indent=2)}")
    
    if response.status_code == 200:
        print(f"   [OK] Prediction successful!")
        print(f"   [OK] Predicted Recovery Time: {data.get('predicted_recovery_time', 'N/A')}")
    else:
        print(f"   [ERROR] Prediction failed: {data.get('error', 'Unknown error')}")
        
except requests.exceptions.ConnectionError:
    print("   [ERROR] Cannot connect to backend. Make sure Flask server is running!")
except Exception as e:
    print(f"   [ERROR] {e}")

print("\n" + "="*60)
print("Test Complete!")
print("="*60)
print("\nTo see backend logs, check the Flask server terminal window.")
print("You should see request logs like:")
print("  127.0.0.1 - - [DATE] 'POST /predict HTTP/1.1' 200 -")
