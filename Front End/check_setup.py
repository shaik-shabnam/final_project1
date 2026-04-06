"""
Quick setup checker - verifies everything is ready
"""
import os
import sys

def check_setup():
    print("="*60)
    print("Anesthesia Recovery Time Prediction - Setup Checker")
    print("="*60)
    print()
    
    issues = []
    
    # Check if backend directory exists
    if not os.path.exists('backend'):
        issues.append("[X] 'backend' directory not found")
    else:
        print("[OK] Backend directory found")
    
    # Check if models exist
    model_path = 'backend/models/best_model.pkl'
    scaler_path = 'backend/models/scaler.pkl'
    
    if not os.path.exists(model_path):
        issues.append("[X] Models not trained yet")
        print("[!] Models not found - you need to train them first")
        print("    Run: cd backend && python train_models.py")
    else:
        print("[OK] Models found")
    
    if not os.path.exists(scaler_path):
        issues.append("[X] Scaler not found")
    else:
        print("[OK] Scaler found")
    
    # Check if frontend exists
    if not os.path.exists('frontend/index.html'):
        issues.append("[X] Frontend files not found")
    else:
        print("[OK] Frontend files found")
    
    # Check if dataset exists
    dataset_path = 'backend/data/human_vital_signs_dataset_2024.csv'
    if not os.path.exists(dataset_path):
        print("[!] Dataset not found (will generate synthetic data if needed)")
    else:
        print("[OK] Dataset found")
    
    print()
    print("="*60)
    
    if issues:
        print("SETUP INCOMPLETE - Issues found:")
        for issue in issues:
            print(f"  {issue}")
        print()
        print("Next steps:")
        print("1. Train models: cd backend && python train_models.py")
        print("2. Start server: cd backend && python app.py")
        print("3. Open frontend: frontend/index.html")
        return False
    else:
        print("[OK] Setup looks good!")
        print()
        print("To start the application:")
        print("1. Start backend: cd backend && python app.py")
        print("2. Open frontend: frontend/index.html")
        return True

if __name__ == '__main__':
    check_setup()
