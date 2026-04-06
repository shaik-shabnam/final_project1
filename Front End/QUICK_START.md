# Quick Start Guide

## 🚀 Fast Setup (5 minutes)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Create Directories
```bash
python setup_directories.py
```

### 3. Add Your Dataset
- Place `human_vital_signs_dataset_2024.csv` in `backend/data/` folder
- If you don't have the dataset, the training script will generate synthetic recovery time

### 4. Train Models
```bash
cd backend
python train_models.py
```
⏱️ This takes 5-15 minutes depending on your system

### 5. Start Backend
```bash
# Still in backend directory
python app.py
```
✅ Server runs on http://localhost:5000

### 6. Open Frontend
- Open `frontend/index.html` in your browser
- Fill in the form and click "Predict Recovery Time"

## 📝 Example API Call

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "patient_id": "P001",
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
  }'
```

## ⚠️ Troubleshooting

**"Model files not found"**
→ Run `python train_models.py` first

**"Dataset not found"**
→ Place CSV file in `backend/data/` folder

**Port 5000 already in use**
→ Change port in `backend/app.py` line 95

**Frontend can't connect**
→ Make sure backend is running on port 5000
