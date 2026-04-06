# Fix Risk Prediction Display - Quick Guide

## ✅ What I Fixed

1. **Frontend now ALWAYS shows risk card** - even if risk model isn't trained
2. **Better error messages** - shows why risk prediction isn't available
3. **Improved backend logging** - better error handling and debugging
4. **Console logging** - check browser console (F12) for details

## 🔧 Steps to Enable Risk Prediction

### Step 1: Train the Risk Model
```bash
cd backend
python train_risk_model.py
```

Wait for training to complete (5-10 minutes). You should see:
```
[OK] Best risk model (ModelName) saved to models/risk_model.pkl
[OK] Risk scaler saved to models/risk_scaler.pkl
```

### Step 2: Restart Flask Server
Stop your current Flask server (Ctrl+C) and restart:
```bash
python app.py
```

You should see:
```
[OK] Recovery time model loaded...
[OK] Risk prediction model loaded.
```

### Step 3: Test the Frontend
1. Open `frontend/index.html` in your browser
2. Fill in all fields
3. Click "Predict Recovery Time"
4. You should now see **BOTH**:
   - Recovery Time prediction
   - Risk Assessment (Low Risk / High Risk)

## 🧪 Test Risk Prediction

Run this test script to verify:
```bash
python test_risk_prediction.py
```

This will show you if risk prediction is working.

## 🔍 Troubleshooting

### If risk card shows "Not Available":

1. **Check if risk model is trained:**
   - Look for `backend/models/risk_model.pkl`
   - If missing, run: `python train_risk_model.py`

2. **Check Flask server logs:**
   - Should show: `[OK] Risk prediction model loaded.`
   - If not, the model files might be missing

3. **Check browser console (F12):**
   - Look for error messages
   - Check Network tab to see API response

4. **Test API directly:**
   - Run: `python test_risk_prediction.py`
   - This shows the exact API response

## 📊 Expected Response

When risk model is loaded, API returns:
```json
{
  "predicted_recovery_time": "59.3 minutes",
  "recovery_time_minutes": 59.3,
  "risk_category": "Low Risk",
  "risk_confidence": 85.2,
  "risk_probability": 14.8
}
```

## 🎨 Frontend Display

- **Green card** = Low Risk ✅
- **Red card** = High Risk ⚠️
- **Gray card** = Not Available ℹ️

The risk card will ALWAYS be visible now, showing either:
- The risk prediction (if model is trained)
- A message explaining why it's not available (if model isn't trained)
