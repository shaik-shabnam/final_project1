# Troubleshooting Guide

## "Failed to fetch" Error

This error means the frontend cannot connect to the backend API. Follow these steps:

### Step 1: Check if Backend is Running

1. Open a terminal/command prompt
2. Navigate to the `backend` folder:
   ```bash
   cd backend
   ```
3. Check if models exist:
   ```bash
   dir models
   ```
   You should see:
   - `best_model.pkl`
   - `scaler.pkl`
   - `feature_order.pkl`

### Step 2: Train Models (if not done)

If models don't exist:
```bash
python train_models.py
```
Wait for training to complete (5-15 minutes).

### Step 3: Start Backend Server

```bash
python app.py
```

You should see:
```
Starting Flask server...
✓ Models loaded successfully
 * Running on http://0.0.0.0:5000
```

**Keep this terminal window open!**

### Step 4: Verify Backend is Running

Open a new terminal and test:
```bash
curl http://localhost:5000/health
```

Or open in browser: http://localhost:5000/health

You should see:
```json
{"status": "healthy", "message": "Anesthesia Recovery Time Prediction API"}
```

### Step 5: Open Frontend

1. Make sure backend is still running (Step 3)
2. Open `frontend/index.html` in your browser
3. Fill in the form and click "Predict Recovery Time"

## Common Issues

### Issue: "Models not found" when starting backend

**Solution:**
1. Make sure you're in the `backend` directory
2. Run `python train_models.py` first
3. Wait for training to complete
4. Then run `python app.py`

### Issue: Port 5000 already in use

**Solution:**
1. Find what's using port 5000:
   ```bash
   netstat -ano | findstr :5000
   ```
2. Kill the process, or
3. Change port in `backend/app.py`:
   ```python
   app.run(debug=True, host='0.0.0.0', port=5001)  # Change 5000 to 5001
   ```
4. Update `frontend/script.js`:
   ```javascript
   const API_BASE_URL = 'http://localhost:5001';  // Match the port
   ```

### Issue: CORS errors in browser console

**Solution:**
- Make sure `flask-cors` is installed:
  ```bash
  pip install flask-cors
  ```
- The backend already has CORS enabled, so this shouldn't happen

### Issue: "Dataset not found" during training

**Solution:**
1. Place your dataset file in `backend/data/` folder
2. Make sure filename matches: `human_vital_signs_dataset_2024.csv`
3. Or update the path in `train_models.py`:
   ```python
   def load_and_preprocess_data(dataset_path='data/your_file.csv'):
   ```

### Issue: Frontend opens but shows blank page

**Solution:**
1. Check browser console (F12) for errors
2. Make sure all files are in `frontend/` folder:
   - `index.html`
   - `styles.css`
   - `script.js`
3. Try opening `index.html` directly (not through a server)

### Issue: Prediction returns error

**Solution:**
1. Check backend terminal for error messages
2. Verify all form fields are filled correctly
3. Check that numeric values are valid (positive numbers)
4. Make sure gender is selected (Male or Female)

## Quick Test

Test the API directly:

```bash
# Test health endpoint
curl http://localhost:5000/health

# Test prediction endpoint
curl -X POST http://localhost:5000/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"age\":45,\"gender\":\"Male\",\"height\":175,\"weight\":75,\"bmi\":24.5,\"heart_rate\":72,\"respiratory_rate\":16,\"spo2\":98,\"systolic_bp\":120,\"diastolic_bp\":80,\"map\":93.3,\"pulse_pressure\":40}"
```

## Still Having Issues?

1. Check Python version: `python --version` (should be 3.8+)
2. Reinstall dependencies: `pip install -r requirements.txt --upgrade`
3. Check for error messages in:
   - Backend terminal
   - Browser console (F12)
   - Browser Network tab (F12 → Network)
