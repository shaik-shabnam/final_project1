# 🚀 START HERE - Quick Fix for "Failed to fetch" Error

## The Problem
You're seeing "Failed to fetch" because the **backend server is not running**.

## The Solution (3 Steps)

### Step 1: Train Models (First Time Only)
Open a terminal in the project folder and run:

```bash
cd backend
python train_models.py
```

⏱️ **Wait 5-15 minutes** for training to complete.

### Step 2: Start Backend Server
**Keep the terminal open** and run:

```bash
python app.py
```

You should see:
```
Starting Flask server...
✓ Models loaded successfully
 * Running on http://0.0.0.0:5000
```

✅ **Keep this terminal window open!** The server must stay running.

### Step 3: Open Frontend
1. Open `frontend/index.html` in your web browser
2. Fill in the form
3. Click "Predict Recovery Time"

## Quick Test

To verify the backend is working, open this URL in your browser:
**http://localhost:5000/health**

You should see:
```json
{"status": "healthy", "message": "Anesthesia Recovery Time Prediction API"}
```

## Windows Users - Easy Way

Double-click `start_backend.bat` to start the server automatically!

## Still Not Working?

See `TROUBLESHOOTING.md` for detailed help.

---

**Remember:** The backend server MUST be running for the frontend to work!
