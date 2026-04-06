# Anesthesia Recovery Time Prediction System

A full-stack machine learning application that predicts anesthesia recovery time based on patient demographic data and vital signs. The system uses multiple ML/DL models and automatically selects the best performing model for predictions.

## 🎯 Project Overview

This system predicts **estimated anesthesia recovery time** (in minutes) using patient information and vital signs. The backend trains multiple models (Linear Regression, Random Forest, XGBoost, SVR, and ANN) and automatically selects the best performing model based on RMSE, MAE, and R² scores.

## 📋 Features

- **Multiple Model Training**: Trains 5 different ML/DL models
- **Automatic Model Selection**: Selects best model based on performance metrics
- **RESTful API**: Flask-based backend with `/predict` endpoint
- **Professional Frontend**: Clean, medical-style UI with form validation
- **Real-time Predictions**: Fast API responses with proper error handling
- **CORS Enabled**: Frontend-backend integration ready

## 🏗️ Project Structure

```
project/
├── backend/
│   ├── app.py                 # Flask API server
│   ├── train_models.py        # Model training script
│   ├── models/                # Saved models (created after training)
│   │   ├── best_model.pkl
│   │   ├── scaler.pkl
│   │   ├── feature_order.pkl
│   │   └── model_evaluation_results.csv
│   └── data/                  # Dataset directory (place your CSV here)
│       └── human_vital_signs_dataset_2024.csv
├── frontend/
│   ├── index.html             # Main HTML file
│   ├── styles.css             # Styling
│   └── script.js              # Frontend logic
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## 🚀 Setup Instructions

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- Web browser (Chrome, Firefox, Edge, etc.)

### Step 1: Install Python Dependencies

1. Open a terminal/command prompt in the project root directory
2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   ```
3. Activate the virtual environment:
   - **Windows:**
     ```bash
     venv\Scripts\activate
     ```
   - **Linux/Mac:**
     ```bash
     source venv/bin/activate
     ```
4. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```

### Step 2: Prepare Dataset

1. Create a `data` directory inside the `backend` folder:
   ```bash
   mkdir backend/data
   ```
2. Place your dataset file (`human_vital_signs_dataset_2024.csv`) in `backend/data/`
   - The dataset should contain patient vital signs data
   - If the dataset doesn't have a "Recovery Time" column, the training script will generate synthetic recovery time based on features

### Step 3: Train Models

1. Navigate to the backend directory:
   ```bash
   cd backend
   ```
2. Run the training script:
   ```bash
   python train_models.py
   ```
3. Wait for training to complete (this may take several minutes)
4. The script will:
   - Load and preprocess the data
   - Train 5 models (Linear Regression, Random Forest, XGBoost, SVR, ANN)
   - Evaluate all models using RMSE, MAE, and R²
   - Select the best model automatically
   - Save the best model, scaler, and feature order to `models/` directory

### Step 4: Start Backend Server

1. While still in the `backend` directory, start the Flask server:
   ```bash
   python app.py
   ```
2. You should see:
   ```
   Starting Flask server...
   Make sure models are trained by running 'python train_models.py' first
   * Running on http://0.0.0.0:5000
   ```
3. Keep this terminal window open

### Step 5: Open Frontend

1. Open `frontend/index.html` in your web browser
   - You can double-click the file, or
   - Right-click → Open with → Your preferred browser
2. The frontend will connect to `http://localhost:5000` by default

## 📝 Usage

### Making Predictions

1. Fill in all required fields in the form:
   - **Patient Information**: Patient ID, Age, Gender, Height, Weight, BMI
   - **Vital Signs**: Heart Rate, Respiratory Rate, SpO₂, Systolic BP, Diastolic BP, MAP, Pulse Pressure

2. The form includes auto-calculation features:
   - **BMI**: Automatically calculated from Height and Weight
   - **MAP**: Automatically calculated from Systolic and Diastolic BP
   - **Pulse Pressure**: Automatically calculated from Systolic and Diastolic BP

3. Click **"Predict Recovery Time"** button

4. The predicted recovery time will be displayed in minutes

### API Endpoint

You can also make predictions directly via API:

**Endpoint:** `POST http://localhost:5000/predict`

**Request Body:**
```json
{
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
}
```

**Response:**
```json
{
    "predicted_recovery_time": "42.5 minutes"
}
```

## 🔧 Configuration

### Changing API Port

If port 5000 is already in use, modify `backend/app.py`:
```python
app.run(debug=True, host='0.0.0.0', port=5000)  # Change 5000 to your preferred port
```

### Changing Frontend API URL

If you change the backend port, update `frontend/script.js`:
```javascript
const API_BASE_URL = 'http://localhost:5000';  // Update port number
```

### Dataset Path

If your dataset is in a different location, modify `backend/train_models.py`:
```python
def load_and_preprocess_data(dataset_path='data/human_vital_signs_dataset_2024.csv'):
    # Update the path here
```

## 📊 Model Evaluation

After training, check `backend/models/model_evaluation_results.csv` for detailed performance metrics:
- **RMSE** (Root Mean Squared Error): Lower is better
- **MAE** (Mean Absolute Error): Lower is better
- **R² Score**: Higher is better (closer to 1.0)

The best model is automatically selected based on the lowest RMSE.

## 🐛 Troubleshooting

### "Model files not found" Error
- Make sure you've run `python train_models.py` first
- Check that `backend/models/` directory contains `best_model.pkl`, `scaler.pkl`, and `feature_order.pkl`

### "Dataset not found" Error
- Ensure the dataset file is in `backend/data/` directory
- Check the filename matches exactly (case-sensitive)

### Frontend can't connect to backend
- Verify the backend server is running on port 5000
- Check browser console for CORS errors
- Ensure both frontend and backend are running

### Port already in use
- Change the port in `app.py` or stop the process using port 5000

## 📦 Dependencies

- **Flask**: Web framework for API
- **Flask-CORS**: Cross-origin resource sharing
- **Pandas**: Data manipulation
- **NumPy**: Numerical computing
- **Scikit-learn**: Machine learning models and preprocessing
- **XGBoost**: Gradient boosting model
- **TensorFlow**: Deep learning (ANN)
- **Joblib**: Model serialization

## 📄 License

This project is for educational and research purposes.

## 👥 Support

For issues or questions, please check:
1. All dependencies are installed correctly
2. Dataset is in the correct location
3. Models have been trained successfully
4. Backend server is running

---

**Note**: This system is for educational purposes. Always consult medical professionals for actual medical decisions.
