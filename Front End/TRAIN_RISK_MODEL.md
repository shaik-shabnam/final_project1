# Train Risk Prediction Model

To add risk prediction functionality, you need to train the risk classification model.

## Steps:

1. **Train the risk model:**
   ```bash
   cd backend
   python train_risk_model.py
   ```

2. **Restart the Flask server:**
   ```bash
   python app.py
   ```

3. **The API will now return both:**
   - Recovery Time (regression)
   - Risk Category (classification: Low Risk / High Risk)

## What the Risk Model Does:

- Predicts patient risk level based on vital signs
- Categories: **Low Risk** or **High Risk**
- Considers factors like:
  - Age
  - Heart Rate abnormalities
  - Oxygen Saturation levels
  - Blood Pressure variations
  - BMI
  - Other vital signs

## Model Output:

The API response will include:
```json
{
  "predicted_recovery_time": "59.3 minutes",
  "recovery_time_minutes": 59.3,
  "risk_category": "Low Risk",
  "risk_confidence": 85.2,
  "risk_probability": 14.8
}
```

## Notes:

- Risk model is optional - recovery time prediction works without it
- If risk model is not trained, only recovery time will be returned
- Both models use the same input features for consistency
