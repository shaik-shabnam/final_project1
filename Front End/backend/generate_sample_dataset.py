"""
Generate a sample dataset for testing if you don't have the actual dataset
"""
import pandas as pd
import numpy as np
import os

# Create data directory if it doesn't exist
os.makedirs('data', exist_ok=True)

# Number of samples
n_samples = 10000

print("Generating sample dataset...")

# Generate synthetic data
np.random.seed(42)

data = {
    'Patient ID': [f'P{i:06d}' for i in range(1, n_samples + 1)],
    'Age': np.random.randint(18, 80, n_samples),
    'Gender': np.random.choice(['Male', 'Female'], n_samples),
    'Height (m)': np.random.normal(1.70, 0.10, n_samples).clip(1.50, 2.00),
    'Weight (kg)': np.random.normal(75, 15, n_samples).clip(45, 150),
    'Heart Rate': np.random.normal(72, 12, n_samples).clip(50, 120).astype(int),
    'Respiratory Rate': np.random.normal(16, 3, n_samples).clip(10, 25).astype(int),
    'Oxygen Saturation': np.random.normal(98, 2, n_samples).clip(90, 100).astype(int),
    'Systolic Blood Pressure': np.random.normal(120, 15, n_samples).clip(90, 180).astype(int),
    'Diastolic Blood Pressure': np.random.normal(80, 10, n_samples).clip(60, 120).astype(int),
    'Body Temperature': np.random.normal(37.0, 0.5, n_samples).clip(36.0, 38.5),
    'Timestamp': pd.date_range('2024-01-01', periods=n_samples, freq='1h')
}

# Calculate derived features
df = pd.DataFrame(data)
df['Derived_BMI'] = df['Weight (kg)'] / (df['Height (m)'] ** 2)
df['Derived_MAP'] = (2 * df['Diastolic Blood Pressure'] + df['Systolic Blood Pressure']) / 3
df['Derived_Pulse_Pressure'] = df['Systolic Blood Pressure'] - df['Diastolic Blood Pressure']
df['Derived_HRV'] = np.random.normal(50, 15, n_samples).clip(20, 100)

# Generate synthetic Recovery Time based on features
base_recovery = 45
age_factor = df['Age'].values / 50.0
hr_factor = (df['Heart Rate'].values - 70) / 20.0
spo2_factor = (100 - df['Oxygen Saturation'].values) / 10.0
bp_factor = (df['Systolic Blood Pressure'].values - 120) / 20.0
bmi_factor = (df['Derived_BMI'].values - 25) / 5.0
gender_factor = np.where(df['Gender'] == 'Male', 1.05, 1.0)

recovery_time = base_recovery + (age_factor * 10) + (hr_factor * 5) + (spo2_factor * 8) + \
                (np.abs(bp_factor) * 5) + (bmi_factor * 3)
recovery_time = np.clip(recovery_time * gender_factor, 15, 120)

df['Recovery Time'] = recovery_time.round(1)

# Reorder columns to match expected format
column_order = [
    'Patient ID', 'Heart Rate', 'Respiratory Rate', 'Timestamp',
    'Body Temperature', 'Oxygen Saturation', 'Systolic Blood Pressure',
    'Diastolic Blood Pressure', 'Age', 'Gender', 'Weight (kg)',
    'Height (m)', 'Derived_HRV', 'Derived_Pulse_Pressure', 'Derived_BMI',
    'Derived_MAP', 'Recovery Time'
]

df = df[column_order]

# Save to CSV
output_path = 'data/human_vital_signs_dataset_2024.csv'
df.to_csv(output_path, index=False)

print(f"\n[OK] Sample dataset generated successfully!")
print(f"  File: {output_path}")
print(f"  Samples: {n_samples}")
print(f"  Columns: {len(df.columns)}")
print(f"\nRecovery Time Statistics:")
print(f"  Min: {df['Recovery Time'].min():.1f} minutes")
print(f"  Max: {df['Recovery Time'].max():.1f} minutes")
print(f"  Mean: {df['Recovery Time'].mean():.1f} minutes")
print(f"  Std: {df['Recovery Time'].std():.1f} minutes")
print("\nYou can now run: python train_models.py")
