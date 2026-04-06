# Dataset Directory

Place your dataset file (`human_vital_signs_dataset_2024.csv`) in this directory.

## Expected Dataset Format

The dataset should contain the following columns (or similar variations):

### Required Columns:
- **Patient ID**: Unique patient identifier
- **Age**: Patient age in years
- **Gender**: Male/Female
- **Height (m)** or **Height (cm)**: Patient height
- **Weight (kg)**: Patient weight
- **Heart Rate**: Heart rate in bpm
- **Respiratory Rate**: Respiratory rate
- **Oxygen Saturation** or **SpO2**: Oxygen saturation percentage
- **Systolic Blood Pressure**: Systolic BP
- **Diastolic Blood Pressure**: Diastolic BP

### Optional Columns (will be calculated if missing):
- **Derived_BMI** or **BMI**: Body Mass Index
- **Derived_MAP** or **MAP**: Mean Arterial Pressure
- **Derived_Pulse_Pressure** or **Pulse Pressure**: Pulse pressure
- **Recovery Time**: If present, will be used as target variable. Otherwise, synthetic recovery time will be generated.

### Notes:
- The training script will automatically handle column name variations
- Missing values will be filled with column means
- If "Recovery Time" column doesn't exist, the script will generate synthetic recovery time based on patient features
