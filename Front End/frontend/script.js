// API Configuration
const API_BASE_URL = 'http://localhost:5000';

// Form elements
const form = document.getElementById('predictionForm');
const predictBtn = document.getElementById('predictBtn');
const resetBtn = document.getElementById('resetBtn');
const resultsSection = document.getElementById('results');
const errorSection = document.getElementById('error');
const loadingSection = document.getElementById('loading');
const recoveryTimeElement = document.getElementById('recoveryTime');
const errorMessageElement = document.getElementById('errorMessage');

// Check backend connection on page load
async function checkBackendConnection() {
    try {
        const response = await fetch(`${API_BASE_URL}/health`);
        const data = await response.json();
        if (data.models_loaded) {
            console.log('[OK] Backend connected and models loaded');
        } else {
            console.warn('[WARNING] Backend connected but models not loaded');
            showWarning('Backend server is running but models are not trained. Please train models first.');
        }
    } catch (error) {
        console.warn('[WARNING] Cannot connect to backend:', error);
        // Don't show error on page load, just log it
    }
}

// Show warning message
function showWarning(message) {
    errorMessageElement.textContent = message;
    errorSection.style.display = 'block';
    setTimeout(() => {
        errorSection.style.display = 'none';
    }, 5000);
}

// Check connection when page loads
window.addEventListener('DOMContentLoaded', checkBackendConnection);

// Form validation - enable/disable submit button
function validateForm() {
    const requiredFields = form.querySelectorAll('[required]');
    let allFilled = true;
    let hasErrors = false;

    requiredFields.forEach(field => {
        const value = field.value.trim();
        if (!value) {
            allFilled = false;
        }
        
        // Validate numeric fields
        if (field.type === 'number' && value) {
            const numValue = parseFloat(value);
            if (isNaN(numValue) || numValue <= 0) {
                hasErrors = true;
                field.style.borderColor = '#ef4444';
            } else {
                field.style.borderColor = '';
            }
        } else if (field.type === 'number') {
            field.style.borderColor = '';
        }
    });

    // Validate gender selection
    const genderField = document.getElementById('gender');
    if (genderField && !genderField.value) {
        allFilled = false;
    }

    predictBtn.disabled = !allFilled || hasErrors;
}

// Add event listeners to all form fields
form.querySelectorAll('input, select').forEach(field => {
    field.addEventListener('input', validateForm);
    field.addEventListener('change', validateForm);
    field.addEventListener('blur', validateForm);
});

// Initial validation
validateForm();

// Form submission
form.addEventListener('submit', async (e) => {
    e.preventDefault();
    
    // Hide previous results/errors
    resultsSection.style.display = 'none';
    errorSection.style.display = 'none';
    loadingSection.style.display = 'block';
    predictBtn.disabled = true;
    
    // Collect and validate form data
    const formData = {
        patient_id: document.getElementById('patient_id').value.trim(),
        age: parseFloat(document.getElementById('age').value),
        gender: document.getElementById('gender').value,
        height: parseFloat(document.getElementById('height').value),
        weight: parseFloat(document.getElementById('weight').value),
        bmi: parseFloat(document.getElementById('bmi').value),
        heart_rate: parseFloat(document.getElementById('heart_rate').value),
        respiratory_rate: parseFloat(document.getElementById('respiratory_rate').value),
        spo2: parseFloat(document.getElementById('spo2').value),
        systolic_bp: parseFloat(document.getElementById('systolic_bp').value),
        diastolic_bp: parseFloat(document.getElementById('diastolic_bp').value),
        map: parseFloat(document.getElementById('map').value),
        pulse_pressure: parseFloat(document.getElementById('pulse_pressure').value),
        body_temperature: parseFloat(document.getElementById('body_temperature').value)
    };
    
    // Validate all fields are numbers
    for (const [key, value] of Object.entries(formData)) {
        if (key !== 'patient_id' && key !== 'gender') {
            if (isNaN(value)) {
                loadingSection.style.display = 'none';
                errorMessageElement.textContent = `Invalid value for ${key.replace('_', ' ')}. Please enter a valid number.`;
                errorSection.style.display = 'block';
                predictBtn.disabled = false;
                validateForm();
                return;
            }
            // Special validation for body temperature (can be below 0 in some contexts, but we'll allow 35-40)
            if (key === 'body_temperature') {
                if (value < 35.0 || value > 40.0) {
                    loadingSection.style.display = 'none';
                    errorMessageElement.textContent = `Body temperature must be between 35.0°C and 40.0°C.`;
                    errorSection.style.display = 'block';
                    predictBtn.disabled = false;
                    validateForm();
                    return;
                }
            } else if (value <= 0) {
                loadingSection.style.display = 'none';
                errorMessageElement.textContent = `Invalid value for ${key.replace('_', ' ')}. Please enter a valid positive number.`;
                errorSection.style.display = 'block';
                predictBtn.disabled = false;
                validateForm();
                return;
            }
        }
    }
    
    try {
        // Send prediction request
        const response = await fetch(`${API_BASE_URL}/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(formData)
        });
        
        const data = await response.json();
        
        loadingSection.style.display = 'none';
        predictBtn.disabled = false;
        
        if (!response.ok) {
            // Handle error response
            const errorMsg = data.error || `Prediction failed with status ${response.status}`;
            throw new Error(errorMsg);
        }
        
        // Display results
        if (data.predicted_recovery_time) {
            recoveryTimeElement.textContent = data.predicted_recovery_time;
            resultsSection.style.display = 'block';
            
            // Display risk prediction
            const riskCard = document.getElementById('riskCard');
            const riskCategory = document.getElementById('riskCategory');
            const riskConfidence = document.getElementById('riskConfidence');
            const riskIcon = document.getElementById('riskIcon');
            
            // Always show risk card
            const riskInfo = document.getElementById('riskInfo');
            
            // Check if risk prediction is available
            if (data.risk_category) {
                // Risk prediction available - display it
                riskCard.style.display = 'flex';
                riskInfo.style.display = 'none';
                
                riskCategory.textContent = data.risk_category;
                
                if (data.risk_confidence !== undefined && data.risk_confidence !== null) {
                    riskConfidence.textContent = `Confidence: ${data.risk_confidence}%`;
                } else {
                    riskConfidence.textContent = '';
                }
                
                // Update styling based on risk level
                riskCard.className = 'result-card risk-card';
                riskCard.classList.remove('low-risk', 'high-risk');
                
                if (data.risk_category === 'Low Risk') {
                    riskCard.classList.add('low-risk');
                    riskIcon.textContent = '✅';
                } else if (data.risk_category === 'High Risk') {
                    riskCard.classList.add('high-risk');
                    riskIcon.textContent = '⚠️';
                } else {
                    riskIcon.textContent = '❓';
                }
                
                console.log('[OK] Risk prediction displayed:', data.risk_category, data.risk_confidence + '%');
            } else {
                // Risk model not available - show informative message
                riskCard.style.display = 'flex';
                riskInfo.style.display = 'block';
                
                riskCard.className = 'result-card risk-card';
                riskCard.classList.remove('low-risk', 'high-risk');
                riskCategory.textContent = 'Risk Assessment Not Available';
                
                if (data.risk_error) {
                    riskConfidence.textContent = `Error: ${data.risk_error}`;
                } else if (data.risk_available === false) {
                    riskConfidence.textContent = 'Risk model not trained';
                } else {
                    riskConfidence.textContent = 'Risk prediction model not loaded';
                }
                riskIcon.textContent = 'ℹ️';
                console.log('[WARNING] Risk prediction not available:', data);
            }
            
            // Scroll to results
            resultsSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        } else {
            throw new Error('Invalid response from server');
        }
        
    } catch (error) {
        loadingSection.style.display = 'none';
        predictBtn.disabled = false;
        
        // Provide more helpful error messages
        let errorMsg = 'An error occurred while making the prediction.';
        
        if (error.message.includes('Failed to fetch') || 
            error.message.includes('NetworkError') ||
            error.name === 'TypeError') {
            errorMsg = 'Cannot connect to the backend server.\n\n' +
                      'Please make sure:\n' +
                      '1. The backend server is running (run: cd backend && python app.py)\n' +
                      '2. The server is running on http://localhost:5000\n' +
                      '3. Models have been trained (run: cd backend && python train_models.py)';
        } else {
            errorMsg = error.message || errorMsg;
        }
        
        // Handle multi-line error messages
        errorMessageElement.innerHTML = errorMsg.replace(/\n/g, '<br>');
        errorSection.style.display = 'block';
        
        // Scroll to error
        errorSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        
        console.error('Prediction error:', error);
        validateForm();
    }
});

// Reset form
resetBtn.addEventListener('click', () => {
    form.reset();
    resultsSection.style.display = 'none';
    errorSection.style.display = 'none';
    
    // Reset field borders
    form.querySelectorAll('input').forEach(field => {
        field.style.borderColor = '';
    });
    
    validateForm();
    
    // Scroll to top
    window.scrollTo({ top: 0, behavior: 'smooth' });
});

// Auto-calculate BMI when height and weight are entered
const heightField = document.getElementById('height');
const weightField = document.getElementById('weight');
const bmiField = document.getElementById('bmi');

function calculateBMI() {
    const height = parseFloat(heightField.value);
    const weight = parseFloat(weightField.value);
    
    if (height > 0 && weight > 0) {
        const heightM = height / 100; // Convert cm to m
        const bmi = weight / (heightM * heightM);
        bmiField.value = bmi.toFixed(1);
        validateForm();
    }
}

if (heightField && weightField && bmiField) {
    heightField.addEventListener('input', calculateBMI);
    weightField.addEventListener('input', calculateBMI);
}

// Auto-calculate MAP when systolic and diastolic BP are entered
const systolicBPField = document.getElementById('systolic_bp');
const diastolicBPField = document.getElementById('diastolic_bp');
const mapField = document.getElementById('map');

function calculateMAP() {
    const systolic = parseFloat(systolicBPField.value);
    const diastolic = parseFloat(diastolicBPField.value);
    
    if (systolic > 0 && diastolic > 0 && systolic >= diastolic) {
        const map = (2 * diastolic + systolic) / 3;
        mapField.value = map.toFixed(1);
        validateForm();
    }
}

if (systolicBPField && diastolicBPField && mapField) {
    systolicBPField.addEventListener('input', calculateMAP);
    diastolicBPField.addEventListener('input', calculateMAP);
}

// Auto-calculate Pulse Pressure
const pulsePressureField = document.getElementById('pulse_pressure');

function calculatePulsePressure() {
    const systolic = parseFloat(systolicBPField.value);
    const diastolic = parseFloat(diastolicBPField.value);
    
    if (systolic > 0 && diastolic > 0 && systolic >= diastolic) {
        const pulsePressure = systolic - diastolic;
        pulsePressureField.value = pulsePressure.toFixed(0);
        validateForm();
    }
}

if (systolicBPField && diastolicBPField && pulsePressureField) {
    systolicBPField.addEventListener('input', calculatePulsePressure);
    diastolicBPField.addEventListener('input', calculatePulsePressure);
}
