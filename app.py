from flask import Flask, request, render_template, jsonify
import pickle
import numpy as np
import os
import json
import pandas as pd

app = Flask(__name__)

# Load the model and scaler
MODEL_PATH = 'model.pkl'
SCALER_PATH = 'scaler.pkl'

# Initialize as None, will try loading later if not found immediately
rf_model = None
scaler = None

if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
    rf_model = pickle.load(open(MODEL_PATH, 'rb'))
    scaler = pickle.load(open(SCALER_PATH, 'rb'))

@app.route('/')
def home():
    bounds = {}
    if os.path.exists('min_max_bounds.json'):
        with open('min_max_bounds.json', 'r') as f:
            bounds = json.load(f)
    return render_template('home.html', bounds=bounds)

@app.route('/recommend')
def recommend():
    bounds = {}
    if os.path.exists('min_max_bounds.json'):
        with open('min_max_bounds.json', 'r') as f:
            bounds = json.load(f)
    return render_template('index.html', bounds=bounds)

from flask import jsonify

@app.route('/api/predict', methods=['POST'])
def api_predict():
    if rf_model is None or scaler is None:
        return jsonify({'error': True, 'message': 'Model not trained yet!'})
    
    try:
        data = request.json
        N = float(data['N'])
        P = float(data['P'])
        K = float(data['K'])
        temperature = float(data['temperature'])
        humidity = float(data['humidity'])
        ph = float(data['ph'])
        rainfall = float(data['rainfall'])

        input_data = pd.DataFrame([[N, P, K, temperature, humidity, ph, rainfall]], 
                                  columns=['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall'])
        prediction = rf_model.predict(input_data)[0]
        recommended_crop = prediction.capitalize()

        return jsonify({
            'error': False, 
            'prediction': recommended_crop,
            'inputs': {'N': N, 'P': P, 'K': K, 'Temp': temperature, 'Hum': humidity, 'pH': ph, 'Rain': rainfall}
        })

    except Exception as e:
        return jsonify({'error': True, 'message': str(e)})

@app.route('/predict', methods=['POST'])
def predict():
    if rf_model is None or scaler is None:
        return render_template('result.html', prediction="Model not trained yet! Please run training script.", error=True)
    
    try:
        # Get values from the form
        N = float(request.form['N'])
        P = float(request.form['P'])
        K = float(request.form['K'])
        temperature = float(request.form['temperature'])
        humidity = float(request.form['humidity'])
        ph = float(request.form['ph'])
        rainfall = float(request.form['rainfall'])

        # Prepare input for prediction
        input_data = pd.DataFrame([[N, P, K, temperature, humidity, ph, rainfall]], 
                                  columns=['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall'])
        
        # Predict using Random Forest
        # No scaling needed for tree-based models like Random Forest but if we used others, we would use scaler.
        # However, to be safe and since we saved the scaler, let's just feed the unscaled input if we saved RF directly to handle raw data, 
        # Wait, in train_model.py, RF was trained on X_train (unscaled). So we don't need the scaler for RF.
        prediction = rf_model.predict(input_data)[0]

        # Formatting output
        recommended_crop = prediction.capitalize()

        return render_template('result.html', prediction=recommended_crop, error=False,
                               inputs={'N': N, 'P': P, 'K': K, 'Temp': temperature, 'Hum': humidity, 'pH': ph, 'Rain': rainfall})

    except Exception as e:
        return render_template('result.html', prediction=f"Error processing input: {str(e)}", error=True)

if __name__ == "__main__":
    app.run(debug=True, port=5000)
