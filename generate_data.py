import pandas as pd
import numpy as np

np.random.seed(42)

crops_info = {
    'rice': {'N': (60, 100), 'P': (35, 60), 'K': (35, 45), 'temperature': (20, 30), 'humidity': (80, 85), 'ph': (5.0, 7.5), 'rainfall': (150, 300)},
    'maize': {'N': (60, 100), 'P': (35, 60), 'K': (15, 25), 'temperature': (18, 27), 'humidity': (55, 75), 'ph': (5.5, 7.5), 'rainfall': (60, 110)},
    'chickpea': {'N': (20, 60), 'P': (55, 80), 'K': (75, 85), 'temperature': (17, 21), 'humidity': (14, 20), 'ph': (5.5, 8.5), 'rainfall': (65, 95)},
    'kidneybeans': {'N': (0, 40), 'P': (55, 80), 'K': (15, 25), 'temperature': (15, 25), 'humidity': (18, 25), 'ph': (5.5, 6.0), 'rainfall': (60, 150)},
    'pigeonpeas': {'N': (0, 40), 'P': (55, 80), 'K': (15, 25), 'temperature': (18, 37), 'humidity': (30, 70), 'ph': (4.5, 7.5), 'rainfall': (90, 200)},
    'mothbeans': {'N': (0, 40), 'P': (35, 60), 'K': (15, 25), 'temperature': (24, 32), 'humidity': (40, 65), 'ph': (3.5, 10.0), 'rainfall': (30, 75)},
    'mungbean': {'N': (0, 40), 'P': (35, 60), 'K': (15, 25), 'temperature': (27, 30), 'humidity': (80, 90), 'ph': (6.2, 7.2), 'rainfall': (36, 60)},
    'blackgram': {'N': (20, 60), 'P': (55, 80), 'K': (15, 25), 'temperature': (25, 35), 'humidity': (60, 70), 'ph': (6.5, 7.8), 'rainfall': (60, 75)},
    'lentil': {'N': (0, 40), 'P': (55, 80), 'K': (15, 25), 'temperature': (18, 30), 'humidity': (60, 70), 'ph': (5.9, 7.8), 'rainfall': (35, 55)},
    'pomegranate': {'N': (0, 40), 'P': (5, 30), 'K': (35, 45), 'temperature': (18, 24), 'humidity': (85, 95), 'ph': (5.5, 7.5), 'rainfall': (100, 115)},
    'banana': {'N': (80, 120), 'P': (70, 95), 'K': (45, 55), 'temperature': (25, 30), 'humidity': (75, 85), 'ph': (5.5, 6.5), 'rainfall': (90, 120)},
    'mango': {'N': (0, 40), 'P': (15, 40), 'K': (25, 35), 'temperature': (27, 36), 'humidity': (45, 55), 'ph': (4.5, 7.0), 'rainfall': (90, 100)},
    'grapes': {'N': (0, 40), 'P': (115, 145), 'K': (195, 205), 'temperature': (8, 42), 'humidity': (80, 84), 'ph': (5.5, 6.5), 'rainfall': (65, 75)},
    'watermelon': {'N': (80, 120), 'P': (5, 30), 'K': (45, 55), 'temperature': (24, 27), 'humidity': (80, 90), 'ph': (6.0, 6.8), 'rainfall': (40, 60)},
    'muskmelon': {'N': (80, 120), 'P': (5, 30), 'K': (45, 55), 'temperature': (27, 30), 'humidity': (90, 95), 'ph': (6.0, 6.7), 'rainfall': (20, 30)},
    'apple': {'N': (0, 40), 'P': (115, 145), 'K': (195, 205), 'temperature': (21, 24), 'humidity': (90, 95), 'ph': (5.5, 6.5), 'rainfall': (100, 125)},
    'orange': {'N': (0, 40), 'P': (5, 30), 'K': (5, 15), 'temperature': (10, 35), 'humidity': (90, 95), 'ph': (6.0, 7.5), 'rainfall': (100, 120)},
    'papaya': {'N': (30, 70), 'P': (40, 70), 'K': (45, 55), 'temperature': (23, 44), 'humidity': (90, 95), 'ph': (6.5, 7.0), 'rainfall': (40, 250)},
    'coconut': {'N': (0, 40), 'P': (5, 30), 'K': (25, 35), 'temperature': (25, 29), 'humidity': (90, 100), 'ph': (5.0, 6.5), 'rainfall': (130, 225)},
    'cotton': {'N': (100, 140), 'P': (35, 60), 'K': (15, 25), 'temperature': (22, 26), 'humidity': (75, 85), 'ph': (5.5, 7.5), 'rainfall': (60, 100)},
    'jute': {'N': (60, 100), 'P': (35, 60), 'K': (35, 45), 'temperature': (23, 27), 'humidity': (70, 90), 'ph': (6.0, 7.5), 'rainfall': (150, 200)},
    'coffee': {'N': (80, 120), 'P': (15, 40), 'K': (25, 35), 'temperature': (23, 28), 'humidity': (50, 70), 'ph': (6.0, 7.5), 'rainfall': (115, 200)}
}

data = []
samples_per_crop = 1000

for crop, params in crops_info.items():
    for _ in range(samples_per_crop):
        row = {
            'N': np.random.uniform(params['N'][0], params['N'][1]),
            'P': np.random.uniform(params['P'][0], params['P'][1]),
            'K': np.random.uniform(params['K'][0], params['K'][1]),
            'temperature': np.random.uniform(params['temperature'][0], params['temperature'][1]),
            'humidity': np.random.uniform(params['humidity'][0], params['humidity'][1]),
            'ph': np.random.uniform(params['ph'][0], params['ph'][1]),
            'rainfall': np.random.uniform(params['rainfall'][0], params['rainfall'][1]),
            'label': crop
        }
        data.append(row)

df = pd.DataFrame(data)

# Add some noise to make it realistic
for col in ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']:
    noise = np.random.normal(0, df[col].std() * 0.05, len(df))
    df[col] = df[col] + noise

# Rounding to 2 decimal places
df = df.round(2)

df.to_csv('crop_recommendation.csv', index=False)
print("Synthetic dataset generated and saved to crop_recommendation.csv")

import json
bounds = {}
for col in ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']:
    bounds[col] = {'min': float(df[col].min()), 'max': float(df[col].max())}

with open('min_max_bounds.json', 'w') as f:
    json.dump(bounds, f)
print("Min and max bounds saved to min_max_bounds.json")
