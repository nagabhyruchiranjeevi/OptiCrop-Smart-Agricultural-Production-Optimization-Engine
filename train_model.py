import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score
import pickle

print("Loading dataset...")
df = pd.read_csv('crop_recommendation.csv')

X = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
y = df['label']

# Data Splitting
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature scaling (important for KNN and Logistic Regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

from sklearn.model_selection import GridSearchCV

# Model definitions
models = {
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42)
}

best_model = None
best_accuracy = 0
best_model_name = ""

print("\nEvaluating Models:")
for name, model in models.items():
    if name == "Random Forest":
        # Hyperparameter tuning for Random Forest to get more accuracy
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [None, 10, 20],
            'min_samples_split': [2, 5]
        }
        grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=3, n_jobs=-1, scoring='accuracy')
        grid_search.fit(X_train, y_train)
        model = grid_search.best_estimator_
        y_pred = model.predict(X_test)
        print(f"Random Forest Best Params: {grid_search.best_params_}")
    elif name in ["K-Nearest Neighbors", "Logistic Regression"]:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
    acc = accuracy_score(y_test, y_pred)
    print(f"{name} Accuracy: {acc * 100:.2f}%")
    models[name] = model
    
    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model
        best_model_name = name

# K-Means clustering (unsupervised, just to demonstrate)
kmeans = KMeans(n_clusters=len(df['label'].unique()), random_state=42, n_init=10)
kmeans.fit(X_train_scaled)
print(f"K-Means Clustering: Model trained (inertia: {kmeans.inertia_:.2f})")

print(f"\nBest Model: {best_model_name} with Accuracy {best_accuracy * 100:.2f}%")

# We will export the Random Forest model and the scaler since it's robust
rf_model = models["Random Forest"]

print("\nSaving the Random Forest model and scaler to disk...")
with open('model.pkl', 'wb') as f:
    pickle.dump(rf_model, f)
    
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("Models saved successfully!")
