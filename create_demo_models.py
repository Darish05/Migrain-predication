#!/usr/bin/env python3
"""
Create quick demo models for immediate testing.
These are simple models trained on limited data for fast startup.
"""

import pickle
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# Define features (must match migraine_models_enhanced.py)
NUMERIC_FEATURES = [
    "age", "sleep_hours", "stress_level", "hydration", "exercise",
    "screen_time", "caffeine_intake", "alcohol_intake", "humidity",
    "weather_pressure", "temperature_change"
]
BINARY_FEATURES = [
    "gender", "sleep_quality", "weather_changes", "menstrual_cycle",
    "dehydration", "bright_light", "loud_noises", "strong_smells",
    "missed_meals", "specific_foods", "physical_activity", "neck_pain"
]

def create_demo_models():
    print("Creating demo models for quick testing...")
    
    # Load real data
    df = pd.read_csv("data/raw/migraine_dataset.csv")
    
    # Select first 300 samples for quick training
    df = df.head(300)
    
    # Prepare features and targets
    X = df[[f for f in NUMERIC_FEATURES + BINARY_FEATURES if f in df.columns]]
    y_clf = df["migraine_occurrence"].astype(int)
    y_reg = df["migraine_severity"].clip(0, 10)
    
    # Handle missing values
    X = X.fillna(X.median())
    
    # Build preprocessor
    numeric_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    binary_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent'))
    ])
    
    preprocessor = ColumnTransformer([
        ('num', numeric_pipeline, NUMERIC_FEATURES),
        ('bin', binary_pipeline, BINARY_FEATURES)
    ])
    
    # Train simple models
    print("Training classification model...")
    clf = Pipeline([
        ('preprocessor', preprocessor),
        ('model', RandomForestClassifier(n_estimators=50, max_depth=8, random_state=42, n_jobs=-1))
    ])
    clf.fit(X, y_clf)
    
    print("Training regression model...")
    reg = Pipeline([
        ('preprocessor', preprocessor),
        ('model', RandomForestRegressor(n_estimators=50, max_depth=8, random_state=42, n_jobs=-1))
    ])
    reg.fit(X, y_reg)
    
    # Save models
    Path("models").mkdir(exist_ok=True)
    
    with open("models/classification_model_top1.pkl", "wb") as f:
        pickle.dump(clf, f)
    print("✓ Saved classification model")
    
    with open("models/regression_model_top1.pkl", "wb") as f:
        pickle.dump(reg, f)
    print("✓ Saved regression model")
    
    # Save feature names
    feature_names = NUMERIC_FEATURES + BINARY_FEATURES
    with open("models/feature_names.pkl", "wb") as f:
        pickle.dump(feature_names, f)
    print("✓ Saved feature names")
    
    print("\n✓ Demo models created successfully!")
    print("The app will now load instantly without training delay.")

if __name__ == "__main__":
    create_demo_models()
