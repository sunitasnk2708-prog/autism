import joblib
import numpy as np

try:
    clf = joblib.load("autism_model.pkl")
    print(f"Model loaded: autism_model.pkl")
    print(f"Expected features: {clf.n_features_in_}")
    print(f"Classes: {clf.classes_}")
except Exception as e:
    print(f"Error loading model: {e}")
