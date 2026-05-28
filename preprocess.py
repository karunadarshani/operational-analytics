import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

def load_and_preprocess(filepath):
    # ---- Step 1: Load data ----
    df = pd.read_csv(filepath)
    print("Original shape:", df.shape)
    print("\nMissing values:\n", df.isnull().sum())

    # ---- Step 2: Handle missing values ----
    # For numerical columns: fill missing with median
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        df[col].fillna(df[col].median(), inplace=True)

    # For categorical columns: fill missing with mode (most common value)
    cat_cols = df.select_dtypes(include=["object"]).columns
    for col in cat_cols:
        df[col].fillna(df[col].mode()[0], inplace=True)

    # ---- Step 3: Encode categorical columns ----
    # Label Encoding: converts text categories to numbers
    # "assembly"→0, "packaging"→1, "quality_check"→2, "maintenance"→3
    le = LabelEncoder()
    df["job_type_encoded"] = le.fit_transform(df["job_type"])
    df["machine_id_encoded"] = le.fit_transform(df["machine_id"])

    # ---- Step 4: Feature Engineering ----
    # Create NEW features from existing ones
    # These capture relationships the raw columns miss

    # Efficiency ratio: how much output per unit of processing time
    df["efficiency_ratio"] = df["output_units"] / (df["processing_time_min"] + 1)

    # Error rate: errors relative to output
    df["error_rate"] = df["error_count"] / (df["output_units"] + 1)

    # Is it a peak hour? (shift work: 8-16 is day shift)
    df["is_peak_hour"] = ((df["start_hour"] >= 8) & (df["start_hour"] <= 16)).astype(int)

    # Workload pressure: queue × processing time
    df["workload_pressure"] = df["queue_length"] * df["processing_time_min"]

    print("\nAfter feature engineering, shape:", df.shape)
    print("New features: efficiency_ratio, error_rate, is_peak_hour, workload_pressure")

    # ---- Step 5: Select features for ML ----
    # Only use numerical features (ML models need numbers)
    feature_cols = [
        "processing_time_min", "queue_length", "error_count",
        "operator_experience_yrs", "output_units",
        "efficiency_ratio", "error_rate", "workload_pressure"
    ]

    X = df[feature_cols].copy()

    # ---- Step 6: Feature Scaling (StandardScaler) ----
    # Makes all features have mean=0 and std=1
    # Important! K-Means uses distances, so scale matters
    # Without scaling: processing_time (range 5-400) would dominate queue_length (range 0-20)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=feature_cols)

    print("\nScaled features (first 3 rows):")
    print(X_scaled.head(3))

    return df, X_scaled, scaler, feature_cols

# Test it
if __name__ == "__main__":
    df, X_scaled, scaler, features = load_and_preprocess("data/sample_operations.csv")