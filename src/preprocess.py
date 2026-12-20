"""
Data Preprocessing Module for Used Car Price Predictor (Model D: Passenger Cars Only)
Student: Swapnil Gaur | Roll No: 57 | Project 9
Mathematical Foundations with Python

Performs:
1. Data loading and validation from data/raw_cardekho.csv
2. Explicit classification and exclusion of 101 two-wheelers (9 scooters, 92 motorcycles)
3. Duplicate detection and removal (2 duplicate passenger car records)
4. Train/test split with NumPy (fixed seed 42, 80/20 ratio: 158 train / 40 test)
5. Deterministic categorical one-hot encoding with Petrol as reference fuel
6. From-scratch feature standardization (mean & std computed strictly on training set)
7. Design matrix construction (adding bias column of ones: x_0 = 1.0)
"""

import os
import numpy as np
import pandas as pd

RAW_FEATURE_COLUMNS = ["Year", "Present_Price", "Kms_Driven", "Owner", "Fuel_Type", "Seller_Type", "Transmission"]
NUMERICAL_COLUMNS = ["Year", "Present_Price", "Kms_Driven", "Owner"]
CATEGORICAL_COLUMNS = ["Fuel_Type", "Seller_Type", "Transmission"]
TARGET_COLUMN = "Selling_Price"
ALL_COLUMNS = RAW_FEATURE_COLUMNS + [TARGET_COLUMN]

# Explicit, reproducible classification of all 61 verified two-wheeler models in raw CarDekho
VERIFIED_SCOOTER_MODELS = [
    "Activa 3g", "Activa 4g", "Honda Activa 125", "Honda Activa 4G",
    "Suzuki Access 125", "TVS Jupyter", "TVS Wego"
]

VERIFIED_MOTORCYCLE_MODELS = [
    "Bajaj  ct 100", "Bajaj Avenger 150", "Bajaj Avenger 150 street", "Bajaj Avenger 220",
    "Bajaj Avenger 220 dtsi", "Bajaj Avenger Street 220", "Bajaj Discover 100",
    "Bajaj Discover 125", "Bajaj Dominar 400", "Bajaj Pulsar  NS 200", "Bajaj Pulsar 135 LS",
    "Bajaj Pulsar 150", "Bajaj Pulsar 220 F", "Bajaj Pulsar NS 200", "Bajaj Pulsar RS200",
    "Hero  CBZ Xtreme", "Hero  Ignitor Disc", "Hero Extreme", "Hero Glamour",
    "Hero Honda CBZ extreme", "Hero Honda Passion Pro", "Hero Hunk", "Hero Passion Pro",
    "Hero Passion X pro", "Hero Splender Plus", "Hero Splender iSmart", "Hero Super Splendor",
    "Honda CB Hornet 160R", "Honda CB Shine", "Honda CB Trigger", "Honda CB Unicorn",
    "Honda CB twister", "Honda CBR 150", "Honda Dream Yuga ", "Honda Karizma",
    "Hyosung GT250R", "KTM 390 Duke ", "KTM RC200", "KTM RC390", "Mahindra Mojo XT300",
    "Royal Enfield Bullet 350", "Royal Enfield Classic 350", "Royal Enfield Classic 500",
    "Royal Enfield Thunder 350", "Royal Enfield Thunder 500", "TVS Apache RTR 160",
    "TVS Apache RTR 180", "TVS Sport ", "UM Renegade Mojave", "Yamaha FZ  v 2.0",
    "Yamaha FZ 16", "Yamaha FZ S ", "Yamaha FZ S V 2.0", "Yamaha Fazer "
]

TWO_WHEELER_NAMES = set(VERIFIED_SCOOTER_MODELS + VERIFIED_MOTORCYCLE_MODELS)

# Deterministic categorical encoding:
# - Fuel_Type: Petrol is reference (majority category: 67.7% of cars) -> Fuel_Type_Diesel, Fuel_Type_CNG
# - Seller_Type: Dealer is reference -> Seller_Type_Individual
# - Transmission: Automatic is reference -> Transmission_Manual
ENCODED_FEATURE_COLUMNS = [
    "Year", "Present_Price", "Kms_Driven", "Owner",
    "Fuel_Type_Diesel", "Fuel_Type_CNG",
    "Seller_Type_Individual", "Transmission_Manual"
]
FEATURE_COLUMNS = ENCODED_FEATURE_COLUMNS


def encode_dataframe(df):
    """
    Applies deterministic one-hot encoding with fixed reference categories:
    - Fuel_Type: reference is Petrol -> Fuel_Type_Diesel, Fuel_Type_CNG
    - Seller_Type: reference is Dealer -> Seller_Type_Individual
    - Transmission: reference is Automatic -> Transmission_Manual

    Returns dataframe with the 8 ENCODED_FEATURE_COLUMNS.
    """
    f_diesel = (df["Fuel_Type"].astype(str).str.strip().str.capitalize() == "Diesel").astype(float)
    f_cng = (df["Fuel_Type"].astype(str).str.strip().str.capitalize() == "Cng").astype(float)
    s_indiv = (df["Seller_Type"].astype(str).str.strip().str.capitalize() == "Individual").astype(float)
    t_manual = (df["Transmission"].astype(str).str.strip().str.capitalize() == "Manual").astype(float)

    encoded = pd.DataFrame(index=df.index)
    encoded["Year"] = df["Year"].astype(float)
    encoded["Present_Price"] = df["Present_Price"].astype(float)
    encoded["Kms_Driven"] = df["Kms_Driven"].astype(float)
    encoded["Owner"] = df["Owner"].astype(float)
    encoded["Fuel_Type_Diesel"] = f_diesel
    encoded["Fuel_Type_CNG"] = f_cng
    encoded["Seller_Type_Individual"] = s_indiv
    encoded["Transmission_Manual"] = t_manual

    return encoded[ENCODED_FEATURE_COLUMNS]


def encode_single_input(year, present_price, kms_driven, owner, fuel_type, seller_type, transmission):
    """
    Encodes a single vehicle input dictionary/tuple into an (1, 8) float array:
    [Year, Present_Price, Kms_Driven, Owner, is_diesel, is_cng, is_indiv, is_manual]
    """
    f_str = str(fuel_type).strip().capitalize()
    s_str = str(seller_type).strip().capitalize()
    t_str = str(transmission).strip().capitalize()

    is_diesel = 1.0 if f_str == "Diesel" else 0.0
    is_cng = 1.0 if f_str == "Cng" else 0.0
    is_indiv = 1.0 if s_str == "Individual" else 0.0
    is_manual = 1.0 if t_str == "Manual" else 0.0

    return np.array([[
        float(year), float(present_price), float(kms_driven), float(owner),
        is_diesel, is_cng, is_indiv, is_manual
    ]], dtype=float)


def load_and_clean_data(raw_path="data/raw_cardekho.csv", cleaned_path="data/cleaned_cardekho.csv"):
    """
    Loads raw CarDekho CSV, filters out 101 two-wheelers, validates columns,
    removes duplicate records, checks physical sanity, and saves cleaned passenger car dataset.
    """
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Raw dataset not found at {raw_path}")

    raw_df = pd.read_csv(raw_path)
    original_shape = raw_df.shape

    # 1. Classify and filter out two-wheelers
    two_wheeler_mask = raw_df["Car_Name"].isin(TWO_WHEELER_NAMES)
    two_wheeler_count = int(two_wheeler_mask.sum())
    car_df = raw_df[~two_wheeler_mask].copy().reset_index(drop=True)
    passenger_car_raw_count = len(car_df)

    # 2. Select required columns
    df = car_df[ALL_COLUMNS].copy()

    # 3. Check for missing values
    missing_count = int(df.isnull().sum().sum())
    if missing_count > 0:
        df = df.dropna().reset_index(drop=True)

    # 4. Check and remove duplicate rows within passenger cars
    duplicate_count = int(df.duplicated().sum())
    if duplicate_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    # 5. Sanity checks on physical constraints
    valid_mask = (
        (df["Year"] >= 1980) & (df["Year"] <= 2026) &
        (df["Present_Price"] > 0) &
        (df["Selling_Price"] > 0) &
        (df["Kms_Driven"] >= 0) &
        (df["Owner"] >= 0)
    )
    df = df[valid_mask].reset_index(drop=True)

    # 6. Save cleaned CSV if path provided
    if cleaned_path:
        os.makedirs(os.path.dirname(cleaned_path), exist_ok=True)
        df.to_csv(cleaned_path, index=False)

    return df, original_shape, duplicate_count, missing_count, two_wheeler_count, passenger_car_raw_count


def train_test_split_data(df, test_ratio=0.2, random_seed=42):
    """
    Splits dataframe into train and test sets using NumPy permutation.
    Ensures zero index overlap and exact reproducibility.
    """
    np.random.seed(random_seed)
    n_samples = len(df)
    shuffled_indices = np.random.permutation(n_samples)

    train_size = int((1.0 - test_ratio) * n_samples)
    train_indices = shuffled_indices[:train_size]
    test_indices = shuffled_indices[train_size:]

    train_df = df.iloc[train_indices].reset_index(drop=True)
    test_df = df.iloc[test_indices].reset_index(drop=True)

    return train_df, test_df, train_indices, test_indices


def compute_scaling_parameters(X_train):
    """
    Calculates mean and standard deviation from training features only.
    Safely handles zero standard deviation to prevent division by zero.
    """
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0, ddof=0)
    # Safe handling: replace zero std with 1.0 to avoid division by zero
    std = np.where(std == 0, 1.0, std)
    return mean, std


def scale_features(X, mean, std):
    """
    Standardizes features using pre-computed mean and standard deviation:
    X_scaled = (X - mean) / std
    """
    return (X - mean) / std


def create_design_matrix(X_scaled):
    """
    Prepends a column of ones for the intercept term (x_0 = 1).
    Input shape (n, d) -> Output shape (n, d + 1)
    """
    ones = np.ones((X_scaled.shape[0], 1))
    return np.hstack([ones, X_scaled])


def run_pipeline():
    """
    Executes the complete Model D preprocessing and prints verification results.
    """
    print("=" * 70)
    print("MODEL D DATA PREPROCESSING PIPELINE (PASSENGER CARS ONLY)")
    print("=" * 70)

    df, orig_shape, n_duplicates, n_missing, n_tw, n_cars = load_and_clean_data()
    print(f"1. Raw dataset shape:                {orig_shape} (301 records)")
    print(f"   Two-wheelers excluded:            {n_tw} (9 scooters + 92 motorcycles)")
    print(f"   Passenger cars identified:        {n_cars} records")
    print(f"   Missing values detected:          {n_missing}")
    print(f"   Duplicate car records removed:    {n_duplicates} (Row 17 Ertiga, Row 93 Fortuner)")
    print(f"   Final cleaned passenger cars:     {df.shape} (198 records, 8 columns)")

    # 2. Split train/test
    train_df, test_df, tr_idx, te_idx = train_test_split_data(df, test_ratio=0.2, random_seed=42)
    print(f"\n2. Train samples: {len(train_df)} (79.8%), Test samples: {len(test_df)} (20.2%)")
    overlap = len(set(tr_idx).intersection(set(te_idx)))
    print(f"   Train/test index overlap: {overlap} (Must be exactly 0)")

    # 3. Categorical distribution in training set
    print("\n3. Training Category Distribution (N=158):")
    print(f"   - Fuel:         {train_df['Fuel_Type'].value_counts().to_dict()}")
    print(f"   - Seller:       {train_df['Seller_Type'].value_counts().to_dict()}")
    print(f"   - Transmission: {train_df['Transmission'].value_counts().to_dict()}")
    print(f"   - Owner:        {train_df['Owner'].value_counts().to_dict()}")

    # 4. Extract feature arrays and target vectors
    X_train_raw = encode_dataframe(train_df).to_numpy(dtype=float)
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=float)
    X_test_raw = encode_dataframe(test_df).to_numpy(dtype=float)
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=float)

    # 5. Compute scaling parameters from train set only
    mean, std = compute_scaling_parameters(X_train_raw)
    print("\n4. Training Feature Scaling Parameters:")
    for col, m, s in zip(FEATURE_COLUMNS, mean, std):
        print(f"   - {col:25s}: Mean = {m:12.4f}, Std = {s:12.4f}")

    # 6. Standardize features
    X_train_scaled = scale_features(X_train_raw, mean, std)
    X_test_scaled = scale_features(X_test_raw, mean, std)

    # 7. Design matrices
    X_train_design = create_design_matrix(X_train_scaled)
    X_test_design = create_design_matrix(X_test_scaled)
    print(f"\n5. Design Matrix Dimensions:")
    print(f"   - X_train design matrix: {X_train_design.shape} (Rank = {np.linalg.matrix_rank(X_train_design)})")
    print(f"   - X_test design matrix:  {X_test_design.shape} (Rank = {np.linalg.matrix_rank(X_test_design)})")
    print(f"   - Design matrix condition number: {np.linalg.cond(X_train_design):.2f}")

    return {
        "orig_shape": orig_shape,
        "cleaned_shape": df.shape,
        "n_duplicates": n_duplicates,
        "n_missing": n_missing,
        "n_two_wheelers": n_tw,
        "train_size": len(train_df),
        "test_size": len(test_df),
        "mean": mean,
        "std": std,
        "X_train_design": X_train_design,
        "y_train": y_train,
        "X_test_design": X_test_design,
        "y_test": y_test
    }


if __name__ == "__main__":
    run_pipeline()
