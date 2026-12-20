"""
Linear Regression from Scratch using NumPy
Student: Swapnil Gaur | Roll No: 57 | Project 9
Mathematical Foundations with Python

Implements:
1. Normal Equation (Closed-form analytical solution)
2. Batch Gradient Descent (Iterative first-order optimization)
3. Prediction and evaluation metrics (MSE, R-squared)
4. Known mathematical verification
5. Training on the real CarDekho dataset
"""

import sys
import os

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from src.preprocess import (
    load_and_clean_data,
    train_test_split_data,
    compute_scaling_parameters,
    scale_features,
    create_design_matrix,
    encode_dataframe,
    FEATURE_COLUMNS,
    ENCODED_FEATURE_COLUMNS,
    TARGET_COLUMN
)


def normal_equation(X, y):
    """
    Computes analytical solution using the Normal Equation:
    theta = (X^T @ X)^(-1) @ X^T @ y

    Uses np.linalg.solve for numerical stability, with np.linalg.pinv fallback.
    """
    XT_X = X.T @ X
    XT_y = X.T @ y
    try:
        theta = np.linalg.solve(XT_X, XT_y)
    except np.linalg.LinAlgError:
        # Fallback to pseudo-inverse if XT_X is singular
        theta = np.linalg.pinv(X) @ y
    return theta


def gradient_descent(X, y, learning_rate=0.08, iterations=4000):
    """
    Trains linear regression using Batch Gradient Descent.

    Steps:
    1. Initialize theta with zeros.
    2. predictions = X @ theta
    3. errors = predictions - y
    4. loss = mean(errors^2)
    5. gradient = (2 / n) * X^T @ errors
    6. theta = theta - learning_rate * gradient
    7. Record loss history.
    """
    n_samples, n_features = X.shape
    theta = np.zeros(n_features)
    loss_history = []

    for _ in range(iterations):
        predictions = X @ theta
        errors = predictions - y
        loss = np.mean(errors ** 2)
        loss_history.append(loss)

        gradient = (2.0 / n_samples) * (X.T @ errors)
        theta = theta - learning_rate * gradient

    # Record final loss corresponding to final weights
    final_loss = np.mean((X @ theta - y) ** 2)
    loss_history.append(final_loss)

    return theta, loss_history


def predict(X, theta):
    """
    Computes predictions: y_pred = X @ theta
    """
    return X @ theta


def mse(y_true, y_pred):
    """
    Computes Mean Squared Error: MSE = (1/n) * sum((y_true - y_pred)^2)
    """
    return np.mean((y_true - y_pred) ** 2)


def r_squared(y_true, y_pred):
    """
    Computes Coefficient of Determination:
    R^2 = 1 - (SS_res / SS_tot)

    Safely handles constant target where SS_tot == 0.
    """
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0

    return 1.0 - (ss_res / ss_tot)


def verify_toy_example():
    """
    Verifies mathematical correctness on known line: y = 3 + 2x
    Points: x = [0, 1, 2, 3, 4], y = [3, 5, 7, 9, 11]
    """
    x = np.array([0, 1, 2, 3, 4], dtype=float)
    y = np.array([3, 5, 7, 9, 11], dtype=float)
    X = np.column_stack([np.ones(len(x)), x])

    # 1. Normal Equation verification
    theta_ne = normal_equation(X, y)
    assert np.isclose(theta_ne[0], 3.0, atol=1e-5), f"NE intercept {theta_ne[0]} != 3.0"
    assert np.isclose(theta_ne[1], 2.0, atol=1e-5), f"NE slope {theta_ne[1]} != 2.0"

    preds_ne = predict(X, theta_ne)
    mse_ne = mse(y, preds_ne)
    r2_ne = r_squared(y, preds_ne)
    assert np.isclose(mse_ne, 0.0, atol=1e-5), f"NE MSE {mse_ne} != 0.0"
    assert np.isclose(r2_ne, 1.0, atol=1e-5), f"NE R^2 {r2_ne} != 1.0"

    # 2. Gradient Descent verification (learning_rate=0.05, 3000 iterations for unscaled 1D)
    theta_gd, losses_gd = gradient_descent(X, y, learning_rate=0.05, iterations=3000)
    assert np.isclose(theta_gd[0], 3.0, atol=1e-2), f"GD intercept {theta_gd[0]} != 3.0"
    assert np.isclose(theta_gd[1], 2.0, atol=1e-2), f"GD slope {theta_gd[1]} != 2.0"

    preds_gd = predict(X, theta_gd)
    mse_gd = mse(y, preds_gd)
    r2_gd = r_squared(y, preds_gd)
    assert np.isclose(mse_gd, 0.0, atol=1e-3), f"GD MSE {mse_gd} != 0.0"
    assert np.isclose(r2_gd, 1.0, atol=1e-3), f"GD R^2 {r2_gd} != 1.0"

    return {
        "theta_ne": theta_ne,
        "mse_ne": mse_ne,
        "r2_ne": r2_ne,
        "theta_gd": theta_gd,
        "mse_gd": mse_gd,
        "r2_gd": r2_gd
    }


def train_models():
    """
    Trains Normal Equation and Gradient Descent on the CarDekho training split.
    """
    df, _, _, _ = load_and_clean_data()
    train_df, _, _, _ = train_test_split_data(df, test_ratio=0.2, random_seed=42)

    X_train_raw = encode_dataframe(train_df).to_numpy(dtype=float)
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=float)

    mean, std = compute_scaling_parameters(X_train_raw)
    X_train_scaled = scale_features(X_train_raw, mean, std)
    X_train_design = create_design_matrix(X_train_scaled)

    # 1. Normal Equation
    theta_ne = normal_equation(X_train_design, y_train)
    preds_ne = predict(X_train_design, theta_ne)
    train_mse_ne = mse(y_train, preds_ne)
    train_r2_ne = r_squared(y_train, preds_ne)

    # 2. Gradient Descent
    lr = 0.08
    iters = 4000
    theta_gd, losses_gd = gradient_descent(X_train_design, y_train, learning_rate=lr, iterations=iters)
    preds_gd = predict(X_train_design, theta_gd)
    train_mse_gd = mse(y_train, preds_gd)
    train_r2_gd = r_squared(y_train, preds_gd)

    initial_loss = losses_gd[0]
    final_loss = losses_gd[-1]
    loss_reduction_pct = ((initial_loss - final_loss) / initial_loss) * 100.0

    # Convergence check against Normal Equation
    max_weight_diff = np.max(np.abs(theta_ne - theta_gd))
    mse_diff = abs(train_mse_ne - train_mse_gd)
    tolerance = 1e-3
    is_converged = (max_weight_diff < tolerance) and (mse_diff < tolerance)

    return {
        "theta_ne": theta_ne,
        "train_mse_ne": train_mse_ne,
        "train_r2_ne": train_r2_ne,
        "theta_gd": theta_gd,
        "train_mse_gd": train_mse_gd,
        "train_r2_gd": train_r2_gd,
        "lr": lr,
        "iterations": iters,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "loss_reduction_pct": loss_reduction_pct,
        "max_weight_diff": max_weight_diff,
        "mse_diff": mse_diff,
        "tolerance": tolerance,
        "is_converged": is_converged
    }


if __name__ == "__main__":
    print("=" * 60)
    print("PHASE 3: LINEAR REGRESSION MATHEMATICS VERIFICATION")
    print("=" * 60)

    # 1. Verify toy example
    toy_res = verify_toy_example()
    print("\n1. Known Toy Problem Verification (y = 3 + 2x):")
    print(f"   Normal Equation: Intercept = {toy_res['theta_ne'][0]:.4f}, Slope = {toy_res['theta_ne'][1]:.4f}")
    print(f"                    MSE = {toy_res['mse_ne']:.6e}, R^2 = {toy_res['r2_ne']:.6f}")
    print(f"   Gradient Descent: Intercept = {toy_res['theta_gd'][0]:.4f}, Slope = {toy_res['theta_gd'][1]:.4f}")
    print(f"                    MSE = {toy_res['mse_gd']:.6e}, R^2 = {toy_res['r2_gd']:.6f}")
    print("   Status: All assertions passed successfully!")

    # 2. Train on CarDekho
    results = train_models()
    feature_names = ["Intercept (theta_0)"] + [f"{col} (theta_{i+1})" for i, col in enumerate(ENCODED_FEATURE_COLUMNS)]

    print("\n2. Normal Equation on CarDekho Training Set (N=239):")
    for name, w in zip(feature_names, results["theta_ne"]):
        print(f"   - {name:32s}: {w:12.6f}")
    print(f"   Training MSE : {results['train_mse_ne']:.6f}")
    print(f"   Training R^2 : {results['train_r2_ne']:.6f}")

    print("\n3. Batch Gradient Descent on CarDekho Training Set (N=239):")
    print(f"   Configuration: Learning Rate = {results['lr']}, Iterations = {results['iterations']}")
    for name, w in zip(feature_names, results["theta_gd"]):
        print(f"   - {name:32s}: {w:12.6f}")
    print(f"   Initial MSE Loss      : {results['initial_loss']:.6f}")
    print(f"   Final MSE Loss        : {results['final_loss']:.6f}")
    print(f"   Loss Reduction        : {results['loss_reduction_pct']:.2f}%")
    print(f"   Training MSE          : {results['train_mse_gd']:.6f}")
    print(f"   Training R^2          : {results['train_r2_gd']:.6f}")

    print("\n4. Mathematical Convergence Comparison:")
    print(f"   Max absolute weight difference : {results['max_weight_diff']:.6e}")
    print(f"   MSE difference                 : {results['mse_diff']:.6e}")
    print(f"   Convergence Tolerance (tol)    : {results['tolerance']}")
    print(f"   Convergence Status             : {'CONVERGED' if results['is_converged'] else 'NOT CONVERGED'}")
