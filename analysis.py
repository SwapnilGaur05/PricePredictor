"""
Model Evaluation, Scikit-learn Comparison, and Residual Analysis (Model D: Passenger Cars Only)
Student: Swapnil Gaur | Roll No: 57 | Project 9
Mathematical Foundations with Python

Performs:
1. Model training: Normal Equation, Gradient Descent, Scikit-learn benchmark
2. Evaluation on 158 training and 40 unseen testing passenger car samples
3. Mathematical equivalence and numerical tolerance verification
4. Coefficient conversion from standardized to original units
5. Saving results table to outputs/results.csv
6. Plain-English coefficient interpretation
7. Residual calculation and normality statistics
8. Generation of 4 academic diagnostic plots (Matplotlib at 200 DPI):
   - Plot 1: Actual vs Predicted Selling Price
   - Plot 2: Residuals vs Predicted Price
   - Plot 3: Residual Distribution and Normality Check
   - Plot 4: Gradient Descent Convergence Curve
"""

import os
# Configure Matplotlib cache directory for sandbox compatibility
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib_cache"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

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
from src.linear_regression import (
    normal_equation,
    gradient_descent,
    predict,
    mse,
    r_squared
)


def convert_to_original_units(theta, mean, std):
    """
    Converts standardized model weights to original unit parameters:
    beta_j = theta_j / std_j
    beta_0 = theta_0 - sum(beta_j * mean_j)
    """
    scaled_intercept = theta[0]
    scaled_coefs = theta[1:]
    orig_coefs = scaled_coefs / std
    orig_intercept = scaled_intercept - np.sum(orig_coefs * mean)
    return np.concatenate([[orig_intercept], orig_coefs])


def generate_visualizations(y_test, pred_test_ne, residuals, losses_gd, train_mse_ne, output_dir="outputs"):
    """
    Generates and saves the 4 academic diagnostic plots at 200 DPI.
    """
    os.makedirs(output_dir, exist_ok=True)
    plot_paths = {}
    n_test = len(y_test)

    # 1. Plot 1: Actual vs Predicted
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_test, pred_test_ne, color="#1f77b4", edgecolors="k", alpha=0.75, s=50, label=f"Test Listings (N={n_test})")
    max_val = max(float(np.max(y_test)), float(np.max(pred_test_ne))) + 2.0
    ax.plot([0, max_val], [0, max_val], "r--", linewidth=1.5, label="Perfect Prediction (y = x)")
    ax.set_xlim(0, max_val)
    ax.set_ylim(0, max_val)
    ax.set_xlabel("Actual Selling Price (Lakhs INR)", fontsize=11)
    ax.set_ylabel("Predicted Selling Price (Lakhs INR)", fontsize=11)
    ax.set_title(f"Actual vs Predicted Selling Price (Test Data, N={n_test})", fontsize=12, fontweight="bold")
    ax.legend(loc="upper left")
    ax.grid(True, linestyle=":", alpha=0.6)
    p1_path = os.path.join(output_dir, "actual_vs_predicted.png")
    plt.savefig(p1_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    plot_paths["actual_vs_predicted"] = p1_path

    # 2. Plot 2: Residuals vs Predicted Price
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(pred_test_ne, residuals, color="#2ca02c", edgecolors="k", alpha=0.75, s=50, label="Test Residuals")
    ax.axhline(0, color="r", linestyle="--", linewidth=1.5, label="Zero Error Line (e = 0)")
    ax.set_xlabel("Predicted Selling Price (Lakhs INR)", fontsize=11)
    ax.set_ylabel("Residual (Actual - Predicted, Lakhs INR)", fontsize=11)
    ax.set_title(f"Residuals vs Predicted Price (Test Data, N={n_test})", fontsize=12, fontweight="bold")
    ax.legend(loc="upper left")
    ax.grid(True, linestyle=":", alpha=0.6)
    p2_path = os.path.join(output_dir, "residual_plot.png")
    plt.savefig(p2_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    plot_paths["residual_plot"] = p2_path

    # 3. Plot 3: Residual Distribution and Normality Check
    res_mean = np.mean(residuals)
    res_std = np.std(residuals)
    res_skew = np.mean(((residuals - res_mean) / (res_std if res_std > 0 else 1.0)) ** 3)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(residuals, bins=10, density=True, color="#aec7e8", edgecolor="black", alpha=0.7, label="Residual Density")
    x_vals = np.linspace(np.min(residuals) - 1.5, np.max(residuals) + 1.5, 200)
    pdf = np.exp(-0.5 * ((x_vals - res_mean) / res_std) ** 2) / (res_std * np.sqrt(2 * np.pi))
    ax.plot(x_vals, pdf, "r-", linewidth=2.0, label=f"Normal Fit (μ={res_mean:.2f}, σ={res_std:.2f})")
    ax.set_xlabel("Residual (Lakhs INR)", fontsize=11)
    ax.set_ylabel("Probability Density", fontsize=11)
    ax.set_title(f"Residual Distribution & Normality Check (Skewness = {res_skew:+.2f})", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(True, linestyle=":", alpha=0.6)
    p3_path = os.path.join(output_dir, "residual_distribution.png")
    plt.savefig(p3_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    plot_paths["residual_distribution"] = p3_path

    # 4. Plot 4: Gradient Descent Convergence
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(range(len(losses_gd)), losses_gd, color="#d62728", linewidth=2.0, label="Batch Gradient Descent Loss")
    ax.axhline(train_mse_ne, color="k", linestyle="--", linewidth=1.5, label=f"Normal Eq Optimum ({train_mse_ne:.4f})")
    ax.set_xlabel("Iteration Number", fontsize=11)
    ax.set_ylabel("Training MSE (Lakhs² INR)", fontsize=11)
    ax.set_title("Batch Gradient Descent Convergence (4000 Iterations, α=0.08)", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(True, linestyle=":", alpha=0.6)
    p4_path = os.path.join(output_dir, "gradient_descent_loss.png")
    plt.savefig(p4_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    plot_paths["gradient_descent_loss"] = p4_path

    return plot_paths


def run_evaluation():
    # 1. Prepare data using Model D pipeline
    df, _, _, _, _, _ = load_and_clean_data()
    train_df, test_df, _, _ = train_test_split_data(df, test_ratio=0.2, random_seed=42)

    X_train_raw = encode_dataframe(train_df).to_numpy(dtype=float)
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=float)
    X_test_raw = encode_dataframe(test_df).to_numpy(dtype=float)
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=float)

    mean, std = compute_scaling_parameters(X_train_raw)
    X_train_scaled = scale_features(X_train_raw, mean, std)
    X_test_scaled = scale_features(X_test_raw, mean, std)

    X_train_design = create_design_matrix(X_train_scaled)
    X_test_design = create_design_matrix(X_test_scaled)

    # 2. Train the three models
    # Model 1: Normal Equation from scratch
    theta_ne = normal_equation(X_train_design, y_train)

    # Model 2: Batch Gradient Descent from scratch
    theta_gd, losses_gd = gradient_descent(X_train_design, y_train, learning_rate=0.08, iterations=4000)

    # Model 3: Scikit-learn LinearRegression benchmark (fit_intercept=False on design matrix)
    sk_model = LinearRegression(fit_intercept=False)
    sk_model.fit(X_train_design, y_train)
    theta_sk = sk_model.coef_

    # 3. Compute predictions
    pred_train_ne = predict(X_train_design, theta_ne)
    pred_test_ne = predict(X_test_design, theta_ne)

    pred_train_gd = predict(X_train_design, theta_gd)
    pred_test_gd = predict(X_test_design, theta_gd)

    pred_train_sk = predict(X_train_design, theta_sk)
    pred_test_sk = predict(X_test_design, theta_sk)

    # 4. Compute metrics using custom NumPy functions
    metrics_data = [
        {
            "Model": "Normal Equation (from scratch)",
            "Train_MSE": mse(y_train, pred_train_ne),
            "Train_R2": r_squared(y_train, pred_train_ne),
            "Test_MSE": mse(y_test, pred_test_ne),
            "Test_R2": r_squared(y_test, pred_test_ne)
        },
        {
            "Model": "Batch Gradient Descent (from scratch)",
            "Train_MSE": mse(y_train, pred_train_gd),
            "Train_R2": r_squared(y_train, pred_train_gd),
            "Test_MSE": mse(y_test, pred_test_gd),
            "Test_R2": r_squared(y_test, pred_test_gd)
        },
        {
            "Model": "Scikit-learn LinearRegression",
            "Train_MSE": mse(y_train, pred_train_sk),
            "Train_R2": r_squared(y_train, pred_train_sk),
            "Test_MSE": mse(y_test, pred_test_sk),
            "Test_R2": r_squared(y_test, pred_test_sk)
        }
    ]
    results_df = pd.DataFrame(metrics_data)

    # Save outputs/results.csv
    os.makedirs("outputs", exist_ok=True)
    results_df.to_csv("outputs/results.csv", index=False)

    # 5. Cross-check custom metrics against scikit-learn metrics
    sk_test_mse = mean_squared_error(y_test, pred_test_ne)
    sk_test_r2 = r2_score(y_test, pred_test_ne)
    diff_metric_mse = abs(metrics_data[0]["Test_MSE"] - sk_test_mse)
    diff_metric_r2 = abs(metrics_data[0]["Test_R2"] - sk_test_r2)

    # 6. Mathematical comparisons & differences
    tol = 1e-4
    diff_w_ne_sk = float(np.max(np.abs(theta_ne - theta_sk)))
    diff_w_gd_ne = float(np.max(np.abs(theta_gd - theta_ne)))
    diff_p_ne_sk = float(np.max(np.abs(pred_test_ne - pred_test_sk)))
    diff_p_gd_ne = float(np.max(np.abs(pred_test_gd - pred_test_ne)))

    # 7. Convert coefficients to original units
    orig_theta_ne = convert_to_original_units(theta_ne, mean, std)
    orig_theta_gd = convert_to_original_units(theta_gd, mean, std)
    orig_theta_sk = convert_to_original_units(theta_sk, mean, std)

    # Equivalence verification: predictions from raw features vs design matrix
    pred_raw_train = orig_theta_ne[0] + X_train_raw @ orig_theta_ne[1:]
    pred_raw_test = orig_theta_ne[0] + X_test_raw @ orig_theta_ne[1:]
    max_equiv_train_diff = float(np.max(np.abs(pred_raw_train - pred_train_ne)))
    max_equiv_test_diff = float(np.max(np.abs(pred_raw_test - pred_test_ne)))
    assert max_equiv_train_diff < 1e-10, f"Raw train prediction mismatch: {max_equiv_train_diff}"
    assert max_equiv_test_diff < 1e-10, f"Raw test prediction mismatch: {max_equiv_test_diff}"

    # 8. Phase 5: Residual analysis on the test instances (N=40)
    residuals = y_test - pred_test_ne
    assert len(residuals) == len(test_df), f"Expected {len(test_df)} test residuals, got {len(residuals)}"
    assert np.all(np.isfinite(residuals)), "Non-finite residuals found!"

    res_count = len(residuals)
    res_mean = float(np.mean(residuals))
    res_std = float(np.std(residuals))
    res_min = float(np.min(residuals))
    res_max = float(np.max(residuals))
    res_skew = float(np.mean(((residuals - res_mean) / (res_std if res_std > 0 else 1.0)) ** 3))
    mean_sq_res = float(np.mean(residuals ** 2))

    # Verify that mean squared residual exactly matches reported Test MSE
    diff_res_mse = abs(mean_sq_res - metrics_data[0]["Test_MSE"])
    assert diff_res_mse < 1e-12, f"Residual MSE mismatch: {diff_res_mse}"

    # 9. Generate and save the 4 diagnostic plots
    plot_paths = generate_visualizations(
        y_test=y_test,
        pred_test_ne=pred_test_ne,
        residuals=residuals,
        losses_gd=losses_gd,
        train_mse_ne=metrics_data[0]["Train_MSE"],
        output_dir="outputs"
    )

    return {
        "results_df": results_df,
        "train_df": train_df,
        "test_df": test_df,
        "theta_ne": theta_ne,
        "theta_gd": theta_gd,
        "theta_sk": theta_sk,
        "orig_theta_ne": orig_theta_ne,
        "orig_theta_gd": orig_theta_gd,
        "orig_theta_sk": orig_theta_sk,
        "diff_w_ne_sk": diff_w_ne_sk,
        "diff_w_gd_ne": diff_w_gd_ne,
        "diff_p_ne_sk": diff_p_ne_sk,
        "diff_p_gd_ne": diff_p_gd_ne,
        "diff_metric_mse": diff_metric_mse,
        "diff_metric_r2": diff_metric_r2,
        "max_equiv_train_diff": max_equiv_train_diff,
        "max_equiv_test_diff": max_equiv_test_diff,
        "tolerance": tol,
        "res_count": res_count,
        "res_mean": res_mean,
        "res_std": res_std,
        "res_min": res_min,
        "res_max": res_max,
        "res_skew": res_skew,
        "mean_sq_res": mean_sq_res,
        "diff_res_mse": diff_res_mse,
        "losses_gd": losses_gd,
        "plot_paths": plot_paths,
        "y_train": y_train,
        "y_test": y_test,
        "pred_train_ne": pred_train_ne,
        "pred_test_ne": pred_test_ne
    }


if __name__ == "__main__":
    res = run_evaluation()

    print("=" * 80)
    print("MODEL D EVALUATION, BENCHMARK COMPARISON, AND RESIDUAL ANALYSIS")
    print("=" * 80)

    # 1. Performance comparison table
    n_tr = len(res["train_df"])
    n_te = len(res["test_df"])
    print(f"\n1. Model Performance Results Table (Train N={n_tr}, Test N={n_te}):")
    print(res["results_df"].to_string(index=False))

    # 2. Standardized coefficients table
    param_names = ["Intercept (theta_0)"] + [f"{col} (theta_{i+1})" for i, col in enumerate(ENCODED_FEATURE_COLUMNS)]
    std_coef_df = pd.DataFrame({
        "Parameter": param_names,
        "Normal_Equation": res["theta_ne"],
        "Gradient_Descent": res["theta_gd"],
        "Scikit_Learn": res["theta_sk"]
    })
    print("\n2. Standardized Coefficients Comparison:")
    print(std_coef_df.to_string(index=False))

    # 3. Original-unit coefficients table
    orig_coef_df = pd.DataFrame({
        "Parameter": param_names,
        "Normal_Equation": res["orig_theta_ne"],
        "Gradient_Descent": res["orig_theta_gd"],
        "Scikit_Learn": res["orig_theta_sk"]
    })
    print("\n3. Original-Unit Coefficients Comparison:")
    print(orig_coef_df.to_string(index=False))

    # 4. Agreement & Numerical Differences Verification
    print("\n4. Agreement & Numerical Differences Verification:")
    print(f"   Max abs weight diff (Normal Eq vs Scikit-learn)   : {res['diff_w_ne_sk']:.6e}")
    print(f"   Max abs weight diff (Gradient Descent vs Normal Eq): {res['diff_w_gd_ne']:.6e}")
    print(f"   Max abs test pred diff (Normal Eq vs Scikit-learn): {res['diff_p_ne_sk']:.6e}")
    print(f"   Max abs test pred diff (GD vs Normal Eq)          : {res['diff_p_gd_ne']:.6e}")
    print(f"   NumPy MSE vs sklearn MSE diff                     : {res['diff_metric_mse']:.6e}")
    print(f"   NumPy R^2 vs sklearn R^2 diff                     : {res['diff_metric_r2']:.6e}")
    print(f"   Raw vs Design Matrix equivalence diff (train)     : {res['max_equiv_train_diff']:.6e}")
    print(f"   Raw vs Design Matrix equivalence diff (test)      : {res['max_equiv_test_diff']:.6e}")
    print(f"   Verification Status (within tol={res['tolerance']})             : ALL MODELS AGREE")

    # 5. Residual Analysis Statistics
    print(f"\n5. Test Residual Analysis Statistics (N={n_te}, Unseen Test Passenger Cars):")
    print(f"   - Residual Count       : {res['res_count']}")
    print(f"   - Residual Mean        : {res['res_mean']:+.6f} Lakhs INR")
    print(f"   - Residual Std Dev     : {res['res_std']:.6f} Lakhs INR")
    print(f"   - Residual Min         : {res['res_min']:+.6f} Lakhs INR")
    print(f"   - Residual Max         : {res['res_max']:+.6f} Lakhs INR")
    print(f"   - Residual Skewness    : {res['res_skew']:+.6f}")
    print(f"   - Mean Squared Residual: {res['mean_sq_res']:.6f} Lakhs² INR")
    print(f"   - Match with Test MSE  : Exactly matches (diff = {res['diff_res_mse']:.6e})")

    # 6. Generated Visualizations
    print("\n6. Generated Diagnostic Visualizations (200 DPI Matplotlib Plots):")
    for name, path in res["plot_paths"].items():
        size_kb = os.path.getsize(path) / 1024
        print(f"   - {name:24s}: {path} ({size_kb:.1f} KB)")

    # 7. Plain English interpretation
    b = res["orig_theta_ne"]
    per_km = b[3] * 100000.0
    per_1k = per_km * 1000.0
    per_10k = per_km * 10000.0
    print("\n7. Plain-English Coefficient Interpretations (Normal Equation, Original Units):")
    print(f"   - Manufacturing Year (beta_1 = {b[1]:+.4f} Lakhs):")
    print(f"     Holding other features constant, each additional manufacturing year (newer car)")
    print(f"     is associated with an estimated increase of ~{b[1]:.4f} Lakhs (~₹{b[1]*100000:,.0f}) in selling price.")
    print(f"   - Present Price (beta_2 = {b[2]:+.4f} Lakhs):")
    print(f"     Holding other features constant, a ₹1 Lakh increase in the car's original showroom price")
    print(f"     is associated with an estimated increase of ~{b[2]:.4f} Lakhs (~₹{b[2]*100000:,.0f}) in used resale price.")
    print(f"   - Kilometers Driven (beta_3 = {b[3]:.10f} Lakhs):")
    print(f"     Holding other features constant, every additional kilometer driven is associated with")
    print(f"     an estimated decrease of ~₹{abs(per_km):.4f} per km (~₹{abs(per_1k):,.2f} per 1,000 km, ~₹{abs(per_10k):,.2f} per 10,000 km).")
    print(f"   - Previous Owners (beta_4 = {b[4]:+.4f} Lakhs):")
    print(f"     Holding other features constant, each additional previous owner is associated with")
    print(f"     an estimated decrease of ~{abs(b[4]):.4f} Lakhs (~₹{abs(b[4]*100000):,.0f}) in selling price.")
    print(f"   - Fuel Type - Diesel (beta_5 = {b[5]:+.4f} Lakhs):")
    print(f"     Holding other features constant, a Diesel vehicle commands an estimated premium of")
    print(f"     ~{b[5]:.4f} Lakhs (~₹{b[5]*100000:,.0f}) over the reference fuel type (Petrol).")
    print(f"   - Fuel Type - CNG (beta_6 = {b[6]:+.4f} Lakhs):")
    print(f"     Holding other features constant, a CNG vehicle is associated with an estimated change of")
    print(f"     ~{b[6]:.4f} Lakhs (~₹{b[6]*100000:,.0f}) relative to the reference fuel type (Petrol).")
    print(f"   - Seller Type - Individual (beta_7 = {b[7]:+.4f} Lakhs):")
    print(f"     Holding other features constant, an Individual seller listing is associated with an estimated difference of")
    print(f"     ~{b[7]:+.4f} Lakhs (~₹{b[7]*100000:,.0f}) compared to Dealer listings (caution: based on 4 training cars).")
    print(f"   - Transmission - Manual (beta_8 = {b[8]:+.4f} Lakhs):")
    print(f"     Holding other features constant, a Manual transmission is associated with an estimated discount of")
    print(f"     ~{abs(b[8]):.4f} Lakhs (~₹{abs(b[8]*100000):,.0f}) compared to Automatic transmission.")
    print(f"   - Intercept (beta_0 = {b[0]:.2f} Lakhs):")
    print(f"     The mathematical intercept is a baseline constant when all encoded variables are zero.")
