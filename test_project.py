"""
Automated Test Suite for Price Predictor Project (Model D: Passenger Cars Only)
Student: Swapnil Gaur | Roll No: 57 | Project 9
Mathematical Foundations with Python

Covers 23 comprehensive unit and integration checks:
1. Dataset shape and selected columns (198 clean passenger cars)
2. Missing and invalid data checks
3. Duplicate record verification (2 duplicates removed)
4. Reproducible train/test split (158 train / 40 test)
5. Zero train/test index overlap
6. Training-only feature standardization
7. Zero standard deviation handling
8. Correct design matrix dimensions and intercept column
9. Normal Equation on a known mathematical example
10. Gradient Descent on a known mathematical example
11. Gradient Descent loss convergence
12. MSE and R-squared calculations
13. Constant target handling
14. Agreement between Normal Equation and Gradient Descent
15. Agreement with scikit-learn
16. Original-unit coefficient prediction equivalence
17. Residual MSE consistency
18. Results CSV and four PNG file validity
19. Application prediction consistency
20. Application input validation and warning behavior
21. Mathematical feature contribution waterfall exact summation
22. Ownership comparison ceteris paribus exact steps
23. Theme engine and interactive diagnostic figures validity
"""

import os
import unittest
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.preprocess import (
    load_and_clean_data,
    train_test_split_data,
    compute_scaling_parameters,
    scale_features,
    create_design_matrix,
    encode_dataframe,
    encode_single_input,
    FEATURE_COLUMNS,
    ENCODED_FEATURE_COLUMNS,
    TARGET_COLUMN
)
from src.linear_regression import (
    normal_equation,
    gradient_descent,
    predict,
    mse,
    r_squared,
    verify_toy_example
)
from analysis import convert_to_original_units


class TestProjectRequirements(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load and clean dataset once for test suite
        cls.df, cls.orig_shape, cls.n_dup, cls.n_mis, cls.n_tw, cls.n_cars = load_and_clean_data(cleaned_path=None)
        cls.train_df, cls.test_df, cls.tr_idx, cls.te_idx = train_test_split_data(
            cls.df, test_ratio=0.2, random_seed=42
        )
        cls.X_tr_raw = encode_dataframe(cls.train_df).to_numpy(dtype=float)
        cls.y_tr = cls.train_df[TARGET_COLUMN].to_numpy(dtype=float)
        cls.X_te_raw = encode_dataframe(cls.test_df).to_numpy(dtype=float)
        cls.y_te = cls.test_df[TARGET_COLUMN].to_numpy(dtype=float)

        cls.mean, cls.std = compute_scaling_parameters(cls.X_tr_raw)
        cls.X_tr_scaled = scale_features(cls.X_tr_raw, cls.mean, cls.std)
        cls.X_te_scaled = scale_features(cls.X_te_raw, cls.mean, cls.std)

        cls.X_tr_design = create_design_matrix(cls.X_tr_scaled)
        cls.X_te_design = create_design_matrix(cls.X_te_scaled)

        cls.theta_ne = normal_equation(cls.X_tr_design, cls.y_tr)
        cls.theta_gd, cls.losses_gd = gradient_descent(
            cls.X_tr_design, cls.y_tr, learning_rate=0.08, iterations=4000
        )
        cls.orig_theta = convert_to_original_units(cls.theta_ne, cls.mean, cls.std)

    # 1. Dataset shape and selected columns
    def test_01_dataset_shape_and_columns(self):
        self.assertEqual(self.orig_shape, (301, 9))
        self.assertEqual(self.df.shape, (198, 8))
        self.assertEqual(self.n_tw, 101)
        self.assertEqual(self.n_cars, 200)
        expected_cols = ["Year", "Present_Price", "Kms_Driven", "Owner", "Fuel_Type", "Seller_Type", "Transmission", "Selling_Price"]
        self.assertEqual(list(self.df.columns), expected_cols)

    # 2. Missing and invalid data checks
    def test_02_missing_and_invalid_data(self):
        self.assertEqual(self.df.isnull().sum().sum(), 0)
        self.assertTrue((self.df["Year"] >= 1980).all() and (self.df["Year"] <= 2026).all())
        self.assertTrue((self.df["Present_Price"] > 0).all())
        self.assertTrue((self.df["Selling_Price"] > 0).all())
        self.assertTrue((self.df["Kms_Driven"] >= 0).all())
        self.assertTrue((self.df["Owner"] >= 0).all())

    # 3. Duplicate record verification
    def test_03_duplicate_records(self):
        self.assertEqual(self.n_dup, 2)
        self.assertEqual(self.df.duplicated().sum(), 0)

    # 4. Reproducible train/test split
    def test_04_train_test_split_reproducibility(self):
        tr_df2, te_df2, _, _ = train_test_split_data(self.df, test_ratio=0.2, random_seed=42)
        self.assertEqual(len(self.train_df), 158)
        self.assertEqual(len(self.test_df), 40)
        pd.testing.assert_frame_equal(self.train_df, tr_df2)
        pd.testing.assert_frame_equal(self.test_df, te_df2)

    # 5. Zero train/test index overlap
    def test_05_train_test_zero_overlap(self):
        overlap = set(self.tr_idx).intersection(set(self.te_idx))
        self.assertEqual(len(overlap), 0)

    # 6. Training-only feature standardization
    def test_06_training_feature_standardization(self):
        mean_scaled = np.mean(self.X_tr_scaled, axis=0)
        std_scaled = np.std(self.X_tr_scaled, axis=0)
        np.testing.assert_allclose(mean_scaled, 0.0, atol=1e-12)
        np.testing.assert_allclose(std_scaled, 1.0, atol=1e-12)
        self.assertEqual(np.isnan(self.X_tr_scaled).sum(), 0)
        self.assertEqual(np.isinf(self.X_tr_scaled).sum(), 0)

    # 7. Zero standard deviation handling
    def test_07_zero_std_handling(self):
        constant_features = np.array([[5.0, 2.0], [5.0, 4.0]])
        _, safe_std = compute_scaling_parameters(constant_features)
        self.assertEqual(safe_std[0], 1.0)
        scaled = scale_features(constant_features, np.array([5.0, 3.0]), safe_std)
        self.assertTrue(np.all(np.isfinite(scaled)))

    # 8. Correct design matrix dimensions and intercept column
    def test_08_design_matrix_dimensions_and_intercept(self):
        self.assertEqual(self.X_tr_design.shape, (158, 9))
        self.assertEqual(self.X_te_design.shape, (40, 9))
        self.assertTrue(np.all(self.X_tr_design[:, 0] == 1.0))
        self.assertTrue(np.all(self.X_te_design[:, 0] == 1.0))

    # 9. Normal Equation on a known mathematical example
    def test_09_normal_equation_known_example(self):
        toy = verify_toy_example()
        np.testing.assert_allclose(toy["theta_ne"], [3.0, 2.0], atol=1e-5)
        self.assertAlmostEqual(toy["mse_ne"], 0.0, places=5)
        self.assertAlmostEqual(toy["r2_ne"], 1.0, places=5)

    # 10. Gradient Descent on a known mathematical example
    def test_10_gradient_descent_known_example(self):
        toy = verify_toy_example()
        np.testing.assert_allclose(toy["theta_gd"], [3.0, 2.0], atol=1e-2)
        self.assertAlmostEqual(toy["mse_gd"], 0.0, places=3)
        self.assertAlmostEqual(toy["r2_gd"], 1.0, places=3)

    # 11. Gradient Descent loss convergence
    def test_11_gradient_descent_loss_convergence(self):
        self.assertAlmostEqual(self.losses_gd[0], 63.919261, places=4)
        self.assertAlmostEqual(self.losses_gd[-1], 2.437154, places=4)
        loss_reduction = (self.losses_gd[0] - self.losses_gd[-1]) / self.losses_gd[0]
        self.assertGreater(loss_reduction, 0.95)
        self.assertTrue(np.all(np.isfinite(self.losses_gd)))

    # 12. MSE and R-squared calculations
    def test_12_mse_and_r2_calculations(self):
        y_true = np.array([10.0, 20.0, 30.0])
        y_pred = np.array([12.0, 19.0, 31.0])
        self.assertAlmostEqual(mse(y_true, y_pred), 2.0, places=6)
        expected_r2 = 1.0 - (6.0 / 200.0)
        self.assertAlmostEqual(r_squared(y_true, y_pred), expected_r2, places=6)

    # 13. Constant target handling
    def test_13_constant_target_handling(self):
        y_const = np.array([5.0, 5.0, 5.0])
        self.assertEqual(r_squared(y_const, np.array([5.0, 5.0, 5.0])), 1.0)
        self.assertEqual(r_squared(y_const, np.array([4.0, 4.0, 4.0])), 0.0)

    # 14. Agreement between Normal Equation and Gradient Descent
    def test_14_normal_equation_and_gradient_descent_agreement(self):
        weight_diff = np.max(np.abs(self.theta_ne - self.theta_gd))
        self.assertLess(weight_diff, 1e-4)

    # 15. Agreement with scikit-learn
    def test_15_agreement_with_scikit_learn(self):
        sk_model = LinearRegression(fit_intercept=False)
        sk_model.fit(self.X_tr_design, self.y_tr)
        weight_diff = np.max(np.abs(self.theta_ne - sk_model.coef_))
        self.assertLess(weight_diff, 1e-4)

    # 16. Original-unit coefficient prediction equivalence
    def test_16_original_unit_prediction_equivalence(self):
        pred_scaled = predict(self.X_te_design, self.theta_ne)
        pred_raw = self.orig_theta[0] + self.X_te_raw @ self.orig_theta[1:]
        max_diff = np.max(np.abs(pred_scaled - pred_raw))
        self.assertLess(max_diff, 1e-10)

    # 17. Residual MSE consistency
    def test_17_residual_mse_consistency(self):
        pred_te = predict(self.X_te_design, self.theta_ne)
        residuals = self.y_te - pred_te
        res_mse = np.mean(residuals ** 2)
        test_mse = mse(self.y_te, pred_te)
        self.assertAlmostEqual(res_mse, test_mse, places=12)

    # 18. Results CSV and four PNG file validity
    def test_18_outputs_files_validity(self):
        results_csv = "outputs/results.csv"
        self.assertTrue(os.path.exists(results_csv) and os.path.getsize(results_csv) > 0)
        results_df = pd.read_csv(results_csv)
        self.assertEqual(len(results_df), 3)

        plots = [
            "outputs/actual_vs_predicted.png",
            "outputs/residual_plot.png",
            "outputs/residual_distribution.png",
            "outputs/gradient_descent_loss.png"
        ]
        for p in plots:
            self.assertTrue(os.path.exists(p) and os.path.getsize(p) > 1000)

    # 19. Application prediction consistency
    def test_19_application_prediction_consistency(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file("app.py", default_timeout=30)
        at.run()

        # Test Case: (2015, 7.50, 35000, 0, 'Petrol', 'Dealer', 'Manual') -> ~5.16 Lakhs
        at.number_input[0].set_value(2015)
        at.number_input[1].set_value(7.50)
        at.number_input[2].set_value(35000)
        at.selectbox[0].select("0 Owners")
        at.selectbox[1].select("Petrol")
        at.selectbox[2].select("Dealer")
        at.selectbox[3].select("Manual")
        at.button[0].click().run()

        raw_in = encode_single_input(2015, 7.50, 35000, 0, "Petrol", "Dealer", "Manual")
        expected_lakhs = float(self.orig_theta[0] + np.dot(raw_in[0], self.orig_theta[1:]))
        self.assertIn("5.16 Lakhs", at.metric[0].value)
        self.assertAlmostEqual(expected_lakhs, 5.155053, places=5)

    # 20. Application input validation and warning behavior
    def test_20_application_validation_and_warnings(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file("app.py", default_timeout=30)
        at.run()

        # Test invalid out-of-range inputs producing domain warnings
        at.number_input[0].set_value(1995)
        at.number_input[1].set_value(1.00)
        at.number_input[2].set_value(250000)
        at.selectbox[0].select("3 Owners")
        at.selectbox[1].select("Petrol")
        at.selectbox[2].select("Individual")
        at.selectbox[3].select("Manual")
        at.button[0].click().run()

        self.assertGreater(len(at.warning), 0)
        warning_texts = " ".join([w.value for w in at.warning])
        self.assertIn("Domain Extrapolation Warning", warning_texts)

    # 21. Mathematical feature contribution waterfall exact summation
    def test_21_waterfall_exact_summation(self):
        from app import render_feature_waterfall
        fig, final_pred = render_feature_waterfall(2015, 7.50, 35000, 0, "Petrol", "Dealer", "Manual", self.mean, self.std, self.theta_ne, False)
        raw_in = encode_single_input(2015, 7.50, 35000, 0, "Petrol", "Dealer", "Manual")[0]
        z = (raw_in - self.mean) / self.std
        expected_pred = float(self.theta_ne[0] + np.dot(self.theta_ne[1:], z))
        self.assertAlmostEqual(final_pred, expected_pred, places=12)
        self.assertAlmostEqual(final_pred, 5.155053, places=5)
        self.assertIsNotNone(fig)

    # 22. Ownership comparison ceteris paribus exact steps
    def test_22_ownership_comparison_exact_steps(self):
        from app import render_ownership_comparison
        fig = render_ownership_comparison(2015, 7.50, 35000, 0, "Petrol", "Dealer", "Manual", self.mean, self.std, self.theta_ne, False)
        self.assertIsNotNone(fig)
        self.assertEqual(len(fig.data[0].x), 4)

        # Verify exact linear steps across ownership counts
        raw_0 = encode_single_input(2015, 7.50, 35000, 0, "Petrol", "Dealer", "Manual")[0]
        raw_1 = encode_single_input(2015, 7.50, 35000, 1, "Petrol", "Dealer", "Manual")[0]
        raw_2 = encode_single_input(2015, 7.50, 35000, 2, "Petrol", "Dealer", "Manual")[0]
        raw_3 = encode_single_input(2015, 7.50, 35000, 3, "Petrol", "Dealer", "Manual")[0]

        pred_0 = float(self.orig_theta[0] + np.dot(raw_0, self.orig_theta[1:]))
        pred_1 = float(self.orig_theta[0] + np.dot(raw_1, self.orig_theta[1:]))
        pred_2 = float(self.orig_theta[0] + np.dot(raw_2, self.orig_theta[1:]))
        pred_3 = float(self.orig_theta[0] + np.dot(raw_3, self.orig_theta[1:]))

        self.assertAlmostEqual(pred_0, 5.155053, places=5)
        self.assertAlmostEqual(pred_1, 3.268944, places=5)
        self.assertAlmostEqual(pred_2, 1.382835, places=5)
        self.assertAlmostEqual(pred_3, -0.503274, places=5)
        self.assertAlmostEqual(pred_1 - pred_0, self.orig_theta[4], places=10)
        self.assertAlmostEqual(pred_2 - pred_1, self.orig_theta[4], places=10)
        self.assertAlmostEqual(pred_3 - pred_2, self.orig_theta[4], places=10)

    # 23. Theme engine and interactive diagnostic figures validity
    def test_23_theme_and_diagnostic_figures(self):
        from app import apply_theme_css, render_diagnostic_plots
        theme_light = apply_theme_css(False)
        theme_dark = apply_theme_css(True)
        self.assertEqual(theme_light["bg"], "#F4F7FB")
        self.assertEqual(theme_dark["bg"], "#0B1120")

        f1, f2, f3, f4 = render_diagnostic_plots(self.y_te, predict(self.X_te_design, self.theta_ne),
                                                 self.y_te - predict(self.X_te_design, self.theta_ne),
                                                 self.losses_gd, False)
        self.assertEqual(len(f1.data), 2)  # scatter + 45 deg line
        self.assertEqual(len(f2.data), 2)  # scatter + zero line
        self.assertEqual(len(f3.data), 2)  # histogram + normal curve
        self.assertEqual(len(f4.data), 2)  # loss curve + optimum line


if __name__ == "__main__":
    unittest.main()
