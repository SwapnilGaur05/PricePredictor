# Price Predictor using Linear Regression from Scratch (Model D: Passenger Cars Only)

**Subject:** Mathematical Foundations with Python (MCA Mini Project 9)  
**Student Name:** Swapnil Gaur  
**Roll Number:** 57  
**Project Number:** 9  
**Academic Level:** Master of Computer Applications (MCA)  
**Project Type:** Individual Project  

---

## 1. Problem Statement & Objective

People frequently need to evaluate the fair market value of used automobiles before buying or selling. While machine learning libraries provide high-level abstractions, understanding the fundamental linear algebra and optimization calculus behind regression models is essential for academic mastery.

The primary objective of this project is to implement **Multiple Linear Regression from scratch** using pure **NumPy**—without relying on `scikit-learn` for model training—and explain the statistical association of vehicle attributes with selling prices through an interactive **Streamlit** application (*AutoValue*).

Following an exhaustive domain audit, the dataset was refined to strictly include **passenger cars** by excluding 101 two-wheelers (9 scooters and 92 motorcycles) that distorted the learned coefficients.

---

## 2. Dataset and Selected Features

- **Dataset Name:** CarDekho Used Car Dataset (`car data.csv`)
- **Primary Source:** Kaggle (`nehalbirla/vehicle-dataset-from-cardekho`)
- **Licensing:** CC0: Public Domain (Open for academic and research use)
- **Local Storage:** Included in `data/raw_cardekho.csv` (301 records preserved untouched) and `data/cleaned_cardekho.csv` (198 clean passenger car records).
- **Two-Wheeler Exclusion:** 101 two-wheelers (61 models, 9 scooters, 92 motorcycles) were filtered out to ensure the model trains strictly on passenger cars.
- **Duplicate Removal:** 2 duplicate car listings were removed (Row 17 Ertiga, Row 93 Fortuner).

### Selected Features & Target

| Variable | Column Name | Data Type | Units / Encoding | Role | Reference Baseline |
| :--- | :--- | :--- | :--- | :--- | :--- |
| $x_1$ | **`Year`** | Integer | Calendar Year (2003–2018) | Numerical Feature | — |
| $x_2$ | **`Present_Price`** | Float | Lakhs INR (₹ 1,00,000) | Numerical Feature | — |
| $x_3$ | **`Kms_Driven`** | Integer | Kilometres (km) | Numerical Feature | — |
| $x_4$ | **`Owner`** | Integer | Count (0, 1, 3) | Numerical Feature | — |
| $x_5$ | **`Fuel_Type_Diesel`** | Float | 1 if Diesel, 0 otherwise | Categorical Dummy | `Petrol` |
| $x_6$ | **`Fuel_Type_CNG`** | Float | 1 if CNG, 0 otherwise | Categorical Dummy | `Petrol` |
| $x_7$ | **`Seller_Type_Individual`** | Float | 1 if Individual, 0 if Dealer | Categorical Dummy | `Dealer` |
| $x_8$ | **`Transmission_Manual`** | Float | 1 if Manual, 0 if Automatic | Categorical Dummy | `Automatic` |
| $y$ | **`Selling_Price`** | Float | Lakhs INR (₹ 1,00,000) | Numerical Target | — |

*Note: Categorical attributes are encoded into binary indicator variables using fixed reference baselines (`Petrol`, `Dealer`, `Automatic`) to prevent multicollinearity (the dummy variable trap). While omitting one indicator per categorical feature prevents mathematical collinearity under standard conditions, full matrix rank also requires non-zero representation across categories in the training sample and absence of other linear dependencies. In our training partition, all categories possess positive representation and the design matrix is strictly full rank ($\text{rank} = 9$, condition number $\kappa = 3.26$).*

---

## 3. Technologies Used

- **Python:** Tested on Python 3.14.6 (macOS Darwin arm64)
- **NumPy:** Linear algebra, matrix operations, Normal Equation, and Batch Gradient Descent
- **Pandas:** Data loading, cleaning, validation, and tabular metrics
- **Matplotlib:** High-resolution (200 DPI) diagnostic visualizations
- **Plotly:** Interactive diagnostics, waterfall feature contribution, and ownership comparison charts
- **Scikit-learn:** Independent benchmark comparison only (`LinearRegression(fit_intercept=False)`)
- **Streamlit:** Interactive web application for user input and real-time prediction

### Assets & Licensing Attribution
- **Hero Banner Image (`assets/hero_car.jpg`):** Sourced from Unsplash (Photo ID `1555215695-3004980ad54e` by Campbell, studio automotive photography). Distributed under the official Unsplash License (free commercial and non-commercial use, no permissions required, free distribution within applications).

---

## 4. Project Folder Structure

```text
PricePredictor/
├── data/
│   ├── raw_cardekho.csv           # Original 301-record CarDekho dataset (untouched)
│   ├── cleaned_cardekho.csv       # Cleaned 198-record passenger car dataset (8 columns)
│   └── data_dictionary.md         # Field definitions and preprocessing documentation
├── src/
│   ├── preprocess.py              # Data cleaning, train/test split, standardization
│   └── linear_regression.py       # Normal Eq, Batch Gradient Descent, NumPy metrics
├── outputs/
│   ├── results.csv                # Model performance comparison table
│   ├── actual_vs_predicted.png    # Diagnostic Plot 1
│   ├── residual_plot.png          # Diagnostic Plot 2
│   ├── residual_distribution.png  # Diagnostic Plot 3 (Normality check)
│   └── gradient_descent_loss.png  # Diagnostic Plot 4 (Convergence curve)
├── assets/
│   └── hero_car.jpg               # Local realistic automotive photograph for UI
├── app.py                         # Streamlit interactive application
├── analysis.py                    # Evaluation, benchmark comparison & plot generation
├── test_project.py                # Automated test verification suite
├── mathematics.md                 # Detailed mathematical foundations & derivations
├── requirements.txt               # Project dependencies
├── README.md                      # This documentation guide
└── report.pdf                     # Academic project report
```

---

## 5. Installation Instructions

### macOS / Linux

```bash
# 1. Clone or extract the project directory
cd PricePredictor

# 2. Create a clean virtual environment
python3 -m venv venv

# 3. Activate the virtual environment
source venv/bin/activate

# 4. Install dependencies
python -m pip install -r requirements.txt
```

### Windows (Command Prompt / PowerShell)

```cmd
:: Create virtual environment
python -m venv venv

:: Activate virtual environment
venv\Scripts\activate

:: Install dependencies
python -m pip install -r requirements.txt
```

---

## 6. Execution Instructions

### A. Run Automated Unit & Integration Tests
```bash
python test_project.py
```
*Executes all test cases covering data loading, two-wheeler filtering, standardization, Normal Equation, Gradient Descent, scikit-learn parity, residual consistency, and Streamlit component validations.*

### B. Run Model Evaluation & Scikit-learn Comparison
```bash
python analysis.py
```
*Computes test predictions, benchmarks against Scikit-learn, verifies mathematical equivalence, logs residual statistics, and saves the 4 diagnostic plots to `outputs/`.*

### C. Launch Interactive Streamlit Web Application
```bash
python -m streamlit run app.py
```
*Opens the web interface in your default browser at `http://localhost:8501`. Allows users to input car parameters, view real-time estimates in Lakhs and Indian Rupees (`₹5,30,453`), inspect the model formula, and review evaluation diagnostics.*

---

## 7. Model Performance Results

Evaluated on an 80/20 train/test split ($N_{\text{train}} = 158$, $N_{\text{test}} = 40$, seed 42):

| Model | Train MSE | Train $R^2$ | Test MSE | Test $R^2$ | Maximum Weight Difference vs. Normal Eq |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Normal Equation (from scratch)** | `2.437154` | `0.891222` | `5.134780` | `0.858295` | `0.00e+00` (Reference) |
| **Batch Gradient Descent (from scratch)** | `2.437154` | `0.891222` | `5.134780` | `0.858295` | `3.11e-15` (Exact Parity) |
| **Scikit-learn LinearRegression** | `2.437154` | `0.891222` | `5.134780` | `0.858295` | `2.78e-15` (Exact Parity) |

*Statistical Note on $R^2$: The Coefficient of Determination ($R^2$) quantifies the proportion of variance in vehicle selling prices accounted for by the linear combination of predictors ($89.12\%$ on training cars, $85.83\%$ on unseen test cars). It represents explained variance relative to a horizontal baseline mean model ($1 - \frac{\text{SS}_{\text{res}}}{\text{SS}_{\text{tot}}}$), rather than an accuracy percentage or classification probability.*

### Gradient Descent Optimization Summary
- **Initial Loss:** $63.9193\text{ Lakhs}^2$
- **Final Converged Loss:** $2.437154\text{ Lakhs}^2$ ($96.19\%$ loss reduction)
- **Iterations:** 4,000 | **Learning Rate:** $\alpha = 0.08$
- **Parity with Normal Equation:** Maximum absolute difference $\le 3.11 \times 10^{-15}$.

---

## 8. Plain-English Coefficient Interpretations

The learned parameters can be represented in two mathematically equivalent systems ($\hat{y} = \theta_0 + \sum_{j=1}^8 \theta_j z_j \equiv \beta_0 + \sum_{j=1}^8 \beta_j x_j$):

### Distinction Between Standardized and Original Intercepts
- **Standardized Intercept ($\theta_0 = +6.443165$ Lakhs):**
  Represents the expected selling price when all standardized features equal zero ($z_j = 0$), which corresponds to a hypothetical car possessing the exact sample mean of every attribute ($\bar{\text{Year}} \approx 2013.4$, $\bar{\text{Present\_Price}} \approx ₹10.72\text{ L}$, $\bar{\text{Kms\_Driven}} \approx 42,266\text{ km}$, etc.).
- **Original-Units Intercept ($\beta_0 = -851.834335$ Lakhs):**
  Represents the theoretical mathematical baseline offset when all unstandardized physical inputs equal zero ($x_j = 0$, i.e. Year 0 A.D., ₹0 showroom price, 0 km, 0 owners, Petrol, Dealer, Automatic). Because calendar years cannot realistically be zero in automotive contexts, $\beta_0$ serves strictly as an algebraic constant ($\beta_0 = \theta_0 - \sum_{j=1}^8 \beta_j \mu_j$) to enable direct computation from raw physical measurements, carrying no standalone physical interpretation.

### Physical Feature Coefficients in Original Units
1. **Manufacturing Year ($\beta_1 = +0.425303$ Lakhs):**
   Holding other features constant, each additional manufacturing year (newer vehicle) is associated with an estimated increase of **~₹42,530** in selling price.
2. **Present Showroom Price ($\beta_2 = +0.414308$ Lakhs):**
   Holding other features constant, a ₹1 Lakh increase in the car's original showroom price is associated with an estimated increase of **~₹41,431** in resale price (retention rate ~41.4%).
3. **Kilometres Driven ($\beta_3 = -0.00002956$ Lakhs/km):**
   Holding other features constant, every kilometer driven is associated with an estimated decrease of **~₹2.96 per km** (~₹2,956 per 1,000 km, or ~₹29,561 per 10,000 km).
4. **Previous Owners ($\beta_4 = -1.886109$ Lakhs):**
   Holding other features constant, each additional registered owner is associated with an estimated decrease of **~₹1,88,611** in selling price.
5. **Fuel Type - Diesel ($\beta_5 = +1.900491$ Lakhs):**
   Holding other features constant, a Diesel vehicle commands an estimated premium of **~₹1,90,049** over the reference fuel type (Petrol).
6. **Fuel Type - CNG ($\beta_6 = -0.525854$ Lakhs):**
   Holding other features constant, a CNG vehicle is associated with an estimated discount of **~₹52,585** relative to Petrol (based on 2 training vehicles).
7. **Seller Type - Individual ($\beta_7 = +2.147317$ Lakhs):**
   Holding other features constant, an Individual seller listing reflects a statistical difference of **~+₹2,14,732** compared to Dealer listings (caution: based on 4 training cars).
8. **Transmission - Manual ($\beta_8 = -2.069518$ Lakhs):**
   Holding other features constant, a Manual transmission is associated with an estimated discount of **~₹2,06,952** compared to Automatic transmission.

---

## 9. Academic Scope and Limitations

1. **Unconstrained Linear Extrapolation:** Multiple Linear Regression hyperplanes span $\hat{y} \in (-\infty, \infty)$ without enforcing non-negativity constraints ($y \ge 0$). While high original showroom price vehicles (e.g. ₹20–30 Lakhs) typically retain positive valuations even at advanced age or high mileage due to the dominant $+0.4143 \times \text{Present\_Price}$ term, budget entry-level cars with low showroom prices (e.g. ₹3–4 Lakhs) combined with older manufacturing years (e.g. 2003–2007) and heavy mileage can extrapolate into negative numbers because linear equations lack an inherent zero floor. The AutoValue platform transparently identifies these configurations as *"Reliable valuation unavailable"* on the valuation card while preserving the full mathematical breakdown in the analytics panel.
2. **Category Sparsity:** Filtering out two-wheelers leaves 4 individual sellers and 2 CNG vehicles in the training set. Predictions for these categories carry higher variance.
3. **Historical Era:** The dataset originates circa 2018. `Present_Price` represents 2018 catalog ex-showroom prices and does not account for modern automotive inflation.
