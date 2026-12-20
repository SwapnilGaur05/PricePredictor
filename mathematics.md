# Mathematical Foundations: Linear Regression from Scratch (Model D: Passenger Cars Only)

**Project Title:** Price Predictor using Linear Regression from Scratch  
**Student:** Swapnil Gaur | Roll No: 57 | Project 9  
**Course:** Mathematical Foundations with Python (MCA Semester Mini Project)  

---

## 1. Multiple Linear Regression Formulation

Multiple Linear Regression models the linear relationship between a continuous scalar target variable $y$ (Used Car Selling Price in Lakhs INR) and a vector of $d$ explanatory features $\mathbf{x} = [x_1, x_2, \dots, x_d]^T$:

$$y = \theta_0 + \theta_1 x_1 + \theta_2 x_2 + \dots + \theta_d x_d + \epsilon$$

Where:
- $\theta_0$: Standardized intercept (bias) term representing the expected baseline selling price when all standardized features equal zero ($z_j = 0$), which corresponds to a car at training feature means.
- $\theta_j$ ($j = 1, \dots, d$): Regression coefficients measuring the expected change in $y$ for a one-unit change in feature $x_j$, holding all other features constant.
- $\epsilon$: Unobserved random error or residual term.

In our Model D passenger car price predictor, we use $d = 8$ explanatory input features (4 numerical attributes and 4 binary indicator variables obtained via deterministic one-hot encoding of 3 categorical features):
1. $x_1$: `Year` (manufacturing year)
2. $x_2$: `Present_Price` (original ex-showroom catalog price in Lakhs INR)
3. $x_3$: `Kms_Driven` (cumulative distance driven in km)
4. $x_4$: `Owner` (number of previous owners: 0, 1, 3)
5. $x_5$: `Fuel_Type_Diesel` (binary indicator, reference: `Petrol`)
6. $x_6$: `Fuel_Type_CNG` (binary indicator, reference: `Petrol`)
7. $x_7$: `Seller_Type_Individual` (binary indicator, reference: `Dealer`)
8. $x_8$: `Transmission_Manual` (binary indicator, reference: `Automatic`)

*Reference Category & Full Rank Note:* Dropping one baseline level per categorical feature avoids the dummy variable trap (exact column dependence). However, dropping reference levels alone does not guarantee full matrix rank if any category has zero representation in the training partition or if other column dependencies exist. In Model D, all categories have positive counts ($N_{\text{CNG}}=2$, $N_{\text{Indiv}}=4$, $N_{\text{Manual}}=139$, $N_{\text{Auto}}=19$), ensuring $\mathbf{X}^T\mathbf{X}$ is strictly non-singular and full rank ($\text{rank}=9$).

---

## 2. Design Matrix and Intercept

For a dataset of $n$ observations, the system of $n$ linear equations is written compactly in matrix-vector notation:

$$\mathbf{y} = \mathbf{X}\boldsymbol{\theta} + \boldsymbol{\epsilon}$$

Where:
- $\mathbf{y} \in \mathbb{R}^{n \times 1}$ is the observed target column vector:
  $$\mathbf{y} = \begin{bmatrix} y_1 \\ y_2 \\ \vdots \\ y_n \end{bmatrix}$$
- $\boldsymbol{\theta} \in \mathbb{R}^{(d+1) \times 1}$ is the unknown parameter weight vector:
  $$\boldsymbol{\theta} = \begin{bmatrix} \theta_0 \\ \theta_1 \\ \vdots \\ \theta_d \end{bmatrix}$$
- $\mathbf{X} \in \mathbb{R}^{n \times (d+1)}$ is the **Design Matrix**. To absorb the intercept $\theta_0$ into the matrix multiplication, a leading column of ones ($x_{i0} = 1$) is prepended:
  $$\mathbf{X} = \begin{bmatrix} 
  1 & x_{11} & x_{12} & \dots & x_{1d} \\
  1 & x_{21} & x_{22} & \dots & x_{2d} \\
  \vdots & \vdots & \vdots & \ddots & \vdots \\
  1 & x_{n1} & x_{n2} & \dots & x_{nd}
  \end{bmatrix}$$

For our passenger car training split ($n = 158$ samples, $d = 8$ features), the design matrix has dimension $158 \times 9$. For the unseen test split ($n = 40$ samples), the design matrix has dimension $40 \times 9$.

---

## 3. Feature Standardization (Z-score Scaling)

Features have drastically differing physical scales (e.g., `Year` $\approx 2013$, `Kms_Driven` $\approx 42,000$, `Owner` $\approx 0$, indicator variables $\in \{0, 1\}$). Without standardization, gradient descent oscillates wildly because the loss contours are elongated ellipses with poorly conditioned curvature.

We apply Z-score standardization from scratch using training set statistics:

$$z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}$$

Where:
- $\mu_j = \frac{1}{n_{\text{train}}} \sum_{i=1}^{n_{\text{train}}} x_{ij}$ (Mean of feature $j$ on training set)
- $\sigma_j = \sqrt{\frac{1}{n_{\text{train}}} \sum_{i=1}^{n_{\text{train}}} (x_{ij} - \mu_j)^2}$ (Standard deviation of feature $j$ on training set)

Training parameters ($N = 158$ passenger cars):
- `Year`: $\mu = 2013.449367$, $\sigma = 3.011749$
- `Present_Price`: $\mu = 10.724873$ Lakhs, $\sigma = 8.888719$ Lakhs
- `Kms_Driven`: $\mu = 42,266.132911$ km, $\sigma = 27,742.117267$ km
- `Owner`: $\mu = 0.031646$, $\sigma = 0.262019$
- `Fuel_Type_Diesel`: $\mu = 0.310127$, $\sigma = 0.462545$
- `Fuel_Type_CNG`: $\mu = 0.012658$, $\sigma = 0.111795$
- `Seller_Type_Individual`: $\mu = 0.025316$, $\sigma = 0.157084$
- `Transmission_Manual`: $\mu = 0.879747$, $\sigma = 0.325257$

Safe division safeguard: If $\sigma_j = 0$, we set $\sigma_j = 1.0$ to avoid division by zero.  
The target variable $y$ (`Selling_Price`) is kept unscaled in original Lakhs INR to preserve direct interpretability.

---

## 4. Normal Equation (Closed-Form Analytical Solution)

The Ordinary Least Squares (OLS) criterion seeks parameter vector $\boldsymbol{\theta}$ that minimizes the sum of squared residuals:

$$J(\boldsymbol{\theta}) = \|\mathbf{X}\boldsymbol{\theta} - \mathbf{y}\|_2^2 = (\mathbf{X}\boldsymbol{\theta} - \mathbf{y})^T (\mathbf{X}\boldsymbol{\theta} - \mathbf{y})$$

Expanding the quadratic matrix product:
$$J(\boldsymbol{\theta}) = \boldsymbol{\theta}^T \mathbf{X}^T \mathbf{X} \boldsymbol{\theta} - 2 \mathbf{y}^T \mathbf{X} \boldsymbol{\theta} + \mathbf{y}^T \mathbf{y}$$

To find the minimum, we compute the gradient with respect to $\boldsymbol{\theta}$ and set it to the zero vector:
$$\nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta}) = 2 \mathbf{X}^T \mathbf{X} \boldsymbol{\theta} - 2 \mathbf{X}^T \mathbf{y} = \mathbf{0}$$

$$\mathbf{X}^T \mathbf{X} \boldsymbol{\theta} = \mathbf{X}^T \mathbf{y}$$

When $\mathbf{X}^T \mathbf{X}$ is invertible, the exact analytical solution is:

$$\boldsymbol{\theta} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}$$

**Implementation Note:** Rather than computing the explicit matrix inverse $(\mathbf{X}^T \mathbf{X})^{-1}$, we solve the linear system directly using `np.linalg.solve(X.T @ X, X.T @ y)` for superior numerical stability and $O(d^3)$ efficiency.

The design matrix $\mathbf{X}$ is confirmed to have **Full Rank** ($9/9$) with a well-conditioned condition number $\kappa(\mathbf{X}) = 3.26$.

---

## 5. Batch Gradient Descent

Batch Gradient Descent is an iterative first-order optimization algorithm that updates parameters in the direction of steepest descent:

$$\boldsymbol{\theta}^{(t+1)} = \boldsymbol{\theta}^{(t)} - \alpha \nabla_{\boldsymbol{\theta}} J_{\text{MSE}}\left(\boldsymbol{\theta}^{(t)}\right)$$

Where the gradient of the Mean Squared Error loss is:
$$\nabla_{\boldsymbol{\theta}} J_{\text{MSE}}(\boldsymbol{\theta}) = \frac{2}{n} \mathbf{X}^T (\mathbf{X}\boldsymbol{\theta} - \mathbf{y})$$

Update rule:
$$\boldsymbol{\theta}^{(t+1)} = \boldsymbol{\theta}^{(t)} - \alpha \frac{2}{n} \mathbf{X}^T \left(\mathbf{X}\boldsymbol{\theta}^{(t)} - \mathbf{y}\right)$$

### Convergence Properties
- Learning rate: $\alpha = 0.08$
- Number of iterations: $T = 4000$
- Initial loss at $\boldsymbol{\theta}^{(0)} = \mathbf{0}$: $63.9193\text{ Lakhs}^2$
- Final converged loss: $2.437154\text{ Lakhs}^2$ (a $96.19\%$ loss reduction)
- Exact agreement with Normal Equation: $\max_j |\theta_j^{\text{NE}} - \theta_j^{\text{GD}}| \le 3.11 \times 10^{-15}$.

---

## 6. Learned Model Parameters & Coefficient Conversion

### Standardized vs. Original-Unit Coefficients

| Parameter | Feature Name | Standardized Weight ($\theta_j$) | Original-Unit Parameter ($\beta_j$) | Interpretation in Original Units |
| :---: | :--- | :---: | :---: | :--- |
| $\theta_0$ / $\beta_0$ | **Intercept (Bias)** | $+6.443165$ | $-851.834335$ | $\theta_0$: Expected price at feature means ($\mathbf{z}=\mathbf{0}$). $\beta_0$: Mathematical offset at origin ($\mathbf{x}=\mathbf{0}$). |
| $\theta_1$ / $\beta_1$ | **`Year`** | $+1.280878$ | $+0.425303$ | $+₹42,530$ per newer manufacturing year. |
| $\theta_2$ / $\beta_2$ | **`Present_Price`** | $+3.682669$ | $+0.414308$ | $+₹41,431$ per ₹1 Lakh showroom price (retention rate ~41.4%). |
| $\theta_3$ / $\beta_3$ | **`Kms_Driven`** | $-0.820082$ | $-0.00002956$ | $-₹2.96$ per km ($-₹29,561$ per 10,000 km). |
| $\theta_4$ / $\beta_4$ | **`Owner`** | $-0.494070$ | $-1.886109$ | $-₹1,88,611$ per additional previous owner. |
| $\theta_5$ / $\beta_5$ | **`Fuel_Type_Diesel`** | $+0.879063$ | $+1.900491$ | $+₹1,90,049$ premium over Petrol. |
| $\theta_6$ / $\beta_6$ | **`Fuel_Type_CNG`** | $-0.058788$ | $-0.525854$ | $-₹52,585$ difference relative to Petrol (2 training cars). |
| $\theta_7$ / $\beta_7$ | **`Seller_Type_Individual`**| $+0.337310$ | $+2.147317$ | $+₹2,14,732$ difference vs Dealer (4 training cars). |
| $\theta_8$ / $\beta_8$ | **`Transmission_Manual`** | $-0.673126$ | $-2.069518$ | $-₹2,06,952$ discount vs Automatic transmission. |

### Distinction Between Intercepts
- **$\theta_0 = +6.443165$ Lakhs:** In the standardized model, $\theta_0$ is the expected response when all standardized regressors are zero ($z_j = 0$), which corresponds to a car evaluated at the training sample means ($\bar{\text{Year}} \approx 2013.4$, $\bar{\text{Price}} \approx 10.72\text{ L}$, etc.).
- **$\beta_0 = -851.834335$ Lakhs:** In original physical units, $\beta_0$ is the intercept where all raw regressors $x_j = 0$. Because calendar year $0$ is physically outside the domain, $\beta_0$ has no physical meaning on its own; it serves strictly as an algebraic constant ($\beta_0 = \theta_0 - \sum \beta_j \mu_j$) allowing exact predictions directly from unscaled measurements.

### Mathematical Equivalence of Predictions
Conversion equations:
$$\beta_j = \frac{\theta_j}{\sigma_j}, \quad j = 1, \dots, 8$$
$$\beta_0 = \theta_0 - \sum_{j=1}^8 \frac{\theta_j \mu_j}{\sigma_j} = \theta_0 - \sum_{j=1}^8 \beta_j \mu_j$$

For any input $\mathbf{x}_{\text{raw}}$:
$$\hat{y} = \theta_0 + \sum_{j=1}^8 \theta_j \left(\frac{x_j - \mu_j}{\sigma_j}\right) \equiv \beta_0 + \sum_{j=1}^8 \beta_j x_j$$

Verified in code: $\max |\hat{y}_{\text{standardized}} - \hat{y}_{\text{original}}| \le 1.71 \times 10^{-13}$.

---

## 7. Model Evaluation Metrics

### Mean Squared Error (MSE)
$$\text{MSE} = \frac{1}{n} \sum_{i=1}^n (y_i - \hat{y}_i)^2$$
- Training MSE ($N=158$): $2.437154\text{ Lakhs}^2$
- Testing MSE ($N=40$): $5.134780\text{ Lakhs}^2$ ($\text{RMSE} \approx ₹2,26,601$)

### Coefficient of Determination ($R^2$)
$$R^2 = 1 - \frac{\text{SS}_{\text{res}}}{\text{SS}_{\text{tot}}} = 1 - \frac{\sum_{i=1}^n (y_i - \hat{y}_i)^2}{\sum_{i=1}^n (y_i - \bar{y})^2}$$
- Training $R^2$: $0.891222$ ($89.12\%$ variance explained)
- Testing $R^2$: $0.858295$ ($85.83\%$ variance explained)

*$R^2$ Statistical Clarification:* $R^2$ represents the proportion of total variation in vehicle resale prices explained by the linear combination of predictors relative to a naïve mean model ($\bar{y}$). It is an explained variance metric, not an accuracy percentage or bounded classification metric. High $R^2$ (0.858) demonstrates strong linear capture of dominant market depreciation dynamics.

---

## 8. Residual Analysis & Diagnostic Properties

Residuals $e_i = y_i - \hat{y}_i$ evaluated on the $N=40$ unseen test passenger cars:
1. **Mean Residual:** $\mu_e = -0.038898$ Lakhs (reflects empirical sample centering near zero on the test partition; a near-zero sample residual mean alone does not prove structural unbiasedness).
2. **Standard Deviation:** $\sigma_e = 2.265672$ Lakhs.
3. **Range:** $[-4.981783, +10.263999]$ Lakhs.
4. **Skewness:** $+2.203855$ (indicates substantial right-skew and departure from Normality, driven primarily by the high-value Toyota Fortuner test residual).
5. **Mean Squared Residual:** $\frac{1}{40}\sum e_i^2 = 5.134780\text{ Lakhs}^2$, matching reported Test MSE identically.

---

## 9. Population Suitability & Two-Wheeler Exclusion Rationale

The original 301-record CarDekho dataset contains **101 two-wheelers** (9 scooters and 92 motorcycles) that accounted for 33.55% of all records.
All 101 two-wheelers had:
- $100\%$ `Seller_Type = 'Individual'`
- Low prices (₹0.10L to ₹1.50L)
- High odometer readings relative to vehicle size

When a regression model is trained on this mixed population (Model B), the linear equation assigns a heavy artificial penalty to `Seller_Type_Individual` ($\beta_7 \approx -1.30\text{ Lakhs}$) because two-wheelers are cheap and individual, rather than because individual car sellers offer a discount.
Excluding two-wheelers restores the correct domain definition: **AutoValue is an authentic passenger car valuation model**.

---

## 10. Unconstrained Extrapolation & Non-Negativity Handling

Ordinary Least Squares regression fits an unconstrained affine hyperplane $\hat{y} \in (-\infty, \infty)$ over $\mathbb{R}^8$. Consequently, it lacks a floor at zero.
- **Segment Retention Behavior:** Vehicles with moderate-to-high showroom prices (e.g. ₹15–30 Lakhs) retain substantial positive value even after 12+ years and 1,50,000 km because the $+0.4143 \times \text{Present\_Price}$ term outweighs accumulated depreciation.
- **Low-End Extrapolation:** Conversely, budget cars with low showroom prices (e.g. Maruti Alto at ₹3.00 Lakhs) combined with older years (e.g. 2005) and high odometer readings extrapolate into negative numbers.
- **Authentic Engineering Decision:** Rather than artificially clipping outputs to zero or arbitrary thresholds (which would mask model behavior), the AutoValue application detects negative outputs ($\hat{y} < 0$), flags them transparently as *"Reliable valuation unavailable"*, and provides the complete mathematical waterfall showing the unconstrained figure.
