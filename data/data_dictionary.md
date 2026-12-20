# CarDekho Used Car Price Dataset - Data Dictionary (Model D: Passenger Cars Only)

**Project Title:** Price Predictor using Linear Regression from Scratch  
**Student:** Swapnil Gaur | Roll No: 57  
**Course:** Mathematical Foundations with Python (MCA Mini Project 9)  

---

## 1. Dataset Origin & Licensing

- **Dataset Name:** CarDekho Used Car Dataset (`car data.csv`)
- **Primary Source:** Kaggle (`nehalbirla/vehicle-dataset-from-cardekho`)
- **Direct Public URL:** `https://raw.githubusercontent.com/amankharwal/Website-data/master/car%20data.csv`
- **Mirror Source:** `https://raw.githubusercontent.com/nehalbirla/Vehicle-dataset-from-cardekho/master/car%20data.csv`
- **Licensing:** CC0: Public Domain (Open Database for research, educational, and academic use)
- **Raw File Location:** `data/raw_cardekho.csv` (301 records, preserved completely untouched)
- **Cleaned File Location:** `data/cleaned_cardekho.csv` (198 passenger car records)

---

## 2. Dataset Composition Audit & Two-Wheeler Exclusion

The application *AutoValue* is specifically designed as a passenger car valuation engine. An exhaustive audit of all 98 unique vehicle model names in the raw dataset revealed a significant population mixture:

1. **Two-Wheelers (101 raw records, 33.55% of raw data):**
   - **Scooters (7 models, 9 records):** `Activa 3g` (2), `Activa 4g` (1), `Honda Activa 125` (1), `Honda Activa 4G` (2), `Suzuki Access 125` (1), `TVS Jupyter` (1), `TVS Wego` (1).
   - **Motorcycles (54 models, 92 records):** Bajaj Avenger/Discover/Dominar/Pulsar (25), Hero Splendor/Passion/Extreme/Glamour (17), Honda CB/CBR/Dream Yuga/Karizma (15), KTM Duke/RC, Hyosung, Mahindra Mojo, UM Renegade (10), Royal Enfield Classic/Thunderbird/Bullet (21), TVS Apache/Sport (4), Yamaha FZ/Fazer (7).
   - All 101 two-wheelers are 100% Petrol, 100% listed by `Individual` sellers, and 91% Manual / 9% Automatic.
2. **Passenger Cars (200 raw records, 66.45% of raw data):**
   - 37 unique car models across hatchbacks, sedans, SUVs, and MPVs (e.g. Maruti Alto, Swift, Dzire, Baleno, Ciaz, Ertiga, SX4; Hyundai i10, i20, Verna, Creta, Elantra; Honda Brio, Amaze, City, Jazz; Toyota Innova, Fortuner, Corolla Altis, Land Cruiser).
3. **Duplicate Passenger Car Records (2 records removed):**
   - Row 17: `ertiga` (2016, 7.75L, 10.79L, 43,000 km, Diesel, Dealer, Manual, 0)
   - Row 93: `fortuner` (2015, 23.00L, 30.61L, 40,000 km, Diesel, Dealer, Automatic, 0)
4. **Final Cleaned Passenger Car Population:** **198 records** across 8 feature/target columns.

---

## 3. Selected Feature and Target Dictionary

The model uses 8 features (4 numerical features and 4 binary indicator features derived via deterministic one-hot encoding of 3 categorical features):

| Column Name | Description | Data Type | Unit / Levels | Variable Type | Role in Model | Reference Category |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Year`** | Manufacturing year of the car | Integer (`int64`) | Year (2003–2018) | Numerical Feature | $x_1$ | — |
| **`Present_Price`** | Ex-showroom catalog price when new | Float (`float64`) | Lakhs INR (₹ 1,00,000) | Numerical Feature | $x_2$ | — |
| **`Kms_Driven`** | Total cumulative distance driven | Integer (`int64`) | Kilometers (km) | Numerical Feature | $x_3$ | — |
| **`Owner`** | Number of previous distinct owners | Integer (`int64`) | Count (0, 1, 3) | Numerical Feature | $x_4$ | — |
| **`Fuel_Type_Diesel`** | Fuel indicator: Diesel engine | Binary (`float64`) | 1 if Diesel, 0 otherwise | Categorical Dummy | $x_5$ | `Petrol` |
| **`Fuel_Type_CNG`** | Fuel indicator: Compressed Natural Gas | Binary (`float64`) | 1 if CNG, 0 otherwise | Categorical Dummy | $x_6$ | `Petrol` |
| **`Seller_Type_Individual`**| Seller indicator: Individual seller | Binary (`float64`) | 1 if Individual, 0 if Dealer | Categorical Dummy | $x_7$ | `Dealer` |
| **`Transmission_Manual`** | Transmission indicator: Manual | Binary (`float64`) | 1 if Manual, 0 if Automatic | Categorical Dummy | $x_8$ | `Automatic` |
| **`Selling_Price`** | Actual resale transaction price | Float (`float64`) | Lakhs INR (₹ 1,00,000) | Numerical Target | $y$ | — |

### Reference Categories for Categorical Features (Avoids Multicollinearity)
1. **`Fuel_Type`** (3 levels: Petrol, Diesel, CNG): Reference is **`Petrol`** (dominant category: 67.7% of training cars). Indicators: `Fuel_Type_Diesel` ($x_5$), `Fuel_Type_CNG` ($x_6$).
2. **`Seller_Type`** (2 levels: Dealer, Individual): Reference is **`Dealer`** (97.5% of training cars). Indicator: `Seller_Type_Individual` ($x_7$).
3. **`Transmission`** (2 levels: Automatic, Manual): Reference is **`Automatic`** (12.0% of training cars). Indicator: `Transmission_Manual` ($x_8$).

*Rank and Dummy Variable Trap Clarification:* Dropping one indicator column per categorical feature eliminates exact collinearity with the bias column (the dummy variable trap). However, guaranteeing full rank ($\text{rank} = 9$) also requires that all retained categories have non-zero representation in the sample and exhibit no other linear dependencies. In our 158-car training set, all categories have positive counts and $\mathbf{X}^T\mathbf{X}$ is strictly full rank.

---

## 4. Train-Test Split and Standardization Decisions

1. **Train / Test Split:**
   - Evaluated using 80/20 train/test split with fixed random seed 42.
   - Cleaned passenger car records: $N = 198$.
   - **Training Set:** 158 passenger cars (79.80%).
   - **Test Set:** 40 passenger cars (20.20%).
   - Zero index overlap: $\text{Indices}(\text{Train}) \cap \text{Indices}(\text{Test}) = \emptyset$.
2. **Physical Range & Sanity Verification:**
   - `Year`: 2003 to 2018.
   - `Present_Price`: Minimum ₹2.28 Lakhs (Maruti 800), Maximum ₹92.6 Lakhs (Toyota Land Cruiser).
   - `Selling_Price`: Minimum ₹0.35 Lakhs, Maximum ₹35.0 Lakhs.
   - `Kms_Driven`: Minimum 500 km, Maximum 197,176 km.
   - `Owner`: Count of 0 (193 records), 1 (4 records), 3 (1 record).
3. **Feature Standardization & Intercept Distinction:**
   - Features ($X$) are standardized using Z-score scaling: $X_{\text{scaled}} = \frac{X - \mu_{\text{train}}}{\sigma_{\text{train}}}$.
   - Parameters $\mu_{\text{train}}$ and $\sigma_{\text{train}}$ are computed strictly on the training partition ($N=158$) and reused for testing ($N=40$).
   - Standardized Intercept $\theta_0 = 6.443165\text{ Lakhs}$: expected selling price when all features equal sample means ($z_j = 0$).
   - Original-units Intercept $\beta_0 = -851.834335\text{ Lakhs}$: algebraic offset when unscaled features equal zero ($x_j = 0$).
   - The target variable `Selling_Price` is left in original Lakhs INR.

---

## 5. Media & Assets Attribution

- **Hero Photograph (`assets/hero_car.jpg`):**
  - Source: Unsplash (Photo ID `1555215695-3004980ad54e` by Campbell).
  - License: Unsplash Free License (Commercial and personal use permitted; redistribution allowed).
