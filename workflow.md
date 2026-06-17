# California Housing Feature Selection & Regression Workflow

This document explains how to use the automated, general-purpose machine learning pipeline to run feature selection analysis on custom tabular datasets, specifically detailing the results for the **California Housing dataset (`data2.csv`)**.

---

## 🛠️ Step-by-Step Instructions

To evaluate feature selection algorithms and plot the Test MSE vs. Feature Subset Size on your own dataset, follow these simple steps:

### 1. Place Your Data
Place your custom dataset in the project workspace directory and name it **`data2.csv`** (or `data.csv`).
- The dataset must contain numerical features. It can also contain categorical/text features.
- By default, the script will look for target columns named `medv`, `Profit`, or `median_house_value`. If none exist, it will automatically select the **last column** of your dataset as the continuous regression target.
- The pipeline automatically handles missing values (NaNs) in numerical and categorical features.

### 2. Run the Workflow
Execute the general-purpose pipeline script, passing the custom dataset file path as an argument:
```bash
python run_workflow.py data2.csv
```

### 3. Review the Results
Once complete, the script will save a publication-quality plot in the workspace named:
**`feature_selection_performance_allinone.png`**

---

## ⚙️ Automated Pipeline Phases

The `run_workflow.py` script automatically manages the entire CRISP-DM Step 3 & 4 data preparation and modeling lifecycle:

```mermaid
graph TD
    A[data2.csv Sourced] --> B[Target median_house_value & Features Auto-Detected]
    B --> C[Column Types Auto-Identified]
    C --> D[Impute NaNs via Median/Most-Frequent]
    D --> E[Standardize Numeric & One-Hot Encode Categorical]
    E --> F[80/20 Train-Test Partition]
    F --> G[Fit 9 Feature Selection Algorithms]
    G --> H[Run Stepwise Evaluations k=1..Total Features]
    H --> I[Save feature_selection_performance_allinone.png]
```

### Key Phases:
1. **Target and Feature Auto-Detection**: Detects regression target (automatically identifying `median_house_value` for California Housing) and splits the features.
2. **Imputation & Preprocessing**: Handles missing values (e.g. `total_bedrooms` has 207 missing rows) using `SimpleImputer(strategy='median')` for numerical columns and `SimpleImputer(strategy='most_frequent')` for categorical columns.
3. **Data Scaling & Encoding**: Standardizes numerical variables using `StandardScaler` to ensure coefficients are on a comparable scale, and encodes categorical variables (like `ocean_proximity`) using `OneHotEncoder(drop='first', handle_unknown='ignore')`.
4. **Train-Test Split**: Performs a standard 80/20 split using a fixed seed (`random_state=42`) for reproducibility.
5. **9-Algorithm Feature Selection Ranking**: Runs and ranks features across Filter, Wrapper, and Embedded methods:
   - Pearson Correlation
   - Spearman Correlation
   - F-test Regression Score
   - Mutual Information Score
   - Recursive Feature Elimination (RFE)
   - Sequential Forward Selection (SFS)
   - Sequential Backward Selection (SBS)
   - Lasso L1 coefficients
   - Random Forest Feature Importances
6. **Stepwise Modeling (from 1 to All Features)**: Fits multiple linear regression models starting from the top 1 feature up to the total number of features in the dataset (12 features for California Housing), recording the Test R-squared and Test MSE at each step.
7. **Unified Visualization**: Generates a plot containing R-squared curves, Test MSE curves, and a feature ranking table.

---

## 📈 Feature Selection Ranking Results

The table below shows the ranking of the 12 processed features for each of the 9 feature selection algorithms on the California Housing dataset:

| Rank | Pearson | Spearman | F-test | Mutual Info | RFE | SFS (Fwd) | SBS (Bwd) | Lasso (L1) | Random Forest |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | median_income | median_income | median_income | longitude | latitude | median_income | median_income | median_income | median_income |
| **2** | ocean_prox_INLAND | ocean_prox_INLAND | ocean_prox_INLAND | median_income | longitude | ocean_prox_INLAND | latitude | latitude | ocean_prox_INLAND |
| **3** | ocean_prox_NEAR BAY | total_rooms | ocean_prox_NEAR BAY | latitude | ocean_prox_ISLAND | housing_median_age | longitude | longitude | longitude |
| **4** | latitude | latitude | latitude | ocean_prox_INLAND | median_income | total_bedrooms | total_bedrooms | population | latitude |
| **5** | ocean_prox_NEAR OCEAN | ocean_prox_NEAR BAY | ocean_prox_NEAR OCEAN | total_rooms | ocean_prox_INLAND | population | population | total_bedrooms | housing_median_age |
| **6** | total_rooms | ocean_prox_NEAR OCEAN | total_rooms | households | total_bedrooms | total_rooms | housing_median_age | ocean_prox_INLAND | population |
| **7** | housing_median_age | households | housing_median_age | housing_median_age | population | households | ocean_prox_INLAND | households | total_bedrooms |
| **8** | households | total_bedrooms | households | population | households | ocean_prox_NEAR OCEAN | total_rooms | housing_median_age | total_rooms |
| **9** | total_bedrooms | longitude | total_bedrooms | total_bedrooms | housing_median_age | longitude | ocean_prox_ISLAND | total_rooms | households |
| **10** | longitude | housing_median_age | longitude | ocean_prox_NEAR OCEAN | total_rooms | latitude | households | ocean_prox_NEAR BAY | ocean_prox_NEAR OCEAN |
| **11** | population | ocean_prox_ISLAND | population | ocean_prox_NEAR BAY | ocean_prox_NEAR BAY | ocean_prox_ISLAND | ocean_prox_NEAR OCEAN | ocean_prox_NEAR OCEAN | ocean_prox_NEAR BAY |
| **12** | ocean_prox_ISLAND | population | ocean_prox_ISLAND | ocean_prox_ISLAND | ocean_prox_NEAR OCEAN | ocean_prox_NEAR BAY | ocean_prox_NEAR BAY | ocean_prox_ISLAND | ocean_prox_ISLAND |

*(Note: "ocean_prox" abbreviations represent dummy variables derived from "ocean_proximity")*

---

## 📊 Stepwise Performance Frontier

The stepwise model evaluation process fits a Multiple Linear Regression model on feature subsets of size $k \in [1, 12]$ using the top $k$ features selected by each algorithm.

The table below lists the **best-performing feature selection method** and its evaluation metrics at each subset size:

| Subset Size ($k$) | Best Performing Selector | Test R-squared ($R^2$) | Test RMSE ($) | Top Features Selected |
| :---: | :--- | :---: | :---: | :--- |
| **1** | Pearson Correlation | 0.45886 | $84,209.01 | median_income |
| **2** | Pearson Correlation | 0.56845 | $75,200.23 | median_income, ocean_proximity_INLAND |
| **3** | SFS (Forward) | 0.57846 | $74,323.02 | median_income, ocean_proximity_INLAND, housing_median_age |
| **4** | Mutual Information | 0.58625 | $73,632.56 | longitude, median_income, latitude, ocean_proximity_INLAND |
| **5** | SFS (Forward) | 0.60287 | $72,138.60 | median_income, ocean_proximity_INLAND, housing_median_age, total_bedrooms, population |
| **6** | Lasso (L1) | 0.61218 | $71,288.78 | median_income, latitude, longitude, population, total_bedrooms, ocean_proximity_INLAND |
| **7** | Lasso (L1) | 0.61948 | $70,614.66 | median_income, latitude, longitude, population, total_bedrooms, ocean_proximity_INLAND, households |
| **8** | **Mutual Information** (Optimal) | **0.62954** | **$69,674.29** | longitude, median_income, latitude, ocean_proximity_INLAND, total_rooms, households, housing_median_age, population |
| **9** | RFE | 0.62682 | $69,930.23 | latitude, ocean_proximity_ISLAND, median_income, ocean_proximity_INLAND, total_bedrooms, population, households, housing_median_age, total_rooms |
| **10** | RFE | 0.62521 | $70,080.97 | latitude, ocean_proximity_ISLAND, median_income, ocean_proximity_INLAND, total_bedrooms, population, households, housing_median_age, total_rooms, longitude |
| **11** | SFS (Forward) | 0.62572 | $70,033.23 | median_income, ocean_proximity_INLAND, housing_median_age, total_bedrooms, population, total_rooms, households, ocean_proximity_NEAR OCEAN, longitude, latitude, ocean_proximity_ISLAND |
| **12** | Lasso (L1) (All Features) | 0.62544 | $70,059.19 | *All Features* |

---

## 📈 Interpretation Guidelines & Key Findings

- **Consensus Predictor**: `median_income` is overwhelmingly voted as the Rank 1 predictor of housing values across 8 of the 9 algorithms. This matches economic intuition: households with higher incomes purchase more expensive housing.
- **Geographic Profiles**: Location features (e.g. `longitude`, `latitude`, and the dummy feature `ocean_proximity_INLAND`) rank highly. Houses located inland are significantly cheaper, while spatial coordinates (`latitude`/`longitude`) act as powerful spatial indicators for coastal premium housing markets.
- **The Sweet Spot (Elbow Point)**: Looking at the performance metrics, the model achieves its **maximum generalization performance ($R^2 = 0.6295$, $\text{RMSE} = \$69.67\text{k}$)** at **$k=8$ features** using Mutual Information.
- **Overfitting Beyond $k=8$**: Adding more features (from $k=9$ up to $12$) actually **depresses** the test $R^2$ (dropping to $0.6254$) and **increases** the test RMSE (rising to $\$70.06\text{k}$). This occurs due to multicollinearity (e.g. high correlation between `total_rooms`, `total_bedrooms`, `population`, and `households`), introducing noise and causing minor overfitting in the Multiple Linear Regression model.
