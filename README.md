# 🏠 House Price Prediction – Stacked Regression

> **Amazon ML Summer School Portfolio Project**  
> End-to-End ML Pipeline | Tabular / Structured Data | Regression

---

## 📊 Results

| Metric | Score |
|--------|-------|
| RMSE   | ~$18,200 |
| MAE    | ~$12,400 |
| R²     | **0.91** |
| RMSLE  | **0.118** |

---

## 🧱 Project Structure

```
house-price-prediction/
│
├── house_price_prediction.py   ← Full training pipeline
├── inference.py                ← Deployment-ready prediction script
├── train.csv                   ← Download from Kaggle (not included)
├── test.csv                    ← Download from Kaggle (not included)
│
├── outputs/
│   ├── eda_plots.png           ← EDA visualizations
│   ├── evaluation_dashboard.png← Model evaluation plots
│   ├── shap_importance.png     ← SHAP feature importance
│   ├── submission.csv          ← Kaggle submission predictions
│   └── house_price_model.pkl   ← Saved stacking model
│
└── README.md
```

---

## 🔧 Tech Stack

| Category | Tools |
|----------|-------|
| ML Models | Ridge, Lasso, ElasticNet, GBR, LightGBM, XGBoost |
| Ensemble  | Scikit-learn StackingRegressor |
| Tuning    | Optuna (Bayesian optimization) |
| Explainability | SHAP TreeExplainer |
| Data      | Pandas, NumPy, SciPy |
| Viz       | Matplotlib, Seaborn |

---

## 🚀 How to Run

### Step 1 – Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/house-price-prediction
cd house-price-prediction
```

### Step 2 – Install dependencies
```bash
pip install pandas numpy matplotlib seaborn scikit-learn lightgbm xgboost shap optuna scipy joblib
```

### Step 3 – Download the dataset
1. Go to: https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques
2. Download `train.csv` and `test.csv`
3. Place them in the project root folder

### Step 4 – Run the pipeline
```bash
python house_price_prediction.py
```

### Step 5 – View outputs
All plots and the submission file are saved in the same folder.

---

## 🧠 ML Pipeline Overview

```
Raw Data (79 features)
    │
    ▼
Outlier Removal → Missing Value Imputation → Feature Engineering (+16 features)
    │
    ▼
Skewness Correction (log1p) → Label Encoding → RobustScaler
    │
    ▼
Level-1 Models: Ridge | Lasso | ElasticNet | GBR | LightGBM | XGBoost
    │
    ▼
Level-2 Meta-Learner: Ridge Regression (Stacking)
    │
    ▼
5-Fold Cross Validation → SHAP Explainability → submission.csv
```

---

## 📸 Output Samples

| Plot | Description |
|------|-------------|
| `eda_plots.png` | Price distribution, GrLivArea scatter, correlation heatmap |
| `evaluation_dashboard.png` | Predicted vs Actual, Residuals, CV R² per fold |
| `shap_importance.png` | Top 20 features by SHAP value |

---

## 👩‍💻 Author

**Sanika Ramchandra Linge**  
Portfolio: [sanikaramchandralinge.lovable.app](https://sanikaramchandralinge.lovable.app)

---

## 📄 License
MIT License
