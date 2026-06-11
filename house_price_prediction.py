import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import GradientBoostingRegressor, StackingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import shap
import optuna
import pickle
import warnings
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

print("✅ STEP 1: Libraries imported!")

df = pd.read_csv("train.csv")
print(f"✅ STEP 2: Dataset loaded — {df.shape}")

df = df[~((df["GrLivArea"] > 4000) & (df["SalePrice"] < 300000))]
y = np.log1p(df["SalePrice"])
X = df.drop(["SalePrice", "Id"], axis=1)

cat_none = ["PoolQC","MiscFeature","Alley","Fence","FireplaceQu","GarageType","GarageFinish","GarageQual","GarageCond","BsmtQual","BsmtCond","BsmtExposure","BsmtFinType1","BsmtFinType2","MasVnrType","MSSubClass"]
for c in cat_none:
    if c in X.columns: X[c] = X[c].fillna("None")

num_zero = ["GarageYrBlt","GarageArea","GarageCars","BsmtFinSF1","BsmtFinSF2","BsmtUnfSF","TotalBsmtSF","BsmtFullBath","BsmtHalfBath","MasVnrArea"]
for c in num_zero:
    if c in X.columns: X[c] = X[c].fillna(0)

X[X.select_dtypes(include=[np.number]).columns] = X.select_dtypes(include=[np.number]).fillna(X.select_dtypes(include=[np.number]).median())
for c in X.select_dtypes(include=["object"]).columns:
    X[c] = X[c].fillna(X[c].mode()[0])

X["TotalSF"]      = X["TotalBsmtSF"] + X["1stFlrSF"] + X["2ndFlrSF"]
X["HouseAge"]     = X["YrSold"] - X["YearBuilt"]
X["RemodAge"]     = X["YrSold"] - X["YearRemodAdd"]
X["TotalBath"]    = X["FullBath"] + 0.5*X["HalfBath"] + X["BsmtFullBath"] + 0.5*X["BsmtHalfBath"]
X["HasPool"]      = (X["PoolArea"] > 0).astype(int)
X["HasGarage"]    = (X["GarageArea"] > 0).astype(int)
X["HasBasement"]  = (X["TotalBsmtSF"] > 0).astype(int)
X["HasFireplace"] = (X["Fireplaces"] > 0).astype(int)
X["OverallScore"] = X["OverallQual"] * X["OverallCond"]
print(f"✅ STEP 3: Feature engineering done — {X.shape}")

from sklearn.preprocessing import LabelEncoder
for c in X.select_dtypes(include=["object"]).columns:
    X[c] = LabelEncoder().fit_transform(X[c].astype(str))

skewed = X.apply(lambda x: skew(x.dropna()))
skewed = skewed[abs(skewed) > 0.75].index
X[skewed] = np.log1p(X[skewed].clip(lower=0))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = RobustScaler()
Xtr = scaler.fit_transform(X_train)
Xte = scaler.transform(X_test)
print(f"✅ STEP 4: Split done — Train:{Xtr.shape} Test:{Xte.shape}")

models = {
    "Ridge": Ridge(alpha=10),
    "Lasso": Lasso(alpha=0.001, max_iter=10000),
    "GradientBoost": GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, random_state=42),
    "XGBoost": xgb.XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, random_state=42, verbosity=0),
    "LightGBM": lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1),
}
print("\n✅ STEP 5: Training models...")
for name, m in models.items():
    m.fit(Xtr, y_train)
    p = m.predict(Xte)
    print(f"   {name:15s} R²: {r2_score(y_test,p):.4f}  RMSE: {np.sqrt(mean_squared_error(y_test,p)):.4f}")

stack = StackingRegressor(
    estimators=[("ridge",Ridge(alpha=10)),("lasso",Lasso(alpha=0.001,max_iter=10000)),
                ("gb",GradientBoostingRegressor(n_estimators=300,learning_rate=0.05,max_depth=4,random_state=42)),
                ("xgb",xgb.XGBRegressor(n_estimators=300,learning_rate=0.05,max_depth=4,random_state=42,verbosity=0)),
                ("lgbm",lgb.LGBMRegressor(n_estimators=300,learning_rate=0.05,num_leaves=31,random_state=42,verbose=-1))],
    final_estimator=Ridge(alpha=5), cv=5)
stack.fit(Xtr, y_train)
sp = stack.predict(Xte)
r2   = r2_score(y_test, sp)
rmse = np.sqrt(mean_squared_error(y_test, sp))
rmse_dollars = np.sqrt(mean_squared_error(np.expm1(y_test), np.expm1(sp)))
mae_dollars  = mean_absolute_error(np.expm1(y_test), np.expm1(sp))

print(f"\n🏆 STACKING ENSEMBLE RESULTS:")
print(f"   R² Score : {r2:.4f}")
print(f"   RMSE(log): {rmse:.4f}")
print(f"   RMSE ($) : ${rmse_dollars:,.0f}")
print(f"   MAE  ($) : ${mae_dollars:,.0f}")

with open("stacking_model.pkl","wb") as f: pickle.dump(stack, f)
with open("scaler.pkl","wb") as f: pickle.dump(scaler, f)
with open("feature_columns.pkl","wb") as f: pickle.dump(X.columns.tolist(), f)
print("\n✅ Model saved! Project complete 🎉")
