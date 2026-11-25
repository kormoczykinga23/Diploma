import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from preprocessing import data_import_preprocessing, SELECTED_SENSORS

df = data_import_preprocessing("../data/data_raw/train_FD002.txt")
df["RUL"] = df.groupby("engine_ID")["time_in_cycles"].transform("max") - df["time_in_cycles"]

X = df.drop(columns=["engine_ID", "RUL"])
y = df["RUL"]
groups = df["engine_ID"]
sensors = [c for c in X.columns if c.startswith("sensor_")]

rows = []
for fold, (tr, _) in enumerate(GroupKFold(n_splits=5).split(X, y, groups), 1):
    Xtr, ytr = X.iloc[tr], y.iloc[tr]

    lr = Pipeline([("scaler", StandardScaler()), ("lr", LinearRegression())]).fit(Xtr, ytr)
    lr_imp = pd.Series(np.abs(lr.named_steps["lr"].coef_), index=X.columns)[sensors]

    rf = RandomForestRegressor(n_estimators=300, max_depth=10, min_samples_split=2,
                               min_samples_leaf=5, random_state=42, n_jobs=-1).fit(Xtr, ytr)
    rf_imp = pd.Series(rf.feature_importances_, index=X.columns)[sensors]

    xgb = XGBRegressor(n_estimators=200, max_depth=7, learning_rate=0.05, subsample=1.0,
                       colsample_bytree=0.8, random_state=42, n_jobs=-1).fit(Xtr, ytr)
    xgb_imp = pd.Series(xgb.feature_importances_, index=X.columns)[sensors]

    rows.append({
        "Fold": fold,
        "LR top 3": ", ".join(lr_imp.nlargest(3).index),
        "RF top 4": ", ".join(rf_imp.nlargest(4).index),
        "XGB top 4": ", ".join(xgb_imp.nlargest(4).index),
    })

result = pd.DataFrame(rows)
print(result.to_string(index=False))
print("Eredetileg kiválasztott:", SELECTED_SENSORS)
result.to_csv("feature_selection_stability.csv", index=False)