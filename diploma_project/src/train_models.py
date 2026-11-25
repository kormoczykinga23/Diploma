import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from xgboost import XGBRegressor

from diploma_project.src.preprocessing import data_import_preprocessing, feature_engineering

FEATURE_SET = 3
ERROR_THRESHOLDS = [40, 50, 60, 70]


def nasa_score(y_true, y_pred):
    d = np.asarray(y_pred) - np.asarray(y_true)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


df = data_import_preprocessing("../data/data_raw/train_FD002.txt")
df = feature_engineering(df, FEATURE_SET).dropna()

max_cycles = df.groupby("engine_ID")["time_in_cycles"].max()
df["RUL"] = df["engine_ID"].map(max_cycles) - df["time_in_cycles"]

X = df.drop(columns=["RUL", "engine_ID"])
y = df["RUL"]
groups = df["engine_ID"]
cv = GroupKFold(n_splits=5)

df_test = data_import_preprocessing("../data/data_raw/test_FD002.txt")
df_test = feature_engineering(df_test, FEATURE_SET).dropna()
test_last = df_test.groupby("engine_ID").tail(1)
X_test = test_last[X.columns]
y_test = pd.read_csv("../data/data_raw/RUL_FD002.txt", sep=r"\s+", header=None)[0].to_numpy()

assert len(X_test) == len(y_test), "A tesztmotorok és a RUL-címkék száma eltér"

models = {
    "Lineáris regresszió": Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
    "Random Forest": RandomForestRegressor(n_estimators=300, max_depth=10, min_samples_split=2,
                                           min_samples_leaf=5, random_state=42),
    "XGBoost": XGBRegressor(n_estimators=200, max_depth=7, learning_rate=0.05,
                            subsample=1.0, colsample_bytree=0.8, random_state=42),
}

results = []
test_predictions = {}
direction_results = []

for name, model in models.items():
    fold_mae = -cross_val_score(model, X, y, cv=cv, groups=groups, scoring="neg_mean_absolute_error")

    model.fit(X, y)
    train_pred = model.predict(X)
    test_pred = model.predict(X_test)
    test_predictions[name] = test_pred
    abs_err = np.abs(y_test - test_pred)

    row = {
        "Modell": name,
        "CV MAE átlag": fold_mae.mean(),
        "CV MAE szórás": fold_mae.std(),
        "Tanítási MAE": mean_absolute_error(y, train_pred),
        "Tanítási RMSE": root_mean_squared_error(y, train_pred),
        "Teszt MAE": mean_absolute_error(y_test, test_pred),
        "Teszt RMSE": root_mean_squared_error(y_test, test_pred),
        "NASA score": nasa_score(y_test, test_pred),
        "Negatív becslések": int((test_pred < 0).sum()),
    }
    for t in ERROR_THRESHOLDS:
        row[f"Hiba > {t}"] = int((abs_err > t).sum())
    results.append(row)
    signed_err = test_pred - y_test
    direction_results.append({
        "Modell": name,
        "Hiba > 40": int((abs_err > 40).sum()),
        "Túlbecslés > 40": int((signed_err > 40).sum()),
        "Alulbecslés > 40": int((signed_err < -40).sum()),
    })

    print(f"\n{name} – foldonkénti MAE: {np.round(fold_mae, 2)}")

results_df = pd.DataFrame(results).round(2)
print(f"\nEredmények – {FEATURE_SET}. jellemzőkészlet")
print(results_df.to_string(index=False))
results_df.to_csv(f"../results/tables/model_results_set{FEATURE_SET}.csv", index=False)

direction_df = pd.DataFrame(direction_results)
print(f"\nA 40 ciklust meghaladó hibák iránya – {FEATURE_SET}. jellemzőkészlet")
print(direction_df.to_string(index=False))
direction_df.to_csv(f"../results/tables/error_direction_set{FEATURE_SET}.csv", index=False)

pred_df = pd.DataFrame({"Valós_RUL": y_test, **test_predictions})
pred_df.to_csv(f"../results/tables/test_predictions_set{FEATURE_SET}.csv", index=False)

linear_model = models["Lineáris regresszió"].named_steps["model"]
importances = {
    "Lineáris regresszió (|együttható|)": pd.Series(np.abs(linear_model.coef_), index=X.columns),
    "Random Forest": pd.Series(models["Random Forest"].feature_importances_, index=X.columns),
    "XGBoost": pd.Series(models["XGBoost"].feature_importances_, index=X.columns),
}
for name, imp in importances.items():
    print(f"\n{name} – 10 legfontosabb változó")
    print(imp.sort_values(ascending=False).head(10).round(4).to_string())