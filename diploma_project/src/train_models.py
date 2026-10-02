import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold, cross_val_score, GridSearchCV
from xgboost import XGBRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

from diploma_project.src.preprocessing import data_import_preprocessing, feature_engineering

df = data_import_preprocessing("../data/data_raw/train_FD002.txt")
#df = feature_engineering(df)
df = df.dropna()

max_cycles = df.groupby("engine_ID")["time_in_cycles"].max()
df["RUL"] = df["engine_ID"].map(max_cycles) - df["time_in_cycles"]

groups = df["engine_ID"]
cv = GroupKFold(n_splits=5)
y = df["RUL"]
X = df.drop(columns=["RUL","engine_ID"])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# sensor = "sensor_14"
# for sensor in ["sensor_14", "sensor_5"]:
#     original_value = X[sensor].iloc[0]
#     mean = X[sensor].mean()
#     std = X[sensor].std(ddof=0)
#     standardized_value = (original_value - mean) / std
#
#     print("\n", sensor)
#     print("Eredeti érték (x):", original_value)
#     print("Átlag (μ):", mean)
#     print("Szórás (σ):", std)
#     print("Standardizált érték (z):", standardized_value)

linear_model = LinearRegression()
linear_model.fit(X_scaled, y)
linear_predictions = linear_model.predict(X_scaled)
linear_regression_mae = mean_absolute_error(y, linear_predictions)
linear_regression_rmse = root_mean_squared_error(y, linear_predictions)

print("Linear Regression")
print("Mean Absolute Error:", linear_regression_mae)
print("Root Mean Squared Error:", linear_regression_rmse)
linear_regression_results = pd.DataFrame({"Számolt_RUL": y.values,"Prediktált_RUL": linear_predictions})
print(linear_regression_results.tail(10))

random_forest_regressor = RandomForestRegressor(
    random_state=42,
    n_jobs=1
)

rf_param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [5, 10],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [2, 5]
}

rf_grid_search = GridSearchCV(
    estimator=random_forest_regressor,
    param_grid=rf_param_grid,
    cv=cv,
    scoring="neg_mean_absolute_error",
    n_jobs=-1,
    verbose=1
)

rf_grid_search.fit(X, y, groups=groups)

print("\nRandom Forest - Best parameters:")
print(rf_grid_search.best_params_)

print("Random Forest - Best CV MAE:")
print(-rf_grid_search.best_score_)

random_forest_regressor = rf_grid_search.best_estimator_

random_forest_regressor_predictions = random_forest_regressor.predict(X)
random_forest_regressor_mae = mean_absolute_error(y, random_forest_regressor_predictions)
random_forest_regressor_rmse = root_mean_squared_error(y, random_forest_regressor_predictions)

print("Random Forest Regressor")
print("Mean Absolute Error:", random_forest_regressor_mae)
print("Root Mean Squared Error:", random_forest_regressor_rmse)
random_forest_results = pd.DataFrame({"Számolt_RUL": y.values,"Prediktált_RUL": random_forest_regressor_predictions})
print(random_forest_results.tail(10))

xGBoost_regressor = XGBRegressor(random_state=42,n_jobs=1)

xgb_param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [5, 10],
    "learning_rate": [0.05, 0.1],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0]
}

xgb_grid_search = GridSearchCV(
    estimator=xGBoost_regressor,
    param_grid=xgb_param_grid,
    cv=cv,
    scoring="neg_mean_absolute_error",
    n_jobs=-1,
    verbose=1
)

xgb_grid_search.fit(X, y, groups=groups)

print("\nXGBoost - Best parameters:")
print(xgb_grid_search.best_params_)

print("XGBoost - Best CV MAE:")
print(-xgb_grid_search.best_score_)

xGBoost_regressor = xgb_grid_search.best_estimator_
cv_mae = -xgb_grid_search.best_score_
print("XGBoost GroupKFold CV MAE:", cv_mae)

xGBoost_regressor_predictions = xGBoost_regressor.predict(X)
xGBoost_mae = mean_absolute_error(y, xGBoost_regressor_predictions)
xGBoost_regressor_rmse = root_mean_squared_error(y, xGBoost_regressor_predictions)

xGBoost_results = pd.DataFrame({"Számolt_RUL": y.values,"Prediktált_RUL": xGBoost_regressor_predictions})
print("XGBoost Regressor")
print("Mean Absolute Error:", xGBoost_mae)
print("Root Mean Squared Error:", xGBoost_regressor_rmse)
print(xGBoost_results.tail(10))

df_test = data_import_preprocessing("../data/data_raw/test_FD002.txt")
#df_test = feature_engineering(df_test)
df_test = df_test.dropna()
test_last = df_test.groupby("engine_ID").tail(1)

X_test = test_last[X.columns]
X_test_scaled = scaler.transform(X_test)
y_test = pd.read_csv("../data/data_raw/RUL_FD002.txt", sep=r"\s+", header=None)
y_test.columns = ["RUL"]

linear_predictions_test = linear_model.predict(X_test_scaled)
linear_regression_test_mae = mean_absolute_error(y_test["RUL"], linear_predictions_test)
linear_regression_test_rmse = root_mean_squared_error(y_test["RUL"], linear_predictions_test)

print("Linear Regression")
print("Mean Absolute Error:", linear_regression_test_mae)
print("Root Mean Squared Error:", linear_regression_test_rmse)

linear_regression_test_results = pd.DataFrame({"Valós_RUL": y_test["RUL"].values,"Prediktált_RUL": linear_predictions_test})
print(linear_regression_test_results.tail(10))

random_forest_regressor_test_predictions = random_forest_regressor.predict(X_test)
random_forest_test_mae = mean_absolute_error(y_test["RUL"], random_forest_regressor_test_predictions)
random_forest_test_rmse = root_mean_squared_error(y_test["RUL"], random_forest_regressor_test_predictions)
random_forest_test_results = pd.DataFrame({"Valós_RUL": y_test["RUL"].values,"Prediktált_RUL": random_forest_regressor_test_predictions})
print("Random Forest Regressor")
print("Mean Absolute Error:", random_forest_test_mae)
print("Root Mean Squared Error:", random_forest_test_rmse)
print(random_forest_test_results.tail(10))

xGBoost_regressor_test_predictions = xGBoost_regressor.predict(X_test)
xGBoost_regressor_test_mae = mean_absolute_error(y_test["RUL"], xGBoost_regressor_test_predictions)
xGBoost_regressor_test_rmse = root_mean_squared_error(y_test["RUL"], xGBoost_regressor_test_predictions)
xGBoost_regressor_test_results = pd.DataFrame({"Valós_RUL": y_test["RUL"].values, "Prediktált_RUL": xGBoost_regressor_test_predictions})
print("XGBoost Regressor")
print("Mean Absolute Error:", xGBoost_regressor_test_mae)
print("Root Mean Squared Error:", xGBoost_regressor_test_rmse)
print(xGBoost_regressor_test_results.tail(10))

linear_feature_importance = pd.DataFrame({ "Feature": X.columns,"Coefficient": linear_model.coef_,"Absolute_Coefficient": np.abs(linear_model.coef_)})
linear_feature_importance = linear_feature_importance.sort_values(by="Absolute_Coefficient",ascending=False)
print("\nLinear Regression Coefficients:")
print(linear_feature_importance.head(20))

feature_importance_rf = pd.DataFrame({"Feature": X.columns, "Importance": random_forest_regressor.feature_importances_})
feature_importance_rf = feature_importance_rf.sort_values(by="Importance", ascending=False)
print("\nRandom Forest Feature Importance:")
print(feature_importance_rf.head(20))

feature_importance_xgb = pd.DataFrame({"Feature": X.columns,"Importance": xGBoost_regressor.feature_importances_})
feature_importance_xgb = feature_importance_xgb.sort_values(by="Importance",ascending=False)
print("\nXGBoost Feature Importance:")
print(feature_importance_xgb.head(20))