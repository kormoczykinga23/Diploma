import pandas as pd
from sklearn.model_selection import GridSearchCV
from xgboost import XGBRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

from diploma_project.src.visualization import plot_actual_vs_predicted
from visualization import plot_comparison

from diploma_project.src.preprocessing import data_import_preprocessing, feature_engineering

df = data_import_preprocessing("../data/data_raw/train_FD002.txt")
df = feature_engineering(df)

max_cycles = df.groupby("engine_ID")["time_in_cycles"].max()
df["RUL"] = df["engine_ID"].map(max_cycles) - df["time_in_cycles"]

df = df.dropna()

y = df["RUL"]
X = df.drop(columns=["RUL","engine_ID"])

param_grid = {
    "n_estimators": [100, 300],
    "max_depth": [5, 10],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [2, 5],
}

grid_search = GridSearchCV(
    estimator=RandomForestRegressor(random_state=42),
    param_grid=param_grid,
    scoring="neg_mean_absolute_error",
    n_jobs=4,
    cv=5,
    verbose=2,
)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X) ## X skálázása

linear_model = LinearRegression()
linear_model.fit(X_scaled, y)

linear_predictions = linear_model.predict(X_scaled)  ##predikcíó a train adaton, y az eredményváltozó, X a bemeneti változók
linear_regression_mae = mean_absolute_error(y, linear_predictions)
linear_regression_rmse = root_mean_squared_error(y, linear_predictions)

print("Linear Regression")
print("Mean Absolute Error:", linear_regression_mae)
print("Root Mean Squared Error:", linear_regression_rmse)

linear_regression_results = pd.DataFrame({"Számolt_RUL": y.values,"Prediktált_RUL": linear_predictions})
print(linear_regression_results.tail(10))


grid_search.fit(X, y)
print("Legjobb paraméterek:")
print(grid_search.best_params_)
print("Legjobb CV MAE:")
print(-grid_search.best_score_)

#random_forest_regressor = RandomForestRegressor(n_estimators=200, random_state=42, min_samples_split=5,max_depth=15, min_samples_leaf=2) ##n_estimators = hány döntési fát építsen a Random Forest, random_state = Ez a véletlenszám-generátor kezdőértéke

random_forest_regressor = grid_search.best_estimator_
random_forest_regressor_predictions = random_forest_regressor.predict(X)

random_forest_regressor_mae = mean_absolute_error(y, random_forest_regressor_predictions)
random_forest_regressor_rmse = root_mean_squared_error(y, random_forest_regressor_predictions)

random_forest_results = pd.DataFrame({"Számolt_RUL": y.values,"Prediktált_RUL": random_forest_regressor_predictions})
print("Random Forest Regressor")
print("Mean Absolute Error:", random_forest_regressor_mae)
print("Root Mean Squared Error:", random_forest_regressor_rmse)
print(random_forest_results.tail(10))

xGBoost_regressor = XGBRegressor(n_estimators=300, random_state=42, max_depth=7, learning_rate=0.05, colsample_bytree=0.8, subsample=0.8)
xGBoost_regressor.fit(X, y)
xGBoost_regressor_predictions = xGBoost_regressor.predict(X)
xGBoost_mae = mean_absolute_error(y, xGBoost_regressor_predictions)
xGBoost_regressor_rmse = root_mean_squared_error(y, xGBoost_regressor_predictions)

xGBoost_results = pd.DataFrame({"Számolt_RUL": y.values,"Prediktált_RUL": xGBoost_regressor_predictions})
print("XGBoost Regressor")
print("Mean Absolute Error:", xGBoost_mae)
print("Root Mean Squared Error:", xGBoost_regressor_rmse)
print(xGBoost_results.tail(10))

df_test = data_import_preprocessing("../data/data_raw/test_FD002.txt")
df_test = feature_engineering(df_test)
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

plot_comparison(train_values=[linear_regression_mae, random_forest_regressor_mae,xGBoost_mae],
                test_values=[linear_regression_test_mae, random_forest_test_mae, xGBoost_regressor_test_mae],
                name="MAE",
                title="Train and Test MAE comparison",
                file_name="MAE_comparison")

plot_comparison(train_values=[linear_regression_rmse, random_forest_regressor_rmse, xGBoost_regressor_rmse],
                test_values=[linear_regression_test_rmse, random_forest_test_rmse, xGBoost_regressor_test_rmse],
                name="RMSE",
                title="Train and Test RMSE comparison",
                file_name="RMSE_comparison")

plot_actual_vs_predicted(actual_values=y_test["RUL"], predicted_values=linear_predictions_test, file_name="linear_model_I", model_name="Linear Regression Model")
plot_actual_vs_predicted(actual_values=y_test["RUL"], predicted_values=random_forest_regressor_test_predictions, file_name="random_forest_model_I", model_name="Random Forest Regressor Model")
plot_actual_vs_predicted(actual_values=y_test["RUL"], predicted_values=xGBoost_regressor_test_predictions, file_name="xgboost_model_I", model_name="XGBoost Regressor Model")

feature_importance = pd.DataFrame({"Feature": X.columns,"Importance": random_forest_regressor.feature_importances_})
feature_importance = feature_importance.sort_values(by="Importance",ascending=False)
print(feature_importance.head(20))