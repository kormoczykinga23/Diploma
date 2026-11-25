import pandas as pd
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from diploma_project.src.preprocessing import data_import_preprocessing, feature_engineering

FEATURE_SET = 1

df = data_import_preprocessing("../data/data_raw/train_FD002.txt")
df = feature_engineering(df, FEATURE_SET).dropna()

max_cycles = df.groupby("engine_ID")["time_in_cycles"].max()
df["RUL"] = df["engine_ID"].map(max_cycles) - df["time_in_cycles"]

X = df.drop(columns=["RUL", "engine_ID"])
y = df["RUL"]
groups = df["engine_ID"]
cv = GroupKFold(n_splits=5)

searches = {
    "Random Forest": (
        RandomForestRegressor(random_state=42, n_jobs=-1),
        {
            "n_estimators": [100, 200, 300],
            "max_depth": [5, 7, 10],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [2, 5],
        },
    ),
    "XGBoost": (
        XGBRegressor(random_state=42, n_jobs=-1),
        {
            "n_estimators": [100, 200, 300],
            "max_depth": [5, 7, 10],
            "learning_rate": [0.05, 0.1],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0],
        },
    ),
}

summary = []
for name, (estimator, param_grid) in searches.items():
    search = GridSearchCV(estimator, param_grid, cv=cv,
                          scoring="neg_mean_absolute_error", n_jobs=-1, verbose=1)
    search.fit(X, y, groups=groups)

    best = search.best_index_
    summary.append({
        "Modell": name,
        **search.best_params_,
        "CV MAE": -search.best_score_,
        "CV MAE szórás": search.cv_results_["std_test_score"][best],
    })
    print(f"\n{name} – legjobb paraméterek: {search.best_params_}")
    print(f"{name} – CV MAE: {-search.best_score_:.2f} ± {search.cv_results_['std_test_score'][best]:.2f}")

    pd.DataFrame(search.cv_results_).to_csv(
        f"../results/tables/gridsearch_{name.replace(' ', '_')}.csv", index=False)

summary_df = pd.DataFrame(summary).round(2)
print(summary_df.to_string(index=False))
summary_df.to_csv("../results/tables/gridsearch_best_params.csv", index=False)