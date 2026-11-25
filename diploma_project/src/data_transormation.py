import pandas as pd
import numpy as np

top5_rows = []
for feature_set in (1, 2, 3):
    df = pd.read_csv(f"../results/tables/test_predictions_set{feature_set}.csv")
    y_true = df["Valós_RUL"]
    for model in ["Lineáris regresszió", "Random Forest", "XGBoost"]:
        d = df[model] - y_true
        s = np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)

        engines = pd.DataFrame({
            "Jellemzőkészlet": feature_set,
            "Modell": model,
            "Valós RUL": y_true,
            "Becsült RUL": df[model],
            "Hiba (becsült − valós)": d,
            "Büntetés": s,
        })
        engines["Irány"] = np.where(d > 0, "túlbecslés", "alulbecslés")

        top5 = engines.sort_values("Büntetés", ascending=False).head(5)
        top5_rows.append(top5)

top5_df = pd.concat(top5_rows).round(1)
print(top5_df.to_string(index=False))
top5_df.to_csv("../results/tables/nasa_top5_engines.csv", index=False)

summary = top5_df.groupby(["Jellemzőkészlet", "Modell"])["Irány"].value_counts().unstack(fill_value=0)
print(summary)
summary.to_csv("../results/tables/nasa_top5_direction.csv")