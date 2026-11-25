import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

SELECTED_SENSORS = ["sensor_18", "sensor_1", "sensor_19", "sensor_11", "sensor_15", "sensor_4", "sensor_13"]


def data_import_preprocessing(path, verbose=False):
    df = pd.read_csv(path, sep=r"\s+", header=None)

    columns = ["engine_ID", "time_in_cycles",
               "operational_settings_1", "operational_settings_2", "operational_settings_3"]
    sensor_columns = [f"sensor_{i}" for i in range(1, 22)]
    df.columns = columns + sensor_columns

    if verbose:
        print("Méret:", df.shape)
        print("Hiányzó értékek:\n", df.isnull().sum())
        print("Duplikált sorok:", df.duplicated().sum())
        print(df.dtypes)
        print(df.describe())

    df["sensor_17"] = df["sensor_17"].astype(float)
    df["sensor_18"] = df["sensor_18"].astype(float)
    return df


def feature_engineering(df, feature_set=3):
    df = df.copy()
    if feature_set == 1:
        return df

    for sensor in SELECTED_SENSORS:
        grouped = df.groupby("engine_ID")[sensor]
        if feature_set == 2:
            df[f"{sensor}_rolling5"] = grouped.rolling(window=5).mean().reset_index(level=0, drop=True)
        if feature_set == 3:
            df[f"{sensor}_rolling_std5"] = grouped.rolling(window=5).std().reset_index(level=0, drop=True)
            df[f"{sensor}_lag3"] = grouped.shift(3)
            df[f"{sensor}_rolling5"] = grouped.rolling(window=5).mean().reset_index(level=0, drop=True)
    return df


def correlation_check(df, col_a="sensor_19", col_b="operational_settings_3"):
    r = df[col_a].corr(df[col_b], method="pearson")
    print(f"Pearson-korreláció ({col_a} – {col_b}): {r:.4f}")
    return r


def vif_analysis(df):
    X_vif = df.drop(columns=["engine_ID"])
    X_vif = X_vif.loc[:, X_vif.nunique() > 1]
    X_vif = add_constant(X_vif)

    vif = pd.DataFrame({
        "Változó": X_vif.columns,
        "VIF": [variance_inflation_factor(X_vif.values, i) for i in range(X_vif.shape[1])]
    })
    return vif[vif["Változó"] != "const"].sort_values("VIF", ascending=False)


if __name__ == "__main__":
    train_df = data_import_preprocessing("../data/data_raw/train_FD002.txt", verbose=True)
    data_import_preprocessing("../data/data_raw/test_FD002.txt", verbose=True)

    correlation_check(train_df)

    vif_df = vif_analysis(train_df)
    print("\nVIF-értékek:")
    print(vif_df.to_string(index=False))
    vif_df.to_csv("../results/tables/vif_analysis.csv", index=False)