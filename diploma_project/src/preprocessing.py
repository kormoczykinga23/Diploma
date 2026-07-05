import pandas as pd

def data_import_preprocessing(path, verbose=False):
    df = pd.read_csv(path, sep=r"\s+", header=None)

    columns = ["engine_ID",
           "time_in_cycles",
           "operational_settings_1",
           "operational_settings_2",
           "operational_settings_3",]

    sensor_columns = [f"sensor_{i}" for i in range(1, 22)]
    df.columns = columns + sensor_columns
#EDA - megismerjük az adatot, feltérképezzük
    if verbose:
        print(df.shape)
        print(df.isnull().sum())   #Nem található hiányzó érték
        print(df.duplicated().sum())   #Nem található duplikáció sem
        print(df.describe())
        print(df.dtypes)
        print(df.head())
        print(df["sensor_1"].value_counts())
        print(df["operational_settings_2"].value_counts())
    df["sensor_17"] = df["sensor_17"].astype(float)
    df["sensor_18"] = df["sensor_18"].astype(float)

    print("Egyedi értékei az", df["operational_settings_3"].value_counts())
    return df

def feature_engineering(df):
    selected_sensors = ["sensor_2", "sensor_5", "sensor_12", "sensor_17", "sensor_21"]

    for sensor in selected_sensors:
        df[f"{sensor}_lag3"] = df.groupby("engine_ID")[sensor].shift(3)
        df[f"{sensor}_rolling5"] = df.groupby("engine_ID")[sensor].rolling(window=5).mean().reset_index(level=0,drop=True)
        df[f"{sensor}_rolling_std"] = df.groupby("engine_ID")[sensor].rolling(window=5).std().reset_index(level=0,drop=True)
        df[f"{sensor}_delta"] = df.groupby("engine_ID")[sensor].diff()

    return df

