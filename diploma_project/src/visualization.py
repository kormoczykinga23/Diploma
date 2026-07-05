import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["axes.axisbelow"] = True

df = pd.read_csv("../data/data_transformed/train_FD002_transformed.txt")

engine_ids = [5]
selected_sensors = ["sensor_5", "sensor_17", "sensor_21"]

def plot_rolling_mean(df, engine_ids, selected_sensors):
    for engine_id in engine_ids:
        engine_data = df[df["engine_ID"] == engine_id].head(50)
        print(engine_data.head(5))
        for sensor in selected_sensors:
            plt.figure(figsize=(15,10))
            plt.title(f"Engine {engine_id} - {sensor}: raw values and rolling mean", fontsize=20)
            plt.xlabel("Time in cycles")
            plt.ylabel(f"{sensor} values")
            plt.plot(engine_data["time_in_cycles"], engine_data[sensor], label=f"{sensor}", linestyle="--", color="#28c0d1", linewidth=4)
            plt.plot(engine_data["time_in_cycles"], engine_data[f"{sensor}_rolling5"], label=f"{sensor}_rolling5", linestyle="-", color="#ff47f6", linewidth=4)
            plt.legend(loc="upper right")
            plt.grid(True)
            plt.show()

def plot_rolling_std(df, engine_ids, selected_sensors):
    for engine_id in engine_ids:
        engine_data = df[df["engine_ID"] == engine_id].head(50)
        print(engine_data.head(5))
        for sensor in selected_sensors:
            plt.figure(figsize=(15,10))
            plt.title(f"Engine {engine_id} - {sensor}: rolling standard deviation", fontsize=20)
            plt.xlabel("Time in cycles")
            plt.ylabel(f"{sensor} values")
            plt.plot(engine_data["time_in_cycles"], engine_data[f"{sensor}_rolling_std"], label=f"{sensor} rolling std", linestyle="-",color="#ff47f6", linewidth=4)
            plt.legend(loc="upper right")
            plt.grid(True)
            plt.show()

def plot_delta(df, engine_ids, selected_sensors):
    for engine_id in engine_ids:
        engine_data = df[df["engine_ID"] == engine_id].head(50)
        print(engine_data.head(5))
        for sensor in selected_sensors:
            plt.figure(figsize=(15,10))
            plt.title(f"Delta values - Engine {engine_id}, {sensor}", fontsize=20)
            plt.xlabel("Time in cycles")
            plt.ylabel(f"{sensor} values")
            plt.bar(engine_data["time_in_cycles"], engine_data[f"{sensor}_delta"], label=f"{sensor} delta", color="#ff47f6")
            plt.grid(True)
            plt.legend(loc="upper right")
            plt.show()

plot_rolling_mean(df, engine_ids, selected_sensors)
plot_rolling_std(df, engine_ids, selected_sensors)
plot_delta(df, engine_ids, selected_sensors)