import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("../data/data_transformed/train_FD002_transformed.txt")

engine_ids = [1,20,70]
selected_sensors = ["sensor_2", "sensor_5", "sensor_12", "sensor_17", "sensor_21"]

for engine_id in engine_ids:
    engine_data = df[df["engine_ID"] == engine_id].head(50)
    print(engine_data.head(5))
    for sensor in selected_sensors:
        plt.figure(figsize=(15,10))
        plt.title(f"Comparison of engine {engine_id} and {sensor} raw values and {sensor} rolling averages")
        plt.xlabel("Time in cycles")
        plt.ylabel(f"{sensor} values")
        plt.plot(engine_data["time_in_cycles"], engine_data[sensor], label=f"{sensor}", linestyle="-", color="blue", linewidth=2)
        plt.plot(engine_data["time_in_cycles"], engine_data[f"{sensor}_rolling5"], label=f"{sensor}_rolling5", linestyle="--", color="red", linewidth=4)
        plt.legend(loc="upper right")
        plt.show()

