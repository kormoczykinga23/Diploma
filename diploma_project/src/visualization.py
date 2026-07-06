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

def plot_comparison(train_values, test_values, name, title, file_name):
    models=["Linear Regression", "Random Forest Regressor", "XGBoost Regressor"]
    comparison_df = pd.DataFrame({"Model": models,f"Train {name}": train_values,f"Test {name}": test_values})
    comparison_df.plot(x="Model",y=[f"Train {name}", f"Test {name}"],kind="bar", color=["#ff47f6", "#28c0d1"])
    plt.title(title)
    plt.xlabel("Model")
    plt.ylabel(name)
    plt.grid(axis="y")
    plt.xticks(rotation=0)
    plt.legend(loc="upper right")
    plt.savefig(f"../results/plots/{file_name}.png", dpi=300)
    plt.show()

def plot_actual_vs_predicted(actual_values, predicted_values, file_name, model_name):
    plt.figure(figsize=(15,10))
    plt.scatter(actual_values, predicted_values, label="Actual", color="#ff47f6")
    min_value = (actual_values.min(), predicted_values.min())
    max_value = (actual_values.max(), predicted_values.max())
    plt.plot([min_value, max_value], [min_value, max_value], color="#28c0d1", linewidth=4)
    plt.title(f"{model_name} - Actual vs Predicted RUL")
    plt.xlabel("Actual RUL")
    plt.ylabel("Predicted RUL")
    plt.grid(True)
    plt.legend(loc="upper left")
    plt.savefig(f"../results/plots/{file_name}.png", dpi=300)
    plt.show()


plot_rolling_mean(df, engine_ids, selected_sensors)
plot_rolling_std(df, engine_ids, selected_sensors)
plot_delta(df, engine_ids, selected_sensors)