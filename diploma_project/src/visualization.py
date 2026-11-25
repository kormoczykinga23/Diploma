import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from diploma_project.src.preprocessing import data_import_preprocessing, feature_engineering

plt.rcParams["axes.axisbelow"] = True
PLOT_DIR = "../results/plots"
TABLE_DIR = "../results/tables"
COLORS = ["#ff47f6", "#28c0d1"]

MODELS = ["Lineáris regresszió", "Random Forest", "XGBoost"]
MODEL_COLORS = {"Lineáris regresszió": "#8c8c8c", "Random Forest": COLORS[1], "XGBoost": COLORS[0]}
COMMA = FuncFormatter(lambda x, _: f"{x:g}".replace(".", ","))


def _finish(file_name, save):
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if save:
        plt.savefig(f"{PLOT_DIR}/{file_name}.png", dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def _save(fig, file_name, save):
    fig.tight_layout()
    if save:
        fig.savefig(f"{PLOT_DIR}/{file_name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def load_results(sets=(1, 2, 3)):
    frames = []
    for s in sets:
        df = pd.read_csv(f"{TABLE_DIR}/model_results_set{s}.csv")
        df["Jellemzőkészlet"] = s
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def plot_all_sensors_grid(df, engine_id, save=True):
    engine_data = df[df["engine_ID"] == engine_id]
    fig, axes = plt.subplots(7, 3, figsize=(15, 21), sharex=True)
    for i, ax in enumerate(axes.flat, start=1):
        sensor = f"sensor_{i}"
        values = engine_data[sensor]
        ax.plot(engine_data["time_in_cycles"], values, linewidth=0.8, color=COLORS[1])
        ax.set_ylim(0, values.max() * 1.1)
        ax.set_title(sensor, fontsize=12)
        ax.yaxis.set_major_formatter(COMMA)
        ax.grid(True, alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("Működési ciklus")
    _save(fig, f"engine_{engine_id}_all_sensors", save)


def plot_rolling_mean(df, engine_id, sensors, n_cycles=50, save=True):
    engine_data = df[df["engine_ID"] == engine_id].head(n_cycles)
    for sensor in sensors:
        plt.figure(figsize=(15, 8))
        plt.plot(engine_data["time_in_cycles"], engine_data[sensor],
                 label="Eredeti érték", linestyle="--", color=COLORS[1], linewidth=3)
        plt.plot(engine_data["time_in_cycles"], engine_data[f"{sensor}_rolling5"],
                 label="5 ciklusos gördülő átlag", color=COLORS[0], linewidth=3)
        plt.title(f"{engine_id}. hajtómű – {sensor}: eredeti érték és gördülő átlag", fontsize=18)
        plt.xlabel("Működési ciklus")
        plt.ylabel(sensor)
        plt.legend(loc="upper right")
        _finish(f"engine_{engine_id}_{sensor}_rolling_mean", save)


def plot_rolling_std(df, engine_id, sensors, n_cycles=50, save=True):
    engine_data = df[df["engine_ID"] == engine_id].head(n_cycles)
    for sensor in sensors:
        plt.figure(figsize=(15, 8))
        plt.plot(engine_data["time_in_cycles"], engine_data[f"{sensor}_rolling_std5"],
                 label="5 ciklusos gördülő szórás", color=COLORS[0], linewidth=3)
        plt.title(f"{engine_id}. hajtómű – {sensor}: gördülő szórás", fontsize=18)
        plt.xlabel("Működési ciklus")
        plt.ylabel(sensor)
        plt.legend(loc="upper right")
        _finish(f"engine_{engine_id}_{sensor}_rolling_std", save)


def plot_actual_vs_predicted_all(pred_df, set_no, save=True):
    actual = pred_df["Valós_RUL"]
    lo = min(actual.min(), pred_df[MODELS].min().min())
    hi = max(actual.max(), pred_df[MODELS].max().max())

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5), sharex=True, sharey=True)
    for ax, model in zip(axes, MODELS):
        pred = pred_df[model]
        mae = (pred - actual).abs().mean()
        ax.scatter(actual, pred, s=18, alpha=0.7, color=MODEL_COLORS[model], edgecolor="none")
        ax.plot([lo, hi], [lo, hi], color="black", linewidth=1.2)
        ax.set_title(f"{model} (MAE = {mae:.2f} ciklus)".replace(".", ","), fontsize=13)
        ax.set_xlabel("Valós RUL (ciklus)")
        ax.text(0.04, 0.96, "túlbecslés", transform=ax.transAxes, va="top", color="dimgray")
        ax.text(0.96, 0.04, "alulbecslés", transform=ax.transAxes, ha="right", color="dimgray")
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Becsült RUL (ciklus)")
    _save(fig, f"actual_vs_predicted_set{set_no}", save)


def plot_metric_comparison(results, save=True):
    x = np.arange(3)
    width = 0.26
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    for ax, metric in zip(axes, ["MAE", "RMSE"]):
        col = f"Teszt {metric}"
        for k, model in enumerate(MODELS):
            vals = results[results["Modell"] == model].sort_values("Jellemzőkészlet")[col].values
            bars = ax.bar(x + (k - 1) * width, vals, width, label=model, color=MODEL_COLORS[model])
            ax.bar_label(bars, labels=[f"{v:.2f}".replace(".", ",") for v in vals], fontsize=8, padding=2)
        ax.set_xticks(x, [f"{i}. jellemzőkészlet" for i in (1, 2, 3)])
        ax.set_title(metric, fontsize=14)
        ax.set_ylabel(f"{metric} (ciklus)")
        ax.set_ylim(0, 38)
        ax.yaxis.set_major_formatter(COMMA)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].legend(loc="upper center", ncol=3, fontsize=9)
    _save(fig, "metric_comparison", save)


def calculate_iqr_outliers(df):
    results = []
    for sensor in [f"sensor_{i}" for i in range(1, 22)]:
        q1 = df[sensor].quantile(0.25)
        q3 = df[sensor].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((df[sensor] < lower) | (df[sensor] > upper)).sum())
        results.append({
            "sensor": sensor, "Q1": q1, "Q3": q3, "IQR": iqr,
            "lower_bound": lower, "upper_bound": upper,
            "outlier_count": n_out, "outlier_percentage": n_out / len(df) * 100,
        })
    results_df = pd.DataFrame(results).round(2)
    results_df.to_csv(f"{TABLE_DIR}/iqr_outlier_analysis.csv", index=False)
    return results_df


if __name__ == "__main__":
    raw_df = data_import_preprocessing("../data/data_raw/train_FD002.txt")

    plot_all_sensors_grid(raw_df, engine_id=1)

    pred_df = pd.read_csv(f"{TABLE_DIR}/test_predictions_set1.csv")
    plot_actual_vs_predicted_all(pred_df, set_no=1)

    results = load_results()
    print(results[["Jellemzőkészlet", "Modell", "Teszt MAE", "Teszt RMSE"]].to_string(index=False))
    plot_metric_comparison(results)