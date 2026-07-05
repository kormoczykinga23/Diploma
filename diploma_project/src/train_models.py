from sklearn.linear_model import LinearRegression
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("../data/data_transformed/train_FD002_transformed.txt")

max_cycles = df.groupby("engine_ID")["time_in_cycles"].max()
df["RUL"] = df["engine_ID"].map(max_cycles) - df["time_in_cycles"]

df = df.dropna()

y = df["RUL"]
X = df.drop(columns=["RUL","engine_ID"])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X) ## X skálázása

linear_model = LinearRegression()
linear_model.fit(X_scaled, y)

linear_predictions = linear_model.predict(X_scaled)  ##predikcíó a train adaton, y az eredményváltozó, X a bemeneti változók
mea = mean_absolute_error(y, linear_predictions)
rmse = root_mean_squared_error(y, linear_predictions)

print("Linear Regression")
print("Mean Absolute Error:", mea)
print("Root Mean Squared Error:", rmse)

results = pd.DataFrame({"Számolt_RUL": y.values,"Prediktált_RUL": linear_predictions})
print(results.head(10))




