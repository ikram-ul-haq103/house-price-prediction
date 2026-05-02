import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

# Load Data
df = pd.read_csv("house_data.csv")
print("Initial Data:\n", df.head())

# Handle Missing Values
print("\nMissing Values Before:\n", df.isnull().sum())

# Fill numeric with mean
df.fillna(df.mean(numeric_only=True), inplace=True)

# Fill categorical if any
df.fillna(method='ffill', inplace=True)

print("\nMissing Values After:\n", df.isnull().sum())

# Remove Outliers (IQR)
Q1 = df.quantile(0.25)
Q3 = df.quantile(0.75)
IQR = Q3 - Q1

df = df[~((df < (Q1 - 1.5 * IQR)) | (df > (Q3 + 1.5 * IQR))).any(axis=1)]

print("\nData Shape After Outlier Removal:", df.shape)

# STEP 4: Feature Selection
X = df[['Size','Rooms','Location','Age','Distance','Parking','School_Nearby']]
y = df['Price']

print("\nFeature Sample:\n", X.head())

# STEP 5: Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nX_test Values:\n", X_test)
print("\ny_test Values:\n", y_test)

# STEP 6: Normalization
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# STEP 7: Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# STEP 8: Predictions
y_pred = model.predict(X_test)

print("\nPredicted Values:\n", y_pred)

# STEP 9: Evaluation
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print("MAE:", mae)
print("R² Score:", r2)

# STEP 10: Model Insights
print("\nModel Coefficients:", model.coef_)
print("Intercept:", model.intercept_)

# STEP 11: Comparison Table
comparison = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

print("\nComparison Table:\n", comparison)

# STEP 12: Residuals
residuals = y_test - y_pred
print("\nResiduals:\n", residuals)

# STEP 13: Visualization
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted")

plt.savefig("images/actual_vs_pred.png")
plt.show()

# STEP 14: Best Fit Line
plt.plot(y_test.values, label="Actual")
plt.plot(y_pred, label="Predicted")
plt.legend()
plt.title("Best Fit Line")

plt.savefig("images/best_fit.png")
plt.show()

# STEP 15: Residual Plot
residuals = y_test - y_pred

plt.scatter(y_pred, residuals)
plt.xlabel("Predicted")
plt.ylabel("Residuals")
plt.title("Residual Plot")

plt.savefig("images/residual_plot.png")
plt.show()