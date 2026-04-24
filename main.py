import pandas as pd
#loading of dataset
data=pd.read_csv("insurance.csv")
#show first 5 rows
print("Dataset loaded successfully!")
print(data.head())
print("\nDataset Shape:")
print(data.shape)
print("\nDataset Shape:")
print(data.shape)
print("\nDataset Info:")
print(data.info())
print("\nMissing Values:")
print(data.isnull().sum())
print("\nUnique values in categorical columns:")

print("Sex:", data["sex"].unique())
print("Smoker:", data["smoker"].unique())
print("Region:", data["region"].unique())
# Convert sex column
data["sex"] = data["sex"].map({"female": 0, "male": 1})

# Convert smoker column
data["smoker"] = data["smoker"].map({"no": 0, "yes": 1})
# Convert region using one-hot encoding
data = pd.get_dummies(data, columns=["region"], drop_first=True)
print("\nDataset after encoding:")
print(data.head())
data = data.apply(lambda x: x.astype(int) if x.dtype == 'bool' else x)
print(data.head())
# Define features (X) and target (y)

X = data.drop("charges", axis=1)
y = data["charges"]

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining set size:", X_train.shape)
print("Testing set size:", X_test.shape)
from sklearn.linear_model import LinearRegression

# Create model
lr_model = LinearRegression()

# Train model
lr_model.fit(X_train, y_train)

print("\nLinear Regression model trained successfully!")
# Make predictions
y_pred = lr_model.predict(X_test)

print("\nFirst 5 Predictions:")
print(y_pred[:5])
from sklearn.metrics import r2_score, mean_absolute_error

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print("\nModel Evaluation:")
print("R2 Score:", r2)
print("Mean Absolute Error:", mae)

#MODEL 2
from sklearn.ensemble import RandomForestRegressor
# Create Random Forest model
rf_model = RandomForestRegressor(random_state=42)
# Train Random Forest model
rf_model.fit(X_train, y_train)

print("\nRandom Forest model trained successfully!")
# Make predictions using Random Forest
rf_pred = rf_model.predict(X_test)

print("\nFirst 5 Random Forest Predictions:")
print(rf_pred[:5])
rf_r2 = r2_score(y_test, rf_pred)
rf_mae = mean_absolute_error(y_test, rf_pred)

print("\nRandom Forest Evaluation:")
print("R2 Score:", rf_r2)
print("Mean Absolute Error:", rf_mae)

#Compare both models
print("\nModel Comparison:")
print("Linear Regression R2:", r2)
print("Random Forest R2:", rf_r2)

if rf_r2 > r2:
    print("Random Forest performs better.")
else:
    print("Linear Regression performs better.")

import joblib

# Save Random Forest model
joblib.dump(rf_model, "model.pkl")

print("\nModel saved successfully as model.pkl")
