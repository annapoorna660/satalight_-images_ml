import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# Load dataset
df = pd.read_csv("dataset/Archieve/yield_df.csv")

print(df.head())

# Remove unwanted column
if 'Unnamed: 0' in df.columns:
    df = df.drop(columns=['Unnamed: 0'])

print("\nColumns:")
print(df.columns)

# Target column
y = df["hg/ha_yield"]

# Feature columns
X = df.drop("hg/ha_yield", axis=1)

# Convert categorical columns into numeric
X = pd.get_dummies(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
mae = mean_absolute_error(y_test, y_pred)

print("\nModel Trained Successfully")
print("Mean Absolute Error:", mae)

# Save model
joblib.dump(model, "crop_model.pkl")

# Save columns
joblib.dump(X.columns.tolist(), "model_columns.pkl")

print("\nModel Saved Successfully")