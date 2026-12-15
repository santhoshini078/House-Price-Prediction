
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
df = pd.read_csv("train.csv")

# Separate features and target
X = df.drop(columns=["Property_ID", "Price_INR_Lakhs"])
y = df["Price_INR_Lakhs"]

# Identify numeric and categorical columns
numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

# Split dataset
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Function to create preprocessing
def create_preprocessor():
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

# Model 1: Linear Regression
linear_model = Pipeline(steps=[
    ("preprocessor", create_preprocessor()),
    ("regressor", LinearRegression())
])

print("Training Linear Regression...")
linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(X_val)

linear_mae = mean_absolute_error(y_val, linear_predictions)
linear_r2 = r2_score(y_val, linear_predictions)

# Model 2: Random Forest
forest_model = Pipeline(steps=[
    ("preprocessor", create_preprocessor()),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        min_samples_leaf=2
    ))
])

print("\nTraining Random Forest...")
forest_model.fit(X_train, y_train)

forest_predictions = forest_model.predict(X_val)

forest_mae = mean_absolute_error(y_val, forest_predictions)
forest_r2 = r2_score(y_val, forest_predictions)

# Display results
print("\n========== MODEL COMPARISON ==========")

print("\nLinear Regression:")
print("MAE:", round(linear_mae, 2), "Lakhs")
print("R2 Score:", round(linear_r2, 4))

print("\nRandom Forest:")
print("MAE:", round(forest_mae, 2), "Lakhs")
print("R2 Score:", round(forest_r2, 4))

print("\n======================================")

if forest_mae < linear_mae:
    print("Better Model: Random Forest")
else:
    print("Better Model: Linear Regression")
