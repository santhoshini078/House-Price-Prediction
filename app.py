
import os
import pandas as pd
import numpy as np

from flask import Flask, render_template, request
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score

app = Flask(__name__)

# 1. Load Indian Housing Dataset
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "train.csv")

df = pd.read_csv(DATA_PATH)

# 2. Separate Features and Target
X = df.drop(columns=["Property_ID", "Price_INR_Lakhs"])
y = df["Price_INR_Lakhs"]

numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

# 3. Preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# 4. Split Dataset
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Train Random Forest Model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        min_samples_leaf=2
    ))
])

model.fit(X_train, y_train)

# 6. Model Evaluation
y_pred = model.predict(X_val)

mae = mean_absolute_error(y_val, y_pred)
r2 = r2_score(y_val, y_pred)

print("Random Forest House Price Model Trained Successfully!")
print("Training Records:", len(X_train))
print("Validation Records:", len(X_val))
print("Mean Absolute Error (INR Lakhs):", round(mae, 2))
print("R2 Score:", round(r2, 4))

# 7. Website Route
@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    prediction_lakhs = None
    error = None

    if request.method == "POST":
        try:
            input_data = {}

            for column in X.columns:
                value = request.form.get(column, "").strip()

                if value == "":
                    input_data[column] = np.nan

                elif column in numeric_features:
                    input_data[column] = float(value)

                else:
                    input_data[column] = value

            input_df = pd.DataFrame([input_data], columns=X.columns)

            predicted_lakhs = float(model.predict(input_df)[0])

            prediction_lakhs = round(predicted_lakhs, 2)
            prediction = round(predicted_lakhs * 100000, 2)

        except (ValueError, TypeError):
            error = "Please enter valid values in the fields."

    return render_template(
        "index.html",
        prediction=prediction,
        prediction_lakhs=prediction_lakhs,
        error=error,
        mae=round(mae * 100000, 2),
        r2=round(r2, 4)
    )


if __name__ == "__main__":
    app.run(debug=False)
