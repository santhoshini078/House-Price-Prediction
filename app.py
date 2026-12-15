
import os
import pandas as pd
import numpy as np

from flask import Flask, render_template, request
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score

app = Flask(__name__)

# 1. Load Dataset
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "Housing.csv")

df = pd.read_csv(DATA_PATH)

# 2. Separate Features and Target
X = df.drop("price", axis=1)
y = df["price"]

numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

# 3. Handle Missing Values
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

# 4. Train Linear Regression Model
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

model.fit(X_train, y_train)

# 5. Model Evaluation
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Linear Regression Model Trained Successfully!")
print("Mean Absolute Error:", round(mae, 2))
print("R2 Score:", round(r2, 4))


# 6. Website Route
@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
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

            predicted_price = model.predict(input_df)[0]
            prediction = round(float(predicted_price), 2)

        except (ValueError, TypeError):
            error = "Please enter valid values in the fields."

    return render_template(
        "index.html",
        prediction=prediction,
        error=error,
        mae=round(mae, 2),
        r2=round(r2, 4)
    )


if __name__ == "__main__":
    app.run(debug=False)
