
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

    fields = X.columns.tolist()

    return render_template_string("""
    <!DOCTYPE html>
    <html>
    <head>
        <title>House Price Prediction</title>
        <style>
            body {
                font-family: Arial;
                background: #f2f5f9;
                margin: 30px;
            }
            .container {
                max-width: 650px;
                margin: auto;
                background: white;
                padding: 25px;
                border-radius: 12px;
            }
            input {
                width: 95%;
                padding: 10px;
                margin: 8px 0 15px;
            }
            button {
                background: #243b55;
                color: white;
                padding: 12px 20px;
                border: none;
                cursor: pointer;
            }
            .result { color: green; font-size: 22px; }
        </style>
    </head>
    <body>
    <div class="container">
        <h1>House Price Prediction</h1>
        <p>Using Linear Regression Machine Learning</p>

<<<<<<< HEAD
        <form method="POST">
            {% for col in fields %}
                <label>{{ col }}</label>
                <input type="number" step="any" name="{{ col }}" required>
            {% endfor %}
            <button type="submit">Predict House Price</button>
        </form>

        {% if prediction is not none %}
            <h2 class="result">Predicted House Price: ${{ prediction }}</h2>
        {% endif %}

        {% if error %}
            <p style="color:red">{{ error }}</p>
        {% endif %}
    </div>
    </body>
    </html>
    """, fields=fields, prediction=prediction, error=error)

if __name__ == "__main__":
    app.run(debug=True)
=======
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
>>>>>>> 5d8cc51 (Update house price prediction with new Housing dataset and web interface)
