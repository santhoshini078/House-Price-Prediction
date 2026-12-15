
import os
import joblib
import pandas as pd
import numpy as np

from flask import Flask, render_template, request

app = Flask(__name__)

# 1. Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "train.csv")
MODEL_PATH = os.path.join(BASE_DIR, "house_price_model.pkl")

# 2. Load dataset
df = pd.read_csv(DATA_PATH)

# 3. Separate input features
X = df.drop(columns=["Property_ID", "Price_INR_Lakhs"])

numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

# 4. Load saved Random Forest model
model = joblib.load(MODEL_PATH)

print("Saved Random Forest Model Loaded Successfully!")

# 5. Model evaluation metrics
mae = 33.56
r2 = 0.7813

# 6. Website route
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

            input_df = pd.DataFrame(
                [input_data],
                columns=X.columns
            )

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
