from flask import Flask, request, render_template_string
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

# Load training dataset
df = pd.read_csv("train.csv")

# Select numerical columns
data = df.select_dtypes(include=[np.number])

# Remove rows where target is missing
data = data.dropna(subset=["SalePrice"])

X = data.drop(columns=["SalePrice"])
y = data["SalePrice"]

# Handle missing values
imputer = SimpleImputer(strategy="median")
X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# Train Linear Regression model
model = LinearRegression()
model.fit(X, y)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    error = None

    if request.method == "POST":
        try:
            values = [float(request.form[col]) for col in X.columns]
            input_data = pd.DataFrame([values], columns=X.columns)
            prediction = round(float(model.predict(input_data)[0]), 2)
        except Exception:
            error = "Please enter valid numerical values."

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
