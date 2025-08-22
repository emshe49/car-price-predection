from flask import Flask, request, render_template_string
import pandas as pd
import pickle
import warnings
import json

# Ignore sklearn version warnings
warnings.filterwarnings("ignore", category=UserWarning)

# Load the trained model
with open("LinearRegressionModel.pkl", "rb") as f:
    model = pickle.load(f)

app = Flask(__name__)

# Load dataset to build mapping
df = pd.read_csv("Cleaned_Car_data.csv")

# Create mapping of car name → company
car_company_map = dict(zip(df["name"], df["company"]))

# Dropdown Options
car_names = sorted(df["name"].unique())
companies = sorted(df["company"].unique())
years = list(range(2000, 2025))
kms_options = [5000, 10000, 20000, 30000, 50000, 75000, 100000, 125000, 150000]
fuel_types = ["Petrol", "Diesel", "CNG"]

# HTML Template with auto company selection
html_template = """
<!DOCTYPE html>
<html>
<head>
    <title>Car Price Prediction</title>
    <style>
        body { font-family: Arial, sans-serif; background: #f7f7f7; text-align: center; }
        .container { background: #fff; padding: 20px; border-radius: 10px; 
                     box-shadow: 0px 0px 10px rgba(0,0,0,0.1); width: 400px; margin: auto; margin-top: 50px; }
        label { display: block; margin-top: 10px; font-weight: bold; text-align: left; margin-left: 20px; }
        select { width: 90%; padding: 10px; margin: 5px 0 15px 0; border-radius: 5px; border: 1px solid #ccc; }
        button { background: #28a745; color: white; padding: 10px 20px; border: none; 
                 border-radius: 5px; cursor: pointer; font-size: 16px; }
        button:hover { background: #218838; }
        .result { margin-top: 20px; font-size: 18px; font-weight: bold; color: #333; }
    </style>
    <script>
        // Mapping of car → company (injected from Flask)
        const carCompanyMap = {{ car_company_map | safe }};

        function updateCompany() {
            let car = document.getElementById("name").value;
            let company = carCompanyMap[car];
            document.getElementById("company").value = company;
        }
    </script>
</head>
<body>
    <div class="container">
        <h2>🚗 Car Price Prediction</h2>
        <form method="post" action="/predict">

            <!-- Car Name Dropdown -->
            <label for="name">Car Name</label>
            <select name="name" id="name" onchange="updateCompany()" required>
                {% for car in car_names %}
                    <option value="{{car}}">{{car}}</option>
                {% endfor %}
            </select><br>

            <!-- Company Dropdown (auto-filled) -->
            <label for="company">Company</label>
            <select name="company" id="company" required>
                {% for comp in companies %}
                    <option value="{{comp}}">{{comp}}</option>
                {% endfor %}
            </select><br>

            <!-- Year Dropdown -->
            <label for="year">Manufacturing Year</label>
            <select name="year" id="year" required>
                {% for y in years %}
                    <option value="{{y}}">{{y}}</option>
                {% endfor %}
            </select><br>

            <!-- Kilometers Driven Dropdown -->
            <label for="kms_driven">Kilometers Driven</label>
            <select name="kms_driven" id="kms_driven" required>
                {% for kms in kms_options %}
                    <option value="{{kms}}">{{kms}}</option>
                {% endfor %}
            </select><br>

            <!-- Fuel Type Dropdown -->
            <label for="fuel_type">Fuel Type</label>
            <select name="fuel_type" id="fuel_type" required>
                {% for fuel in fuel_types %}
                    <option value="{{fuel}}">{{fuel}}</option>
                {% endfor %}
            </select><br>

            <button type="submit">Predict Price</button>
        </form>

        {% if prediction is not none %}
            <div class="result">Predicted Price: ₹ {{ prediction }}</div>
        {% endif %}
    </div>
</body>
</html>
"""

@app.route("/", methods=["GET"])
def home():
    return render_template_string(
        html_template, 
        prediction=None, 
        car_names=car_names, 
        companies=companies, 
        years=years, 
        kms_options=kms_options, 
        fuel_types=fuel_types,
        car_company_map=json.dumps(car_company_map)  # pass mapping as JSON
    )

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get form inputs
        name = request.form["name"]
        company = request.form["company"]  # Auto-filled by JS
        year = int(request.form["year"])
        kms_driven = int(request.form["kms_driven"])
        fuel_type = request.form["fuel_type"]

        # Convert input to DataFrame
        input_df = pd.DataFrame([[name, company, year, kms_driven, fuel_type]],
                                columns=['name','company','year','kms_driven','fuel_type'])

        # Make prediction
        prediction = model.predict(input_df)[0]

        return render_template_string(
            html_template, 
            prediction=round(prediction, 2), 
            car_names=car_names, 
            companies=companies, 
            years=years, 
            kms_options=kms_options, 
            fuel_types=fuel_types,
            car_company_map=json.dumps(car_company_map)
        )

    except Exception as e:
        return render_template_string(
            html_template, 
            prediction=f"Error: {str(e)}", 
            car_names=car_names, 
            companies=companies, 
            years=years, 
            kms_options=kms_options, 
            fuel_types=fuel_types,
            car_company_map=json.dumps(car_company_map)
        )

if __name__ == "__main__":
    app.run(debug=True)
