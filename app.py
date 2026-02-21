from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    features = [float(x) for x in request.form.values()]

    final = np.array([features])
    prediction = model.predict(final)

    classes = ["Setosa", "Versicolor", "Virgnica"]
    result = classes[prediction[0]]

    return render_template("index.html",prediction_text=f"Prediction: {result}"
                           )

if __name__ == "__main__":
    app.run(debug=True)