from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl","rb"))
scaler = pickle.load(open("scaler.pkl","rb"))
encoder = pickle.load(open("encoder.pkl","rb"))

@app.route("/", methods=["GET","POST"])
def home():
    result = ""

    if request.method == "POST":
        airline = request.form["airline"]
        distance = float(request.form["distance"])
        day = int(request.form["day"])

        airline_encoded = encoder.transform([airline])[0]

        data = np.array([[airline_encoded, distance, day]])
        data = scaler.transform(data)

        pred = model.predict(data)

        result = "Flight Delayed" if pred[0]==1 else "On Time"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)