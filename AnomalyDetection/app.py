from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl","rb"))
scaler = pickle.load(open("scaler.pkl","rb"))

@app.route("/", methods=["GET","POST"])
def home():
    result = ""

    if request.method == "POST":
        time = float(request.form["time"])
        amount = float(request.form["amount"])

        data = scaler.transform([[time, amount]])
        pred = model.predict(data)

        if pred[0] == -1:
            result = "⚠️ Suspicious Transaction"
        else:
            result = "✅ Normal Transaction"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)