import os
import pickle
from flask import Flask, render_template, request

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "model.pkl")

with open(model_path, "rb") as f:
    model, vectorizer = pickle.load(f)


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():
    plot = request.form.get('plot', "").strip()
    if not plot:
        return render_template("index.html", prediction="Please enter a movie plot.", plot=plot)

    plot_vec = vectorizer.transform([plot])
    prediction = model.predict(plot_vec)[0]

    return render_template("index.html", prediction=prediction, plot=plot)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
