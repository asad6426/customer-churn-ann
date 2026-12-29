from flask import Flask, jsonify, render_template, request

from predictor import GENDERS, GEOGRAPHIES, ChurnModel

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
model = ChurnModel()


def page(result=None, error=None, values=None):
    return render_template(
        "index.html",
        result=result,
        error=error,
        values=values or {},
        gender_options=GENDERS,
        geography_options=GEOGRAPHIES,
        threshold=model.threshold,
        roc_auc=model.test_roc_auc,
    )


@app.get("/")
def home():
    return page()


@app.post("/predict")
def predict_form():
    customer = request.form.to_dict()
    try:
        return page(result=model.predict(customer), values=customer)
    except ValueError as exc:
        return page(error=str(exc), values=customer), 400


@app.post("/api/predict")
def predict_api():
    customer = request.get_json(silent=True)
    if not isinstance(customer, dict):
        return jsonify(error="Send a JSON object containing the customer fields."), 400
    try:
        return jsonify(model.predict(customer))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400


@app.get("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
