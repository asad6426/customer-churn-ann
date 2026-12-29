# Customer churn prediction with a neural network

A web app that estimates how likely a bank customer is to leave. A small neural
network is trained in Keras, then served by Flask using only NumPy, so the app is
light enough for free hosting.

![The app showing a prediction](reports/screenshot.png)

## Results

Measured on 2,000 customers that were not used for training or tuning:

| Model | ROC AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **Neural network, 26% threshold (used in the app)** | **0.851** | 84.5% | 62.3% | 60.2% | **0.613** |
| Neural network, 50% threshold | 0.851 | 85.3% | 82.6% | 34.9% | 0.491 |
| Logistic regression, 20% threshold | 0.775 | 70.2% | 37.7% | 71.7% | 0.495 |
| Always predict "stay" | 0.500 | 79.7% | - | 0% | - |

Only about 20% of customers leave, so accuracy alone is misleading. With the usual
50% threshold the network finds only 35% of the customers who leave. The 26%
threshold gave the best F1 score on the validation set. It finds 60% of them, at the
cost of more false alarms.

| ROC curve | Confusion matrix |
|---|---|
| ![ROC curve](reports/roc_curve.png) | ![Confusion matrix](reports/confusion_matrix.png) |

## What the data shows

![Churn rate by country, age and products held](reports/churn_by_group.png)

Customers in Germany leave about twice as often as those in France or Spain, and
churn peaks at ages 50 to 59. Of the 326 customers with three or four products, 86%
left.

## Run it

You need Python 3.12. On Windows, double-click `run_app.bat`. Or, in a terminal:

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000/.

To run the tests:

```bash
pip install -r requirements-dev.txt
pytest
```

## Retrain the model

```bash
pip install -r requirements-train.txt
python training/download_data.py
python training/train.py
```

This rewrites the files in `models/` and `reports/`. Results can differ slightly
between machines.

The network has 12 inputs, hidden layers of 16 and 8 ReLU units with 20% dropout
between them, and one sigmoid output. Data is split 60/20/20 into training,
validation and test sets. The scaler is fitted on training rows only.

## Put it online

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/asad6426/customer-churn-ann)

**Render:** use the button above, or push this repository to GitHub. In [Render](https://dashboard.render.com),
choose **New > Blueprint** and select the repository. It reads `render.yaml`.

**Docker:**

```bash
docker build -t customer-churn-ann .
docker run -p 8000:8000 customer-churn-ann
```

## API

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"CreditScore": 650, "Geography": "France", "Gender": "Female", "Age": 42,
       "Tenure": 5, "Balance": 75000, "NumOfProducts": 2, "HasCrCard": 1,
       "IsActiveMember": 1, "EstimatedSalary": 100000}'
```

```json
{"churn": false, "churn_probability": 0.1112, "prediction": "Likely to stay", "threshold": 0.26}
```

Invalid input returns status 400 with an `error` message. `GET /health` is a status check.

## Project layout

| Path | Contents |
|---|---|
| `app.py` | Flask pages and API |
| `predictor.py` | Input checks, encoding and the NumPy network |
| `training/` | Dataset download and training scripts |
| `models/` | Trained network as Keras and as JSON (the app uses the JSON) |
| `reports/` | Metrics and charts |
| `tests/` | Tests, including a check that NumPy matches Keras |

## Data and limits

The dataset is [Churn Modelling](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling)
from Kaggle: 10,000 bank customers in France, Germany and Spain. Kaggle lists its
licence as "Unknown", so the file is not included here. The download script fetches
it from a public GitHub mirror and verifies its checksum.

This is an academic project. The model uses gender, age and country, and has not been
checked for fairness, so it should not be used for decisions about real customers.
