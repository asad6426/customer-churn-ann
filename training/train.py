"""Train the churn ANN, evaluate it on held-out customers and export it.

Split: 60% train, 20% validation (early stopping, threshold), 20% test.
The test set is used once, for the final numbers in reports/metrics.json.
"""
import json
import sys
from pathlib import Path

import keras
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from predictor import FEATURES, encode  # noqa: E402  (same encoding as the app)

SEED = 42
BLUE, ORANGE, INK, MUTED, GRID, SURFACE = (
    "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#ffffff")


def scores(y, probability, threshold):
    predicted = probability >= threshold
    return {
        "threshold": round(float(threshold), 2),
        "accuracy": round(accuracy_score(y, predicted), 4),
        "precision": round(precision_score(y, predicted, zero_division=0), 4),
        "recall": round(recall_score(y, predicted), 4),
        "f1": round(f1_score(y, predicted), 4),
        "roc_auc": round(roc_auc_score(y, probability), 4),
        "average_precision": round(average_precision_score(y, probability), 4),
    }


def best_threshold(y, probability):
    grid = np.arange(0.10, 0.91, 0.01)
    return float(round(grid[np.argmax([f1_score(y, probability >= t) for t in grid])], 2))


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=12)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / name, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def make_charts(y, ann, baseline, matrix, data):
    plt.rcParams.update({"axes.facecolor": SURFACE, "font.size": 10})

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p, color in (("Neural network", ann, BLUE), ("Logistic regression", baseline, ORANGE)):
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--", label="Random guess (AUC 0.500)")
    style(ax, "ROC curve on 2,000 test customers", "False positive rate", "True positive rate")
    ax.legend(frameon=False, loc="lower right", labelcolor=INK)
    save(fig, "roc_curve.png")

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(matrix, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#cce3fd", "#0f4a96"]))
    for (row, col), value in np.ndenumerate(matrix):
        ax.text(col, row, f"{value:,}", ha="center", va="center", fontsize=17,
                color="white" if value > matrix.max() / 2 else INK)
    style(ax, "Confusion matrix on the test set", "Predicted", "Actual")
    ax.grid(False)
    ax.set_xticks([0, 1], ["Stay", "Leave"])
    ax.set_yticks([0, 1], ["Stayed", "Left"])
    save(fig, "confusion_matrix.png")

    ages = pd.cut(data["Age"], [17, 29, 39, 49, 59, 100], labels=["18-29", "30-39", "40-49", "50-59", "60+"])
    panels = [("Geography", data["Geography"]), ("Age", ages), ("Products held", data["NumOfProducts"])]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, (title, groups) in zip(axes, panels):
        rate = data.groupby(groups, observed=True)["Exited"].mean() * 100
        bars = ax.bar(rate.index.astype(str), rate, width=0.55, color=BLUE)
        ax.bar_label(bars, fmt="%.0f%%", color=INK, padding=3)
        style(ax, f"Churn rate by {title.lower()}", "", "")
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 110)
    axes[0].set_ylabel("Customers who left (%)", color=MUTED)
    save(fig, "churn_by_group.png")


def main():
    keras.utils.set_random_seed(SEED)
    data = pd.read_csv(ROOT / "data" / "Churn_Modelling.csv")
    X = np.array([encode(row) for row in data.to_dict("records")])
    y = data["Exited"].to_numpy()

    X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=SEED)

    # Fit the scaler on training rows only, so nothing leaks from validation or test.
    scaler = StandardScaler().fit(X_train)
    train, val, test = map(scaler.transform, (X_train, X_val, X_test))

    model = keras.Sequential([
        keras.Input((len(FEATURES),)),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(8, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile("adam", "binary_crossentropy")
    history = model.fit(
        train, y_train, validation_data=(val, y_val), epochs=150, batch_size=32, verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)])

    def ann(rows):
        return model.predict(rows, verbose=0).ravel()

    threshold = best_threshold(y_val, ann(val))
    baseline = LogisticRegression(max_iter=1000).fit(train, y_train)
    base_val, base_test = (baseline.predict_proba(rows)[:, 1] for rows in (val, test))
    ann_test = ann(test)
    matrix = confusion_matrix(y_test, ann_test >= threshold)

    metrics = {
        "rows": {"train": len(train), "validation": len(val), "test": len(test)},
        "epochs_run": len(history.history["loss"]),
        "always_predict_stay_accuracy": round(float(1 - y_test.mean()), 4),
        "neural_network": scores(y_test, ann_test, threshold),
        "neural_network_at_0.5": scores(y_test, ann_test, 0.5),
        "logistic_regression": scores(y_test, base_test, best_threshold(y_val, base_val)),
        "confusion_matrix": {"rows_actual_columns_predicted": matrix.tolist()},
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    # The web app needs only these numbers, not TensorFlow.
    dense = [layer for layer in model.layers if isinstance(layer, keras.layers.Dense)]
    exported = {
        "features": FEATURES,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "threshold": threshold,
        "test_roc_auc": metrics["neural_network"]["roc_auc"],
        "layers": [
            {"activation": layer.activation.__name__,
             "weights": layer.get_weights()[0].tolist(),
             "bias": layer.get_weights()[1].tolist()} for layer in dense],
        # Keras outputs for a few rows, so tests can prove the export matches.
        "reference": {"inputs": X_test[:20].tolist(), "probabilities": ann_test[:20].tolist()},
    }
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "models" / "churn_ann.json").write_text(json.dumps(exported) + "\n")
    model.save(ROOT / "models" / "churn_ann.keras")

    make_charts(y_test, ann_test, base_test, matrix, data)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
