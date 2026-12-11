"""
Airline Passenger Satisfaction: explainable prediction web app (Flask).

Run from the project folder:
    python 2_web_app/app.py          then open http://localhost:5000

The app only LOADS the saved model and explainers from artifacts/. It never retrains.
"""

import io
import base64
import threading
import matplotlib
matplotlib.use("Agg")                 # draw charts without a screen (needed on a server)
import matplotlib.pyplot as plt
import pandas as pd
import shap
from flask import Flask, render_template, request

from explain import load_artifacts, explain_lime, explain_shap, agreement, fidelity_label

app = Flask(__name__)

# Load the saved model and explainers ONCE, when the app starts
model, info, lime_explainer, shap_explainer = load_artifacts()
FEATURES = info["features"]
CATEGORIES = info["category_maps"]       # e.g. {"Class": {"Eco": 0, "Eco Plus": 1, "Business": 2}, ...}

# The server runs several threads. Matplotlib (the charts) is not safe to use from two threads
# at once, so only one request at a time may compute explanations and draw charts.
chart_lock = threading.Lock()

# Allowed (min, max) for the number inputs: the ranges seen in the training data
NUMBERS = {"Age": (7, 85), "Flight Distance": (31, 5000),
           "Departure Delay in Minutes": (0, 1600), "Arrival Delay in Minutes": (0, 1600)}

# The 14 service ratings: whole numbers from 0 (not applicable) to 5
RATINGS = [f for f in FEATURES if f not in CATEGORIES and f not in NUMBERS]

# Values shown in the form when the page first opens
DEFAULTS = {"Gender": "Female", "Customer Type": "Loyal Customer", "Type of Travel": "Business travel",
            "Class": "Business", "Age": 40, "Flight Distance": 1000,
            "Departure Delay in Minutes": 0, "Arrival Delay in Minutes": 0, **{r: 3 for r in RATINGS}}


def read_and_validate(form):
    """Read the submitted form. Return (values, errors); errors is empty if the input is fine."""
    values, errors = {}, []

    # Categories must be one of the known options
    for col, options in CATEGORIES.items():
        values[col] = form.get(col, "")
        if values[col] not in options:
            errors.append(f"{col}: choose one of {', '.join(options)}.")

    # Numbers and ratings must be numbers inside their allowed range
    limits = {**NUMBERS, **{r: (0, 5) for r in RATINGS}}
    for col, (low, high) in limits.items():
        try:
            values[col] = float(form.get(col, ""))
        except ValueError:
            errors.append(f"{col}: please enter a number.")
            continue
        if not low <= values[col] <= high:
            errors.append(f"{col}: must be between {low} and {high}.")
        if col in RATINGS and values[col] != int(values[col]):
            errors.append(f"{col}: must be a whole number.")
        if values[col] == int(values[col]):
            values[col] = int(values[col])      # show 40 instead of 40.0 on the page

    return values, errors


def chart_to_text(fig):
    """Turn a matplotlib chart into text (base64 PNG) so it can be shown inside the HTML page."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight", dpi=130)   # dpi 130 = sharper chart
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode()


@app.route("/", methods=["GET", "POST"])
def index():
    # First visit: just show the empty form
    if request.method == "GET":
        return render_template("index.html", values=DEFAULTS, categories=CATEGORIES,
                               numbers=NUMBERS, ratings=RATINGS)

    # Form was submitted: check the input first
    values, errors = read_and_validate(request.form)
    if errors:
        return render_template("index.html", values=values, categories=CATEGORIES,
                               numbers=NUMBERS, ratings=RATINGS, errors=errors)

    # Turn text categories into the numbers the model was trained on, in the right column order
    row = dict(values)
    for col, mapping in CATEGORIES.items():
        row[col] = mapping[values[col]]
    row = pd.DataFrame([row])[FEATURES].astype(float)

    # Prediction
    prob = model.predict_proba(row)[0, 1]                  # P(Satisfied)

    with chart_lock:                          # one request at a time from here (see chart_lock above)
        # Explanations (both explain P(Satisfied), on the probability scale)
        lime_result = explain_lime(lime_explainer, model, row)
        shap_result = explain_shap(shap_explainer, model, row)
        agree = agreement(lime_result["weights"], shap_result["values"])

        # Charts: LIME bar chart and SHAP waterfall
        lime_fig = lime_result["explanation"].as_pyplot_figure(label=1)
        lime_fig.set_size_inches(7, 8)          # taller chart, so all 22 feature labels are readable
        lime_chart = chart_to_text(lime_fig)
        shap.plots.waterfall(shap_result["explanation"], max_display=10, show=False)
        shap_chart = chart_to_text(plt.gcf())

    # Plain-language reasons: the top 3 SHAP features and whether each helped or hurt
    reasons = [(f, values[f], "more" if shap_result["values"][f] > 0 else "less") for f in agree["shap_top3"]]

    result = {
        "prediction": "Satisfied" if prob >= 0.5 else "Neutral or Dissatisfied",
        "prob": prob,
        "lime": lime_result, "lime_label": fidelity_label(lime_result["fidelity_r2"]),
        "shap": shap_result, "agree": agree, "reasons": reasons,
        "lime_chart": lime_chart, "shap_chart": shap_chart,
    }
    return render_template("index.html", values=values, categories=CATEGORIES,
                           numbers=NUMBERS, ratings=RATINGS, result=result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
