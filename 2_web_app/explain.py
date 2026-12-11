"""
Helper functions for LIME and SHAP.

The web app (app.py) and the evaluation notebook (Section 3) both use these functions,
so every explanation is calculated in exactly the same way.

Every function works on ONE passenger, given as a one-row pandas DataFrame
with the 22 feature columns (already converted to numbers).
"""

import joblib
import dill
import numpy as np
import pandas as pd
from pathlib import Path
from lime.lime_tabular import LimeTabularExplainer

# Folder where all saved files live: <project>/artifacts
ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"


def make_lime_explainer(training_data, info, seed=42, kernel_width=None):
    """Create a LIME explainer. Used by build_explainers.py (seed 42) and by the
    seed-stability and kernel-width checks in Section 3.

    kernel_width controls how "local" LIME is: fake passengers closer than about this
    distance get most of the weight. None = LIME's default, 0.75 * sqrt(number of features)."""
    features = info["features"]

    # The 4 text columns were turned into numbers (for example Class: Eco=0, Eco Plus=1, Business=2).
    # We tell LIME which columns they are, and give it the text names so the plots are readable.
    categorical_features = [features.index(col) for col in info["category_maps"]]
    categorical_names = {}
    for col, mapping in info["category_maps"].items():
        # mapping looks like {"Eco": 0, "Eco Plus": 1, "Business": 2}, so sort the names by their number
        categorical_names[features.index(col)] = sorted(mapping, key=mapping.get)

    return LimeTabularExplainer(
        training_data=training_data.values,               # numbers only (numpy array)
        feature_names=features,
        class_names=["Neutral/Dissatisfied", "Satisfied"],
        categorical_features=categorical_features,
        categorical_names=categorical_names,
        mode="classification",                             # we predict a class, so LIME explains its probability
        random_state=seed,                                 # fixed seed, so results can be reproduced
        kernel_width=kernel_width,                         # None = LIME's default
    )


def load_artifacts():
    """Load the saved model and explainers. Nothing is trained here."""
    model = joblib.load(ARTIFACTS / "model.joblib")
    info = joblib.load(ARTIFACTS / "feature_info.joblib")
    shap_explainer = joblib.load(ARTIFACTS / "shap_explainer.joblib")
    with open(ARTIFACTS / "lime_explainer.dill", "rb") as f:
        lime_explainer = dill.load(f)
    return model, info, lime_explainer, shap_explainer


# ------------------------------------------------------------------
# LIME
# ------------------------------------------------------------------
def explain_lime(lime_explainer, model, row):
    """Explain one passenger with LIME.

    LIME creates 5,000 fake passengers around this one, asks the model about each,
    and fits a simple weighted linear model (the "surrogate") to the answers.
    """
    features = list(row.columns)

    # LIME sends plain numpy arrays, but our model was trained on a DataFrame
    # with column names, so we wrap the arrays back into a DataFrame first.
    def predict_fn(data):
        return model.predict_proba(pd.DataFrame(data, columns=features))

    exp = lime_explainer.explain_instance(
        row.values[0],                 # the passenger as a plain list of numbers
        predict_fn,                    # how LIME asks the model for probabilities
        num_features=len(features),    # give a weight to ALL 22 features (needed to rank them)
        num_samples=5000,              # number of fake passengers
        labels=(1,),                   # explain class 1 = "Satisfied"
    )

    # exp.as_map()[1] is a list of (feature number, weight) pairs for class 1.
    # We turn it into a Series indexed by feature NAME, so it maps back to the original inputs.
    weights = pd.Series({features[i]: w for i, w in exp.as_map()[1]})
    weights = weights.reindex(features)     # put the features back in their normal order

    return {
        "explanation": exp,                                       # used for the LIME plot
        "weights": weights,                                       # one weight per feature
        "fidelity_r2": exp.score,                                 # local weighted R²: how well the surrogate fits
        "surrogate_prediction": exp.local_pred[0],                # P(satisfied) from the simple surrogate
        "model_prediction": model.predict_proba(row)[0, 1],       # P(satisfied) from the real model
    }


def fidelity_label(r2):
    """Turn LIME's R² into words, using the thresholds from the course (Chapter 19)."""
    if r2 > 0.9:
        return "Excellent"
    elif r2 > 0.7:
        return "Good"
    elif r2 > 0.5:
        return "Use with caution"
    else:
        return "Do not trust"


# ------------------------------------------------------------------
# SHAP
# ------------------------------------------------------------------
def explain_shap(shap_explainer, model, row):
    """Explain one passenger with SHAP (scale: probability of 'Satisfied').

    SHAP starts from the baseline (the average prediction over the background passengers)
    and gives each feature a share of the difference between the baseline and this prediction.
    """
    sv = shap_explainer(row)                         # SHAP result for this one row

    values = pd.Series(sv.values[0], index=row.columns)   # one SHAP value per feature
    baseline = sv.base_values[0]                     # expected value = average prediction
    reconstructed = baseline + values.sum()          # baseline + all SHAP values
    model_prediction = model.predict_proba(row)[0, 1]

    return {
        "explanation": sv[0],                        # used for the waterfall plot
        "values": values,
        "baseline": baseline,
        "reconstructed": reconstructed,
        "model_prediction": model_prediction,
        "error": abs(reconstructed - model_prediction),   # should be (almost) 0
    }


# ------------------------------------------------------------------
# Agreement between LIME and SHAP
# ------------------------------------------------------------------
def agreement(lime_weights, shap_values):
    """Compare the top-3 features of LIME and SHAP.

    1) Rank features by ABSOLUTE importance (ignore the sign) and take the top 3 of each.
    2) Top-3 agreement = (number of features in both top-3 lists) / 3
    3) Direction agreement = for the shared features, the share where both methods
       agree on the direction (both push "Satisfied" up, or both push it down).
    """
    lime_top3 = list(lime_weights.abs().sort_values(ascending=False).index[:3])
    shap_top3 = list(shap_values.abs().sort_values(ascending=False).index[:3])

    shared = [f for f in lime_top3 if f in shap_top3]
    top3_agreement = len(shared) / 3

    if len(shared) > 0:
        # np.sign gives +1 for positive, -1 for negative
        same_direction = [np.sign(lime_weights[f]) == np.sign(shap_values[f]) for f in shared]
        direction_agreement = sum(same_direction) / len(shared)
    else:
        direction_agreement = None      # no shared features, so nothing to compare

    return {
        "lime_top3": lime_top3,
        "shap_top3": shap_top3,
        "shared": shared,
        "top3_agreement": top3_agreement,
        "direction_agreement": direction_agreement,
    }
