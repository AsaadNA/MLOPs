"""
Step 1 of Section 2: build the LIME and SHAP explainers ONCE and save them.

Run this one time (after notebook 02 has created the model):
    python 2_web_app/build_explainers.py

The web app then only LOADS these saved files. It never builds or trains anything.
"""

import joblib                                    # save / load Python objects
import dill                                      # like joblib, but can also save the LIME explainer (see note below)
import shap                                      # SHAP library
from lime.lime_tabular import LimeTabularExplainer   # LIME for tables
from pathlib import Path                         # build file paths that work on any computer

# Folder where all saved files live: <project>/artifacts
ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"

# ---------------------------------------------------------------
# 1) Load what Section 1 saved
# ---------------------------------------------------------------
model = joblib.load(ARTIFACTS / "model.joblib")              # the trained Gradient Boosting model
background = joblib.load(ARTIFACTS / "background.joblib")    # 100 random TRAINING passengers
info = joblib.load(ARTIFACTS / "feature_info.joblib")        # feature names + category mappings
split = joblib.load(ARTIFACTS / "data_split.joblib")         # the train/test split

features = info["features"]
X_train = split["X_train"]

# ---------------------------------------------------------------
# 2) LIME explainer
# ---------------------------------------------------------------
# LIME needs some training data to learn what "normal" values look like
# (for example the quartiles of Age), so it can create realistic fake passengers
# around the one we explain. 5,000 training rows are plenty for that.
lime_training_data = X_train.sample(5000, random_state=42)

# The 4 text columns were turned into numbers (for example Class: Eco=0, Eco Plus=1, Business=2).
# We tell LIME which columns they are, and give it the text names so the plots are readable.
categorical_features = [features.index(col) for col in info["category_maps"]]
categorical_names = {}
for col, mapping in info["category_maps"].items():
    # mapping looks like {"Eco": 0, "Eco Plus": 1, "Business": 2}, so sort the names by their number
    names_in_order = sorted(mapping, key=mapping.get)
    categorical_names[features.index(col)] = names_in_order

lime_explainer = LimeTabularExplainer(
    training_data=lime_training_data.values,          # numbers only (numpy array)
    feature_names=features,
    class_names=["Neutral/Dissatisfied", "Satisfied"],
    categorical_features=categorical_features,
    categorical_names=categorical_names,
    mode="classification",                             # we predict a class, so LIME explains its probability
    random_state=42,                                   # fixed seed, so results can be reproduced
)

# Note: the normal joblib/pickle cannot save the LIME explainer (it contains a small
# "lambda" function inside). The dill library works the same way but can save it.
with open(ARTIFACTS / "lime_explainer.dill", "wb") as f:
    dill.dump(lime_explainer, f)

# ---------------------------------------------------------------
# 3) SHAP explainer (the same pattern as the course, Chapter 20)
# ---------------------------------------------------------------
# - TreeExplainer: the fast, exact SHAP method for tree models such as Gradient Boosting
# - data=background: the "average passenger" that every explanation starts from (the baseline)
# - model_output="probability": explain the PROBABILITY of "Satisfied", the same output
#   LIME explains, so the two methods can be compared fairly
shap_explainer = shap.TreeExplainer(model, data=background, model_output="probability")
joblib.dump(shap_explainer, ARTIFACTS / "shap_explainer.joblib")

print("Saved:", ARTIFACTS / "lime_explainer.dill")
print("Saved:", ARTIFACTS / "shap_explainer.joblib")
