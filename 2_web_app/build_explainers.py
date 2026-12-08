"""
Step 1 of Section 2: build the LIME and SHAP explainers ONCE and save them.

Run this one time (after notebook 02 has created the model):
    python 2_web_app/build_explainers.py

The web app then only LOADS these saved files. It never builds or trains anything.
"""

import joblib                                    # save / load Python objects
import dill                                      # like joblib, but can also save the LIME explainer (see note below)
import shap                                      # SHAP library
from explain import ARTIFACTS, make_lime_explainer

# ---------------------------------------------------------------
# 1) Load what Section 1 saved
# ---------------------------------------------------------------
model = joblib.load(ARTIFACTS / "model.joblib")              # the trained Gradient Boosting model
background = joblib.load(ARTIFACTS / "background.joblib")    # 100 random TRAINING passengers
info = joblib.load(ARTIFACTS / "feature_info.joblib")        # feature names + category mappings
split = joblib.load(ARTIFACTS / "data_split.joblib")         # the train/test split

# ---------------------------------------------------------------
# 2) LIME explainer
# ---------------------------------------------------------------
# LIME needs some training data to learn what "normal" values look like
# (for example the quartiles of Age), so it can create realistic fake passengers
# around the one we explain. 5,000 training rows are plenty for that.
lime_training_data = split["X_train"].sample(5000, random_state=42)
lime_explainer = make_lime_explainer(lime_training_data, info, seed=42)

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
