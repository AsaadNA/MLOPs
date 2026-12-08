"""
Airline Passenger Satisfaction: explainable prediction app (Streamlit).

Run locally from the project folder:
    streamlit run 2_web_app/app.py

The app LOADS the saved model and explainers from artifacts/. It never retrains.
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import shap

from explain import load_artifacts, explain_lime, explain_shap, agreement, fidelity_label

st.set_page_config(page_title="Airline Satisfaction Explainer", layout="wide")


# ------------------------------------------------------------------
# 1) Load the saved model and explainers (only once, then kept in memory)
# ------------------------------------------------------------------
@st.cache_resource          # Streamlit keeps the result, so the files are loaded only once
def get_artifacts():
    return load_artifacts()

model, info, lime_explainer, shap_explainer = get_artifacts()
FEATURES = info["features"]
CATEGORY_MAPS = info["category_maps"]

RATING_COLUMNS = ["Inflight wifi service", "Departure/Arrival time convenient", "Ease of Online booking",
                  "Gate location", "Food and drink", "Online boarding", "Seat comfort",
                  "Inflight entertainment", "On-board service", "Leg room service",
                  "Baggage handling", "Checkin service", "Inflight service", "Cleanliness"]


# ------------------------------------------------------------------
# 2) Input validation
# ------------------------------------------------------------------
def validate_input(values):
    """Return a list of problems with the input (an empty list means the input is fine).
    The limits are the ranges seen in the training data."""
    errors = []
    if not 7 <= values["Age"] <= 85:
        errors.append("Age must be between 7 and 85 (the range in the training data).")
    if not 31 <= values["Flight Distance"] <= 5000:
        errors.append("Flight distance must be between 31 and 5,000 miles.")
    for col in ["Departure Delay in Minutes", "Arrival Delay in Minutes"]:
        if not 0 <= values[col] <= 1600:
            errors.append(f"{col} must be between 0 and 1,600 minutes.")
    for col in RATING_COLUMNS:
        if values[col] not in [0, 1, 2, 3, 4, 5]:
            errors.append(f"{col} must be a whole number from 0 to 5.")
    for col, mapping in CATEGORY_MAPS.items():
        if values[col] not in mapping:
            errors.append(f"{col} must be one of: {', '.join(mapping)}.")
    return errors


# ------------------------------------------------------------------
# 3) The input form
# ------------------------------------------------------------------
st.title("✈️ Will this passenger be satisfied?")
st.write("Enter one passenger's details. The app predicts whether they are **satisfied**, "
         "and uses **LIME** and **SHAP** to explain *why* the model made that prediction.")

with st.form("passenger_form"):
    st.subheader("Passenger and trip")
    c1, c2, c3 = st.columns(3)
    values = {}
    values["Gender"] = c1.selectbox("Gender", ["Female", "Male"])
    values["Customer Type"] = c1.selectbox("Customer type", ["Loyal Customer", "disloyal Customer"])
    values["Age"] = c1.number_input("Age", min_value=7, max_value=85, value=40, step=1)
    values["Type of Travel"] = c2.selectbox("Type of travel", ["Business travel", "Personal Travel"])
    values["Class"] = c2.selectbox("Class", ["Business", "Eco Plus", "Eco"])
    values["Flight Distance"] = c2.number_input("Flight distance (miles)", min_value=31, max_value=5000, value=1000, step=10)
    values["Departure Delay in Minutes"] = c3.number_input("Departure delay (minutes)", min_value=0, max_value=1600, value=0, step=1)
    values["Arrival Delay in Minutes"] = c3.number_input("Arrival delay (minutes)", min_value=0, max_value=1600, value=0, step=1)

    st.subheader("Service ratings (1 = very poor, 5 = excellent, 0 = not applicable)")
    rating_cols = st.columns(4)
    for i, col in enumerate(RATING_COLUMNS):
        values[col] = rating_cols[i % 4].slider(col, min_value=0, max_value=5, value=3)

    submitted = st.form_submit_button("Predict and explain", type="primary")

# Stop here until the user presses the button
if not submitted:
    st.stop()

# Check the input before using it
errors = validate_input(values)
if errors:
    for e in errors:
        st.error(e)
    st.stop()

# Convert the input into the same numbers the model was trained on
# (for example "Business" -> 2), in the same column order
row_values = dict(values)
for col, mapping in CATEGORY_MAPS.items():
    row_values[col] = mapping[values[col]]
row = pd.DataFrame([row_values])[FEATURES].astype(float)


# ------------------------------------------------------------------
# 4) Prediction
# ------------------------------------------------------------------
prob_satisfied = model.predict_proba(row)[0, 1]
prediction = "Satisfied" if prob_satisfied >= 0.5 else "Neutral or Dissatisfied"

st.header("1. Prediction")
c1, c2, c3 = st.columns(3)
c1.metric("Predicted outcome", prediction)
c2.metric("P(Satisfied)", f"{prob_satisfied:.1%}")
c3.metric("P(Neutral or Dissatisfied)", f"{1 - prob_satisfied:.1%}")

# Run both explanation methods on the same passenger and the same model output
lime_result = explain_lime(lime_explainer, model, row)
shap_result = explain_shap(shap_explainer, model, row)
agree = agreement(lime_result["weights"], shap_result["values"])

st.info("**Both LIME and SHAP explain the same output: the probability that the passenger is "
        "Satisfied (probability scale, 0 to 1).** Positive values push towards Satisfied, negative values push away from it.")


# ------------------------------------------------------------------
# 5) LIME and SHAP side by side
# ------------------------------------------------------------------
st.header("2. Why did the model predict this?")
left, right = st.columns(2)

with left:
    st.subheader("LIME")
    st.caption("LIME fits a simple linear model to 5,000 fake passengers similar to this one.")
    fig = lime_result["explanation"].as_pyplot_figure(label=1)   # LIME's built-in bar chart
    fig.set_size_inches(7, 6)
    st.pyplot(fig, clear_figure=True)

    st.markdown("**LIME diagnostics**")
    r2 = lime_result["fidelity_r2"]
    st.table(pd.DataFrame({
        "Value": [f"{r2:.3f}  ({fidelity_label(r2)})",
                  f"{lime_result['model_prediction']:.3f}",
                  f"{lime_result['surrogate_prediction']:.3f}"]
    }, index=["Local weighted fidelity (R²)",
              "Black-box model prediction, P(Satisfied)",
              "LIME surrogate prediction, P(Satisfied)"]))

with right:
    st.subheader("SHAP")
    st.caption("SHAP starts from the average prediction (baseline) and shows how each feature moves it.")
    shap.plots.waterfall(shap_result["explanation"], max_display=10, show=False)   # SHAP waterfall plot
    fig = plt.gcf()
    fig.set_size_inches(7, 6)
    st.pyplot(fig, clear_figure=True)

    st.markdown("**SHAP diagnostics** (scale: probability of Satisfied)")
    st.table(pd.DataFrame({
        "Value": [f"{shap_result['baseline']:.4f}",
                  f"{shap_result['values'].sum():+.4f}",
                  f"{shap_result['reconstructed']:.4f}",
                  f"{shap_result['model_prediction']:.4f}",
                  f"{shap_result['error']:.2e}"]
    }, index=["Baseline (expected value)",
              "Sum of SHAP values",
              "Reconstructed output (baseline + sum)",
              "Black-box model prediction",
              "Absolute reconstruction error"]))
    st.caption("In the waterfall, categories are shown as numbers: Gender (Male=0, Female=1), "
               "Customer Type (disloyal=0, loyal=1), Type of Travel (Personal=0, Business=1), "
               "Class (Eco=0, Eco Plus=1, Business=2).")


# ------------------------------------------------------------------
# 6) Agreement between the two methods
# ------------------------------------------------------------------
st.header("3. Do LIME and SHAP agree?")
c1, c2, c3 = st.columns(3)
c1.markdown("**LIME top 3**\n\n" + "\n".join(f"1. {f}" for f in agree["lime_top3"]))
c2.markdown("**SHAP top 3**\n\n" + "\n".join(f"1. {f}" for f in agree["shap_top3"]))
with c3:
    st.metric("Top-3 agreement", f"{agree['top3_agreement']:.2f}",
              help="Number of features in both top-3 lists, divided by 3")
    if agree["direction_agreement"] is None:
        st.metric("Direction agreement", "n/a", help="No shared features to compare")
    else:
        st.metric("Direction agreement", f"{agree['direction_agreement']:.2f}",
                  help="Share of the shared features where both methods agree on the direction")


# ------------------------------------------------------------------
# 7) Plain-language explanation
# ------------------------------------------------------------------
st.header("4. In plain words")

# The 3 features SHAP says mattered most, described in words
reasons = []
for f in agree["shap_top3"]:
    effect = "made satisfaction **more** likely" if shap_result["values"][f] > 0 else "made satisfaction **less** likely"
    reasons.append(f"- **{f}** (value: {values[f]}) {effect}.")

if r2 > 0.7:
    reliability = "LIME's simple model fits well here, so its explanation is fairly reliable."
else:
    reliability = "LIME's simple model does **not** fit well here, so trust SHAP more than LIME for this passenger."

st.markdown(f"""
The model estimates a **{prob_satisfied:.0%} chance** that this passenger is satisfied, so it predicts **{prediction}**.

The three things that mattered most for this prediction were:
{chr(10).join(reasons)}

LIME and SHAP share **{len(agree['shared'])} of their top 3** reasons. {reliability}
""")

st.warning("""
**Limitations of these explanations**
- They explain what **the model** does, not what really makes passengers happy. They show patterns, not causes.
- The model is right about 96% of the time on test data, so this prediction can still be wrong.
- **LIME is random**: it uses fake passengers, so running it again can give slightly different results. Check its R².
- Some features are strongly linked (for example departure and arrival delay, or the comfort ratings), so the methods may split the credit between them differently.
- SHAP compares this passenger with an "average" passenger made from 100 training examples. A different comparison group would give different numbers.
""")
