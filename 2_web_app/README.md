# Section 2: Web Application and Explainability

| File | What it does |
|---|---|
| `build_explainers.py` | Builds the LIME and SHAP explainers **once** and saves them to `../artifacts/` |
| `explain.py` | Small helper functions: `explain_lime()`, `explain_shap()`, `agreement()`, `fidelity_label()`. Also used by Section 3 |
| `app.py` | Flask app: reads one passenger from the form, checks the input, and shows the prediction, LIME and SHAP explanations, their diagnostics, the agreement between them, and a plain-language summary |
| `templates/index.html` | The single web page: input form on top, results below |

## Run it
From the project folder:
```bash
python 2_web_app/build_explainers.py   # only needed once (the explainers are already saved in artifacts/)
python 2_web_app/app.py               # then open http://localhost:5000
```

## How the explanations are set up
- **Same output:** both methods explain **P(Satisfied)** on the probability scale (LIME uses `predict_proba`; SHAP uses `TreeExplainer(..., model_output="probability")`).
- **Same features:** the model uses the 22 original columns (text categories turned into numbers with a fixed mapping), so every LIME weight and SHAP value belongs to one original input feature.
- **LIME fidelity** labels follow the course thresholds (Ch. 19): R² > 0.9 excellent, 0.7–0.9 good, 0.5–0.7 use with caution, ≤ 0.5 do not trust.
- **SHAP check:** baseline + sum of SHAP values should equal the model's prediction (the reconstruction error is shown).
- The LIME explainer is saved with `dill` because the standard `pickle` can't save it.
