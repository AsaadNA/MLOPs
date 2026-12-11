# Explainable ML App: Airline Passenger Satisfaction

**Machine Learning, Project 2: Building and Deploying an Explainable ML Application**
By **Asaad Noman Abbasi (36408)** & **M Afnan Ul Haq (36376)**

A web app that predicts whether an airline passenger is **satisfied** or **neutral/dissatisfied**, and explains *why* using **LIME** and **SHAP**.

🔗 **Live app:** http://119.13.188.160:5000 (use `http://`, not `https://`)

---

## Results at a glance

| Model | Test accuracy | Test F1 | Test ROC-AUC |
|---|---|---|---|
| Logistic Regression (interpretable baseline) | 0.875 | 0.853 | 0.927 |
| Logistic Regression with Elastic Net | 0.875 | 0.853 | 0.927 |
| Random Forest | 0.962 | 0.955 | 0.994 |
| **Gradient Boosting (final model)** | **0.963** | **0.957** | **0.995** |

Explanation evaluation on 30 random test passengers (medians): LIME fidelity R² 0.42, SHAP reconstruction error 5e-09, top-3 agreement 0.67, direction agreement 1.00.

---

## Dataset
[Airline Passenger Satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction) (Kaggle).
- 129,880 passengers (the Kaggle train and test files combined) and 22 input features
- Target: `satisfaction` (43.4% satisfied)
- The original zipped CSVs are included in `dataset/`, so no Kaggle login is needed.

---

## Project structure
The folders follow the five sections of the project brief.
```
1_data_and_models/          Section 1: EDA, model training, tuning, test results
    01_eda.ipynb
    02_modeling.ipynb
    experiments/            grid-search results and test metrics (CSV)
2_web_app/                  Section 2: Flask app + LIME/SHAP helpers
    app.py                  the web app
    templates/index.html    the web page
    explain.py              LIME, SHAP and agreement functions
    build_explainers.py     builds and saves the explainers (run once)
3_explanation_evaluation/   Section 3: 30-passenger evaluation, case studies, seed stability
    03_explanations.ipynb
    evaluation_30_passengers.csv
4_deployment_mlops/         Section 4: Docker deployment
    Dockerfile
    docker-compose.yml
5_report/                   Section 5: project report
dataset/                    original zipped Kaggle CSVs
artifacts/                  saved model, explainers and data split (loaded by the app)
requirements.txt            pinned Python dependencies
```

---

## Option A: Run the app with Docker (quickest)
You only need Docker. The saved model and explainers are already in `artifacts/`.

**1. Get the code**
```bash
git clone https://github.com/AsaadNA/MLOPs.git
cd MLOPs
```

**2. Build and start the app**
```bash
docker compose -f 4_deployment_mlops/docker-compose.yml up -d --build
```
(Add `sudo` in front if your user is not in the `docker` group.)

**3. Open the app** at http://localhost:5000

**4. Stop it** when you're done
```bash
docker compose -f 4_deployment_mlops/docker-compose.yml down
```

---

## Option B: Run the app with Python (no Docker)

**1. Create a virtual environment and install the libraries** (Python 3.12)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**2. Start the app**
```bash
python 2_web_app/app.py
```

**3. Open the app** at http://localhost:5000

---

## Option C: Reproduce everything from scratch
This re-creates all results and saved files. Do the Option B setup first, then:

**1. Install Jupyter** (only needed to run the notebooks)
```bash
pip install jupyter
```

**2. Explore the data** (optional: it creates no files)
```bash
cd 1_data_and_models
jupyter nbconvert --to notebook --execute --inplace 01_eda.ipynb
```

**3. Train and tune the models** (about 3 minutes). This saves the model to `artifacts/` and the experiment records to `1_data_and_models/experiments/`.
```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 02_modeling.ipynb
cd ..
```

**4. Build the LIME and SHAP explainers**, which are saved to `artifacts/`
```bash
python 2_web_app/build_explainers.py
```

**5. Evaluate the explanations**: 30 passengers, case studies and the seed check
```bash
cd 3_explanation_evaluation
jupyter nbconvert --to notebook --execute --inplace 03_explanations.ipynb
cd ..
```

**6. Run the app** using Option A or Option B.

> Every random step uses a fixed seed (`42`), so you should get the same results.

---

## How the app works
1. The user enters one passenger's details. The app **checks the input**: known categories, values inside the training-data ranges, and whole-number ratings from 0 to 5.
2. The saved **Gradient Boosting** model predicts the probability that the passenger is satisfied. **The model is never retrained.** It is loaded from `artifacts/`.
3. **LIME** and **SHAP** both explain that same probability. The app shows:
   - The prediction and both class probabilities
   - The LIME chart, local fidelity (R²), and the black-box vs surrogate prediction
   - The SHAP waterfall chart, baseline, reconstructed output and reconstruction error (probability scale)
   - Top-3 feature agreement and direction agreement between LIME and SHAP
   - A plain-language summary and the limitations of the explanations

---

## Main libraries
Python 3.12 · scikit-learn 1.9.1 · shap 0.54.1 · lime 0.2.0.1 · pandas 3.1.2 · flask 3.1.3 · gunicorn 27.0.1. All versions are pinned in `requirements.txt`.
