# Explainable ML App: Airline Passenger Satisfaction

Machine Learning Project 2: build, explain (LIME and SHAP) and deploy a classifier that predicts whether an airline passenger is **satisfied** or **neutral/dissatisfied**.

> Work in progress. Setup, reproduction steps and the deployed app link will be added as the project develops.

## Dataset
Airline Passenger Satisfaction, Kaggle (teejmahal20):
https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction

- 129,880 passengers (Kaggle train and test files combined), 22 input features
- Target: `satisfaction` (43.4% satisfied)
- The original zipped CSVs are in `dataset/`. Pandas reads them directly, so there's no need to unzip.

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Project structure
The folders follow the five sections of the project brief.
```
1_data_and_models/          Section 1: EDA, model training and tuning
2_web_app/                  Section 2: Streamlit app and LIME/SHAP helper functions
3_explanation_evaluation/   Section 3: evaluation on 30 test passengers, case studies, seed stability
4_deployment_mlops/         Section 4: deployment notes
5_report/                   Section 5: final report
dataset/                    Original zipped Kaggle CSVs
artifacts/                  Saved model and explainers loaded by the app (created in Section 1)
requirements.txt            Pinned dependencies
```

## Run the app with Docker
```bash
docker compose -f 4_deployment_mlops/docker-compose.yml up -d --build
```
Then open `http://<server-address>:5000`. See `4_deployment_mlops/README.md` for details.
