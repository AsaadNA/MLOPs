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
