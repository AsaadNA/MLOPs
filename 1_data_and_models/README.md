# Section 1: Dataset and Model Development

| File | What it does |
|---|---|
| `01_eda.ipynb` | Explore and clean the data: target balance, missing values, feature plots, correlations |
| `02_modeling.ipynb` | Train/test split, Logistic Regression baseline vs Random Forest and Gradient Boosting, tuning with cross-validation, test-set metrics, accuracy vs interpretability discussion |
| `experiments/` | Grid-search results for each model and the final test-set metrics (CSV) |

## Results (held-out test set, 25,976 passengers)
| Model | CV ROC-AUC | Test accuracy | Test F1 | Test ROC-AUC |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.9260 | 0.8746 | 0.8527 | 0.9271 |
| Random Forest | 0.9937 | 0.9618 | 0.9553 | 0.9939 |
| **Gradient Boosting (final)** | **0.9946** | **0.9629** | **0.9566** | **0.9947** |

Final model: `GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=5)`, saved to `../artifacts/model.joblib`.
