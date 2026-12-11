# Section 1: Dataset and Model Development

| File | What it does |
|---|---|
| `01_eda.ipynb` | Explore and clean the data: target balance, missing values, feature plots, correlations |
| `02_modeling.ipynb` | Train/test split, comparison of missing-value methods (departure delay, mean, median, KNN), Logistic Regression and Elastic Net baselines vs Random Forest and Gradient Boosting, tuning with cross-validation, test-set metrics, train vs test overfitting check, accuracy vs interpretability discussion |
| `experiments/` | Grid-search results for each model, the missing-value comparison, the train vs test table and the final test-set metrics (CSV) |

## Results (held-out test set, 25,976 passengers)
| Model | CV ROC-AUC | Test accuracy | Test F1 | Test ROC-AUC |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.9260 | 0.8746 | 0.8527 | 0.9271 |
| Logistic Regression (Elastic Net) | 0.9261 | 0.8745 | 0.8527 | 0.9271 |
| Random Forest | 0.9937 | 0.9618 | 0.9553 | 0.9939 |
| **Gradient Boosting (final)** | **0.9946** | **0.9629** | **0.9566** | **0.9947** |

Final model: `GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=5)`, saved to `../artifacts/model.joblib`.

## Extra checks
- **Missing values:** filling the 393 missing arrival delays with the same row's departure delay is the most accurate method (average error 5.2 min vs KNN 9.6, median 15.1, mean 20.2). The model score is the same for all methods (CV ROC-AUC 0.9876–0.9879), so we keep it.
- **Elastic Net:** same accuracy as plain Logistic Regression, but it sets *Departure Delay* and *Flight Distance* to 0, which removes the confusing opposite signs of the two correlated delay features.
- **Overfitting (train vs test accuracy):** Gradient Boosting 0.967 vs 0.963 (gap 0.4 points), Random Forest 1.000 vs 0.962 (gap 3.8 points, overfits), Logistic Regression 0.874 vs 0.875 (no gap).
