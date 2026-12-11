# Section 3: Evaluation of Explanations

| File | What it does |
|---|---|
| `03_explanations.ipynb` | Runs LIME and SHAP on 30 random test passengers, with summary statistics, a global SHAP view (bar and beeswarm plots), three case studies, a 5-seed LIME stability check and a LIME kernel-width check. It uses the same `explain.py` functions as the web app |
| `evaluation_30_passengers.csv` | Per-passenger results (experiment record) |

## Key results (30 test passengers)
| Metric | Mean | Median |
|---|---|---|
| LIME fidelity (R²) | 0.441 | 0.421 |
| SHAP reconstruction error | 4.5e-09 | 5.1e-09 |
| Top-3 agreement | 0.656 | 0.667 |
| Direction agreement | 0.983 | 1.000 |

- SHAP is exact. LIME's fit is low for every passenger (no R² above 0.7), because the model is very non-linear and plain LIME gives nearly the same explanation to everyone.
- The two methods usually share 2 of their top 3 features, and almost always agree on direction.
- Global SHAP view: *Inflight wifi service* is the most important feature overall (mean |SHAP| 0.185), then *Type of Travel* (0.127) and *Customer Type* (0.066). Wifi is non-linear: ratings 2–3 push towards not satisfied, 0 and 5 towards satisfied.
- Seed check: the top 2 LIME features are identical across 5 seeds (CV about 3%). The 3rd feature swaps between wifi and online boarding (CV about 13–15%). No feature ever changes sign (sign consistency 1.0).
- Kernel width: smaller widths make LIME's R² worse (0.36 → 0.28 at width 1, 0 at width 0.5), so the low R² comes from the model's non-linearity, not from the setting.
