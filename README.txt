Statistical & Time-Series Modeling Track - code
Run order (Python 3, numpy/scipy/pandas/scikit-learn/matplotlib/seaborn; statsmodels NOT required):
 1. python prep.py        -> base.pkl (region mapping + kNN fill)
 2. python stage1.py      -> fin.pkl / S1.json (bias diagnostics and filtered frames)
 3. python stage2a.py     -> occurrence (logistic) models, coef_logit.csv
 4. python stage2b.py     -> severity (zero-truncated NB), coef_ztnb.csv
 5. python stage2c.py     -> Poisson / NB / ZIP / ZINB / hurdle comparison (caches fits; re-run to resume)
 6. python stage2d.py     -> sensitivity of occurrence model to filter choices
 7. python stage3.py      -> rolling-origin backtest (cv_raw.csv, cv_metrics.csv)
 8. python stage3b.py     -> seasonal profiles, forecasts, figures
Input: Global_Landslide_Catalog_Cleaned_1.csv (path set in prep.py / stage1.py).
