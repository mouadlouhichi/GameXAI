# Experiment protocol

## Flat clustering

Complete-case dataset (383,585 observations). Ten predictors: PM10, SO2, NO2, CO, O3, TEMP, PRES, DEWP, RAIN and WSPM. Standardize before K-Means. Compare k=2,3,4 with one and ten initializations; fix the three-cluster ten-initialization configuration for descriptive analysis. Use a 10,000-observation silhouette sample. Fit multiclass LightGBM on unscaled predictors and induced labels. TreeSHAP summaries are in-sample, with representative observations selected by median mean absolute attribution within each cluster.

## Nested clustering

All 420,768 station-hour observations. Random 80/20 split, seed 42; chronological split holds out the latest fifth of distinct calendar months. Ten continuous predictors (PM2.5, PM10, SO2, NO2, CO, O3, TEMP, PRES, DEWP, WSPM); sixteen wind direction indicators and a missing category. Training-only median imputation and standardization. Parent K-Means: k=3, up to 30,000 fitting rows, three initializations, 100 iterations. Child K-Means: candidates k=2,3,4, up to 15,000 fitting rows and 1,500 training selection rows per parent. All training rows receive assignments and train the corresponding surrogate. LightGBM: 80 estimators, learning rate 0.05, 31 leaves, seed 42, deterministic column-wise training, two threads.

Explain assigned-class raw margins on up to 600 held-out observations per parent. Report parent mean absolute attribution, weighted child mean absolute attribution, and the signed parent-minus-child residual. Verify aggregation of a common parent attribution function on the same observations; the independent-surrogate residual compares different output functions.

## Explanation validation

Matched perturbations on 60 held-out observations per task, three feature groups, training medians and modal wind direction, 30 random orders, 1,000 LIME perturbations and 5,000 paired resamples. Wind direction is treated as one group by summing its signed credits. Compactness is the number of features accounting for 90% of absolute credit. Stability includes fixed-label surrogate refits, conditional child refits and joint temporal month bootstraps (seeds 43–46). Seasonal sensitivity compares monthly-centered and original partitions.

Fidelity measures agreement with fitted cluster assignments. Paired intervals describe perturbation effects conditional on the fitted models. Chronological validation concerns later observations at represented stations. Resource measurements are specific to the fitting and explanation budgets.

The dependency manifest pins a portable Python environment; generated results record installed versions and input hashes. The recorded experimental configuration uses Python 3.12, NumPy 1.26.4, pandas 3.0.6, SciPy 1.17.1, scikit-learn 1.9.1, LightGBM 4.6.0, SHAP 0.49.1, LIME 0.2.0.1 and Matplotlib 3.11.2. A separate dependency file specifies those recorded versions. Numerical agreement across environments should be checked using the exported manifests and tables.
