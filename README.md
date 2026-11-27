# Heart Disease Logistic Regression Pipeline

A binary classification pipeline built with `pandas`, `scikit-learn`, and `NumPy` to predict heart disease from clinical patient records. This repository covers data cleaning, preprocessing, model training, mathematical verification from scratch, and 2D decision boundary visualization.

## Repository Structure

```text
heart-disease-logistic_regression/
├── 01_heart_disease_logistic_regression.ipynb   # Full data cleaning, modeling, math verification, and plotting code
└── README.md          # Project overview, dataset details, and key takeaways
```

## Dataset Details

* **Source:** [Heart Failure Prediction Dataset (Kaggle)](https://kaggle.com)
* **Size:** 918 patient records, 11 clinical features, and 1 binary target (`HeartDisease`: `1` = Heart Disease, `0` = Normal).
* **Key Features:**
  * *Numerical:* `Age`, `RestingBP`, `Cholesterol`, `MaxHR`, `Oldpeak`
  * *Categorical / Binary:* `Sex`, `ChestPainType`, `FastingBS`, `RestingECG`, `ExerciseAngina`, `ST_Slope`
* **Data Cleaning:** Replaced physiological `0` placeholders in `RestingBP` (1 row) and `Cholesterol` (172 rows) with median values. One-hot encoded multi-category text features (`drop_first=True`) and standardized continuous features using `StandardScaler` after an 80/20 stratified train/test split.

## Results & Metrics Analysis

* **Test Accuracy:** **89.13%** using `scikit-learn`'s `LogisticRegression`.
* **Strongest Continuous Predictors:** Inspecting the learned weights (`coef_`) showed that `MaxHR` (`-0.305`) and `Oldpeak` (`+0.255`) carry the strongest influence among numerical features—lower maximum heart rates and higher ST depression increase predicted heart disease risk.
* **Math Verification:** Implemented the Sigmoid activation function and Binary Cross-Entropy (Log Loss) from scratch in `NumPy` using the trained model's weights and intercept. Both matched `scikit-learn`'s `predict_proba` and `log_loss` outputs to floating-point precision (`~1e-16`).

## Key Takeaways

* **Preprocessing Matters:** Imputing hidden `0` values in clinical lab columns and scaling continuous variables before training prevents skewed weights and ensures stable convergence.
* **Linear Decision Boundary:** Plotting the 2D decision boundary on `Oldpeak` vs. `MaxHR` illustrates how Logistic Regression separates classes with a straight hyperplane, while also showing why categorical ECG indicators (`ST_Slope`, `ChestPainType`) are necessary to resolve overlapping cases around `Oldpeak = 0` and reach ~89% accuracy.
