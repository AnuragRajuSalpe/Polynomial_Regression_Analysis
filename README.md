# 🏭 Manufacturing Data Analysis App

A Streamlit app for analyzing a numeric manufacturing dataset end to end: exploratory data analysis, feature scaling, **polynomial regression** to predict product quality, **pass/fail classification**, **K-Means clustering**, and a live prediction form.

Upload `manufacturing.csv`, choose a target column and preprocessing options in the sidebar, and work through eight tabs.

---

## Features

### Sidebar controls

| Section | Options |
|---------|---------|
| **Load data** | Upload a CSV, or let the app find `manufacturing.csv` automatically (current folder, script folder, its parent, Downloads, Desktop, Documents). Optional demo mode that injects artificial missing values (1% to 30% per column). Non-numeric columns are dropped automatically, and duplicate rows are removed by default. |
| **Target & preprocessing** | Target column (defaults to `Quality Rating` if present, otherwise the last column), imputation strategy (`median`, `mean`, `most_frequent`), scaler (`StandardScaler`, `MinMaxScaler`, `RobustScaler`, or none), test size (10% to 50%), random state. |
| **Regression options** | Maximum polynomial degree to test (2 to 8), cross-validation folds (3 to 10), and a tolerance used to pick the simplest good degree. |
| **Pass / Fail options** | A threshold slider: a product passes if the target is greater than or equal to it (defaults to 95 when that value is inside the target's range, otherwise the median). |

### Tabs

| Tab | What it does |
|-----|--------------|
| 📄 **Overview** | Row, column, missing-cell, and duplicate counts; data preview, dtypes, and descriptive statistics. |
| ❓ **Missing values** | Missing count and percentage per column, a bar chart, a missing-value map, and the imputed result. |
| 📊 **EDA** | Histograms with skewness, IQR outlier table, boxplots, correlation matrix, and a scatter plot of every feature against the target to show whether the relationship is a line or a curve. |
| 📏 **Scaling** | The scaling formulas, the factors learned from the training set, summary statistics of the scaled data, and a before/after histogram for any column. |
| 📈 **Polynomial regression** | Sweeps degrees 1 to the chosen maximum with train/test R² and cross-validated RMSE, auto-selects a degree (or lets you choose), shows R², MAE, and RMSE, residual diagnostics, a model comparison table, fitted curves for a single feature, and downloads for the degree table and the trained model. |
| ✅ **Pass / Fail** | Turns the target into a Pass/Fail label, trains three classifiers, and shows accuracy, precision, recall, F1, ROC-AUC, a classification report, a confusion matrix, an ROC curve, and feature importance for Random Forest. |
| 🧩 **Clustering** | K-Means with elbow and silhouette plots, a suggested best `k`, a 2D PCA view of the clusters, a cluster profile table (including pass rate per cluster), and a CSV download. |
| 🔮 **Predict** | Start from any existing row, edit the feature values, and get a predicted target value and a Pass probability. |

---

## How It Works

### Polynomial regression pipeline

```
Imputer → Scaler → PolynomialFeatures → Linear Regression
```

- Degree 1 is plain linear regression.
- Every step is part of a scikit-learn `Pipeline`, so the imputer and scaler are fitted only on the training data, including inside cross-validation. This avoids data leakage.
- **Automatic degree selection:** the app finds the best cross-validated RMSE, then picks the **smallest degree** whose CV-RMSE is within your tolerance of that best value. This favors simpler models. You can override it with the "Degree to use" dropdown.
- **Model comparison table:** Linear (degree 1), Polynomial (chosen degree), Ridge regression at three strengths (`alpha` = 0.01, 1, 100) on a degree one higher, and a Random Forest regressor (200 trees).
- An "accuracy-style" metric shows the share of test predictions within ± a tolerance you choose, in target units.

### Pass / Fail classification

- The label is created from the target: **Pass = target ≥ threshold**. The target itself is **not** used as a feature.
- The train/test split is stratified, and a **baseline accuracy** (always guessing the majority class) is shown so you can judge whether the models add value.
- Models: Logistic Regression, Logistic Regression with degree-3 polynomial features, and Random Forest (200 trees). The app pre-selects the model with the best F1 score for inspection.

### Clustering

- Selected features are imputed and standardized, then clustered with K-Means for `k = 2` to your chosen maximum.
- Silhouette scores are computed on a sample of up to 2,000 rows for speed.
- The cluster profile shows the mean of every column per cluster, the number of rows, and the pass rate, which helps spot clusters that correspond to good or bad production runs.

### Performance

Expensive steps (degree sweep, model comparison, classifier training, clustering sweep) are cached with Streamlit's caching, so changing unrelated widgets doesn't retrain everything.

---

## Requirements

- Python 3.9 or newer
- `streamlit`, `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `joblib`

Version note: `matplotlib` **3.9 or newer** is needed because the code uses the `tick_labels` argument in `boxplot`.

```bash
pip install streamlit pandas numpy matplotlib scikit-learn joblib
```

---

## Run the App

Put the script and `manufacturing.csv` in the same folder, then run:

```bash
streamlit run manufacturing_analysis.py
```

The app opens in your browser, usually at `http://localhost:8501`. If the CSV isn't found automatically, upload it from the sidebar.

---

## Dataset

The app expects a CSV of **numeric** manufacturing measurements, such as process settings and derived features, plus a numeric quality measure to use as the target. Non-numeric columns are ignored, and at least two numeric columns are required.

If a column named `Quality Rating` exists it is selected as the target by default. Any other numeric column can be chosen in the sidebar.

---

## Downloads

- **Degree comparison table** (CSV) from the Polynomial regression tab
- **Trained polynomial regression model** (`.joblib`) from the Polynomial regression tab
- **Clustered data** (CSV, with cluster and pass labels) from the Clustering tab

Load the saved model in your own code with:

```python
import joblib
model = joblib.load("poly_regression_model.joblib")
model.predict(new_data)   # new_data: a DataFrame with the same feature columns
```

---

## Notes and Limitations

- The demo missing-value injection blanks cells in every column, including the target. Rows with a missing target are excluded from training.
- The Pass/Fail label is derived from the target, so it measures how well the models separate high and low values of that same quantity, not an independently recorded outcome.
- The Predict tab clips regression output to the range of target values seen in the data.
- Polynomial regression without scaling can be numerically unstable on large-valued columns. The app warns you if you select "None".
- Model training uses mostly default hyperparameters, with no extensive tuning.

---

## Possible Improvements

- Add Lasso, Elastic Net, or gradient boosting models to the regression comparison.
- Add learning curves and permutation importance for the regressors.
- Add probability calibration and threshold tuning for the classifiers.
- Add DBSCAN or hierarchical clustering as alternatives to K-Means.
