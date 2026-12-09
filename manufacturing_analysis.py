import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error, accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix,
    classification_report, silhouette_score,
)

st.set_page_config(page_title="Manufacturing Analysis", page_icon="🏭", layout="wide")
st.title("🏭 Manufacturing Data – EDA, Polynomial Regression, Pass/Fail & Clustering")


# Small helper functions

def show(fig):
    st.pyplot(fig)
    plt.close(fig)


@st.cache_data(show_spinner=False)
def load_csv_bytes(data):
    return pd.read_csv(io.BytesIO(data))


def find_local(name="manufacturing.csv"):
    here = Path(__file__).resolve().parent
    home = Path.home()
    for folder in [Path.cwd(), here, here.parent, home / "Downloads", home / "Desktop", home / "Documents"]:
        p = folder / name
        if p.exists():
            return p
    return None


def inject_missing(df, frac, seed=42):
    rng = np.random.default_rng(seed)
    out = df.copy()
    for c in out.columns:
        out.loc[rng.random(len(out)) < frac, c] = np.nan
    return out


def make_scaler(name):
    return {"StandardScaler": StandardScaler(), "MinMaxScaler": MinMaxScaler(),
            "RobustScaler": RobustScaler(), "None": "passthrough"}[name]


def make_model(degree, strategy, scaler_name, regressor=None):
    return Pipeline([
        ("imputer", SimpleImputer(strategy=strategy)),
        ("scaler", make_scaler(scaler_name)),
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
        ("reg", regressor if regressor is not None else LinearRegression()),
    ])


def reg_scores(model, name, Xtr, ytr, Xte, yte):
    p_tr, p_te = model.predict(Xtr), model.predict(Xte)
    return {"model": name, "R2_train": r2_score(ytr, p_tr), "R2_test": r2_score(yte, p_te),
            "MAE_test": mean_absolute_error(yte, p_te),
            "RMSE_test": float(np.sqrt(mean_squared_error(yte, p_te)))}


def iqr_table(df):
    rows = []
    for c in df.columns:
        s = df[c].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        rows.append({"column": c, "Q1": q1, "Q3": q3, "lower_bound": lo, "upper_bound": hi,
                     "n_outliers": int(((s < lo) | (s > hi)).sum())})
    return pd.DataFrame(rows)


# These functions are cached because they can take some time.
@st.cache_data(show_spinner=False)
def degree_sweep(X_train, y_train, X_test, y_test, max_degree, folds, strategy, scaler_name, seed):
    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    rows = []
    for d in range(1, max_degree + 1):
        try:
            m = make_model(d, strategy, scaler_name).fit(X_train, y_train)
            cv = -cross_val_score(make_model(d, strategy, scaler_name), X_train, y_train, cv=kf,
                                  scoring="neg_root_mean_squared_error").mean()
            s = reg_scores(m, f"degree {d}", X_train, y_train, X_test, y_test)
            rows.append({"degree": d, "R2_train": s["R2_train"], "R2_test": s["R2_test"],
                         "MAE_test": s["MAE_test"], "RMSE_test": s["RMSE_test"], "CV_RMSE": cv})
        except Exception:
            rows.append({"degree": d, "R2_train": np.nan, "R2_test": np.nan,
                         "MAE_test": np.nan, "RMSE_test": np.nan, "CV_RMSE": np.nan})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def compare_regressors(X_train, y_train, X_test, y_test, degree, strategy, scaler_name, seed):
    rows = [reg_scores(make_model(1, strategy, scaler_name).fit(X_train, y_train),
                       "Linear (degree 1)", X_train, y_train, X_test, y_test),
            reg_scores(make_model(degree, strategy, scaler_name).fit(X_train, y_train),
                       f"Polynomial (degree {degree})", X_train, y_train, X_test, y_test)]
    for a in [0.01, 1, 100]:
        m = make_model(degree + 1, strategy, scaler_name, Ridge(alpha=a)).fit(X_train, y_train)
        rows.append(reg_scores(m, f"Ridge alpha={a}, degree {degree + 1}", X_train, y_train, X_test, y_test))
    rf = Pipeline([("imputer", SimpleImputer(strategy=strategy)),
                   ("reg", RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=-1))])
    rf.fit(X_train, y_train)
    rows.append(reg_scores(rf, "Random Forest", X_train, y_train, X_test, y_test))
    return pd.DataFrame(rows)


@st.cache_resource(show_spinner=False)
def run_classifiers(X_train, y_train, X_test, y_test, strategy, seed):
    models = {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy=strategy)), ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000))]),
        "Logistic + Polynomial (deg 3)": Pipeline([
            ("imputer", SimpleImputer(strategy=strategy)), ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(3, include_bias=False)), ("scaler2", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000))]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy=strategy)),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1))]),
    }
    rows, fitted = [], {}
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        fitted[name] = clf
        pred, proba = clf.predict(X_test), clf.predict_proba(X_test)[:, 1]
        rows.append({"model": name, "Accuracy": accuracy_score(y_test, pred),
                     "Precision": precision_score(y_test, pred, zero_division=0),
                     "Recall": recall_score(y_test, pred, zero_division=0),
                     "F1": f1_score(y_test, pred, zero_division=0),
                     "ROC_AUC": roc_auc_score(y_test, proba)})
    return pd.DataFrame(rows), fitted


@st.cache_data(show_spinner=False)
def prep_cluster_matrix(Xc_raw, strategy):
    return StandardScaler().fit_transform(SimpleImputer(strategy=strategy).fit_transform(Xc_raw))


@st.cache_data(show_spinner=False)
def cluster_sweep(Xc_raw, strategy, k_max):
    Xs = prep_cluster_matrix(Xc_raw, strategy)
    ks, inertia, sil = list(range(2, k_max + 1)), [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs)
        inertia.append(km.inertia_)
        sil.append(silhouette_score(Xs, km.labels_, sample_size=min(2000, len(Xs)), random_state=42))
    return ks, inertia, sil


# Sidebar settings

st.sidebar.header("1️⃣ Load data")
uploaded = st.sidebar.file_uploader("Upload manufacturing.csv", type=["csv"])

if uploaded is not None:
    raw_df = load_csv_bytes(uploaded.getvalue())
else:
    local = find_local()
    if local is None:
        st.info("👈 Upload **manufacturing.csv** in the sidebar to begin "
                "(or place it next to this app file).")
        st.stop()
    raw_df = load_csv_bytes(local.read_bytes())
    st.sidebar.info(f"Using local file: {local}")

demo_missing = st.sidebar.checkbox("Inject artificial missing values (demo)", value=False)
df = inject_missing(raw_df, st.sidebar.slider("Fraction missing per column", 0.01, 0.30, 0.05, 0.01)) \
    if demo_missing else raw_df.copy()

non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
if non_numeric:
    st.sidebar.warning(f"Non-numeric columns ignored: {', '.join(non_numeric)}")
    df = df.drop(columns=non_numeric)

if st.sidebar.checkbox("Remove duplicate rows", value=True):
    df = df.drop_duplicates().reset_index(drop=True)

if df.shape[1] < 2:
    st.error("Need at least two numeric columns.")
    st.stop()

st.sidebar.header("2️⃣ Target & preprocessing")
cols = df.columns.tolist()
default_t = cols.index("Quality Rating") if "Quality Rating" in cols else len(cols) - 1
TARGET = st.sidebar.selectbox("Target column", cols, index=default_t)
strategy = st.sidebar.selectbox("Imputation strategy", ["median", "mean", "most_frequent"])
scaler_name = st.sidebar.selectbox("Scaler", ["StandardScaler", "MinMaxScaler", "RobustScaler", "None"])
if scaler_name == "None":
    st.sidebar.warning("Without scaling, polynomial regression on large-valued columns is numerically unstable.")
test_size = st.sidebar.slider("Test size", 0.1, 0.5, 0.2, 0.05)
seed = int(st.sidebar.number_input("Random state", value=0, step=1))

st.sidebar.header("3️⃣ Regression options")
max_degree = st.sidebar.slider("Max polynomial degree to test", 2, 8, 6)
folds = st.sidebar.slider("Cross-validation folds", 3, 10, 5)
tolerance = st.sidebar.number_input("Pick smallest degree within this CV-RMSE of the best (target units)",
                                    min_value=0.0, value=0.5, step=0.1)

# Prepare the data for training
valid_rows = df[TARGET].notna()
X = df.loc[valid_rows].drop(columns=[TARGET])
y = df.loc[valid_rows, TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed)

st.sidebar.header("4️⃣ Pass / Fail options")
y_min, y_max = float(y.min()), float(y.max())
thr_default = 95.0 if y_min <= 95.0 <= y_max else float(y.median())
threshold = st.sidebar.slider("Pass if target ≥", y_min, y_max, thr_default, step=max((y_max - y_min) / 200, 0.01))

# =============================================================================
# Main sections of the app
# =============================================================================
tab_over, tab_miss, tab_eda, tab_scale, tab_reg, tab_cls, tab_clu, tab_pred = st.tabs([
    "📄 Overview", "❓ Missing values", "📊 EDA", "📏 Scaling",
    "📈 Polynomial regression", "✅ Pass / Fail", "🧩 Clustering", "🔮 Predict"])

# Overview
with tab_over:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", df.shape[0])
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing cells", int(df.isna().sum().sum()))
    c4.metric("Duplicate rows", int(df.duplicated().sum()))
    st.subheader("Preview")
    st.dataframe(df.head(20))
    st.subheader("Data types")
    st.dataframe(pd.DataFrame({"dtype": df.dtypes.astype(str), "non_null": df.notna().sum(),
                               "unique": df.nunique()}))
    st.subheader("Descriptive statistics")
    st.dataframe(df.describe().T)
    st.caption(f"Target: **{TARGET}**  |  Features: {', '.join(X.columns)}")

# Missing values
with tab_miss:
    miss = pd.DataFrame({"missing_count": df.isna().sum(), "missing_%": (df.isna().mean() * 100).round(2)})
    st.dataframe(miss)
    if df.isna().sum().sum() == 0:
        st.success("No missing values. Tick the demo checkbox in the sidebar to simulate some.")
    else:
        fig, ax = plt.subplots(figsize=(8, 3))
        miss["missing_%"].plot(kind="bar", ax=ax, color="tomato")
        ax.set_ylabel("% missing")
        show(fig)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.imshow(df.isna().values, aspect="auto", cmap="viridis", interpolation="nearest")
        ax.set_xticks(range(len(df.columns)))
        ax.set_xticklabels(df.columns, rotation=45, ha="right")
        ax.set_title("Missing-value map (bright = missing)")
        show(fig)
        filled = pd.DataFrame(SimpleImputer(strategy=strategy).fit_transform(df), columns=df.columns)
        st.write(f"Imputation strategy: **{strategy}** → missing after imputation: "
                 f"**{int(filled.isna().sum().sum())}**")
        st.dataframe(filled.head(15))

# Data exploration
with tab_eda:
    st.subheader("Distributions")
    bins = st.slider("Bins", 5, 60, 30)
    grid = st.columns(3)
    for i, c in enumerate(df.columns):
        fig, ax = plt.subplots(figsize=(4, 2.8))
        ax.hist(df[c].dropna(), bins=bins, color="steelblue", edgecolor="white")
        ax.set_title(f"{c} (skew {df[c].skew():.2f})", fontsize=9)
        with grid[i % 3]:
            show(fig)

    st.subheader("Outliers (IQR rule)")
    st.dataframe(iqr_table(df))
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.boxplot([df[c].dropna() for c in df.columns], tick_labels=df.columns)
    plt.xticks(rotation=25, ha="right")
    ax.set_title("Boxplots (raw values)")
    show(fig)

    st.subheader("Correlation matrix")
    corr = df.corr()
    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im)
    show(fig)

    st.subheader(f"Each feature vs {TARGET} – straight line or curve?")
    sample = df.sample(min(2500, len(df)), random_state=1)
    grid = st.columns(3)
    for i, c in enumerate(X.columns):
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.scatter(sample[c], sample[TARGET], s=5, alpha=0.4)
        ax.set_xlabel(c, fontsize=8)
        ax.set_ylabel(TARGET, fontsize=8)
        with grid[i % 3]:
            show(fig)

# Scaling
with tab_scale:
    st.subheader("Feature scaling (fitted on the TRAIN set only)")
    st.latex(r"z = \frac{x-\mu}{\sigma}\quad\text{(StandardScaler)}\qquad "
             r"x' = \frac{x-x_{min}}{x_{max}-x_{min}}\quad\text{(MinMaxScaler)}\qquad "
             r"x' = \frac{x-\text{median}}{Q_3-Q_1}\quad\text{(RobustScaler)}")
    st.write(f"Train rows: **{len(X_train)}**  |  Test rows: **{len(X_test)}**")

    if scaler_name == "None":
        st.info("No scaling selected.")
    else:
        imp = SimpleImputer(strategy=strategy).fit(X_train)
        Xtr_imp = pd.DataFrame(imp.transform(X_train), columns=X.columns)
        sc = make_scaler(scaler_name).fit(Xtr_imp)
        if scaler_name == "StandardScaler":
            factors = pd.DataFrame({"mean (μ)": sc.mean_, "std (σ)": sc.scale_}, index=X.columns)
        elif scaler_name == "MinMaxScaler":
            factors = pd.DataFrame({"min": sc.data_min_, "max": sc.data_max_, "range": sc.data_range_}, index=X.columns)
        else:
            factors = pd.DataFrame({"median": sc.center_, "IQR": sc.scale_}, index=X.columns)
        st.write("**Scaling factors learned on the training set**")
        st.dataframe(factors)

        scaled = pd.DataFrame(sc.transform(Xtr_imp), columns=X.columns)
        st.write("**Scaled training data – summary**")
        st.dataframe(scaled.describe().loc[["mean", "std", "min", "max"]].round(3))

        col = st.selectbox("Compare before / after for column", X.columns.tolist())
        fig, axes = plt.subplots(1, 2, figsize=(9, 3))
        axes[0].hist(Xtr_imp[col], bins=30, color="grey")
        axes[0].set_title("Before scaling")
        axes[1].hist(scaled[col], bins=30, color="steelblue")
        axes[1].set_title("After scaling")
        show(fig)

# Regression
with tab_reg:
    st.subheader("Polynomial regression")
    st.caption("Pipeline: impute → scale → polynomial features → linear regression. "
               "Degree 1 is plain linear regression.")

    with st.spinner("Testing polynomial degrees with cross-validation…"):
        results = degree_sweep(X_train, y_train, X_test, y_test, max_degree, folds, strategy, scaler_name, seed)

    st.write("**Degree comparison**")
    st.dataframe(results.round(4))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(results["degree"], results["R2_train"], "o-", label="Train R²")
    axes[0].plot(results["degree"], results["R2_test"], "o-", label="Test R²")
    axes[0].set_xlabel("Polynomial degree")
    axes[0].set_ylabel("R²")
    axes[0].set_title("R² by degree")
    axes[0].legend()
    axes[1].plot(results["degree"], results["CV_RMSE"], "o-", color="darkorange")
    axes[1].set_xlabel("Polynomial degree")
    axes[1].set_ylabel("CV RMSE")
    axes[1].set_title("Cross-validated error (lower is better)")
    show(fig)

    valid = results.dropna(subset=["CV_RMSE"])
    if valid.empty:
        st.error("Could not fit any polynomial degree. Try StandardScaler.")
        st.stop()
    best_cv = valid["CV_RMSE"].min()
    auto_degree = int(valid.loc[valid["CV_RMSE"] <= best_cv + tolerance, "degree"].min())

    pick = st.selectbox("Degree to use", ["Auto"] + list(range(1, max_degree + 1)))
    degree = auto_degree if pick == "Auto" else int(pick)
    st.success(f"Using degree **{degree}**" + (" (auto-selected)" if pick == "Auto" else ""))

    final_model = make_model(degree, strategy, scaler_name).fit(X_train, y_train)
    comp = compare_regressors(X_train, y_train, X_test, y_test, degree, strategy, scaler_name, seed)
    lin_row, poly_row = comp.iloc[0], comp.iloc[1]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test R²", f"{poly_row['R2_test']:.4f}", f"{poly_row['R2_test'] - lin_row['R2_test']:+.4f} vs linear")
    m2.metric("Test MAE", f"{poly_row['MAE_test']:.3f}")
    m3.metric("Test RMSE", f"{poly_row['RMSE_test']:.3f}")
    m4.metric("Linear (deg 1) R²", f"{lin_row['R2_test']:.4f}")

    y_pred = final_model.predict(X_test)
    resid = y_test - y_pred
    tol = st.slider("Accuracy-style tolerance (± target units)", 0.1, 10.0, 1.0, 0.1)
    st.metric(f"Predictions within ±{tol}", f"{(resid.abs() <= tol).mean() * 100:.1f}%")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].scatter(y_test, y_pred, s=8, alpha=0.5)
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    axes[0].plot(lims, lims, "r--")
    axes[0].set_xlabel("Actual")
    axes[0].set_ylabel("Predicted")
    axes[0].set_title("Actual vs predicted")
    axes[1].scatter(y_pred, resid, s=8, alpha=0.5)
    axes[1].axhline(0, color="red", linestyle="--")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Residual")
    axes[1].set_title("Residuals vs predicted")
    axes[2].hist(resid, bins=30, color="steelblue", edgecolor="white")
    axes[2].set_xlabel("Residual")
    axes[2].set_title("Residual distribution")
    show(fig)

    st.write("**Model comparison (linear, polynomial, Ridge, Random Forest)**")
    st.dataframe(comp.round(4))

    st.write("**Fitted curve for one feature**")
    cc1, cc2 = st.columns(2)
    feat = cc1.selectbox("Feature", X.columns.tolist(), key="curve_feat")
    degs = cc2.multiselect("Degrees to draw", list(range(1, 9)), default=[1, 2, 3, 5])
    xs = pd.DataFrame({feat: np.linspace(X[feat].min(), X[feat].max(), 300)})
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.scatter(X_train[feat], y_train, s=6, alpha=0.3, color="grey", label="Train data")
    for d in degs:
        m = make_model(d, strategy, scaler_name).fit(X_train[[feat]], y_train)
        ax.plot(xs[feat], m.predict(xs), label=f"degree {d}")
    ax.set_xlabel(feat)
    ax.set_ylabel(TARGET)
    ax.legend()
    show(fig)

    buf = io.BytesIO()
    joblib.dump(final_model, buf)
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Download degree table (CSV)", results.to_csv(index=False).encode(),
                       "degree_comparison.csv", "text/csv")
    d2.download_button("⬇️ Download trained model (.joblib)", buf.getvalue(), "poly_regression_model.joblib")

# Pass or fail
with tab_cls:
    st.subheader("Pass / Fail classification")
    st.caption(f"Label made from the target: **Pass = {TARGET} ≥ {threshold:.2f}**, otherwise Fail. "
               "The target itself is NOT used as a feature. (This dataset has no churn column.)")

    y_cls = (y >= threshold).astype(int)
    counts = y_cls.value_counts().reindex([0, 1], fill_value=0)

    if counts.min() < 2:
        st.warning("Need at least 2 rows in both classes. Move the Pass threshold in the sidebar.")
    else:
        Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(X, y_cls, test_size=test_size,
                                                     random_state=seed, stratify=y_cls)
        majority = max(yc_te.mean(), 1 - yc_te.mean())
        c1, c2, c3 = st.columns(3)
        c1.metric("Pass rate", f"{y_cls.mean() * 100:.1f}%")
        c2.metric("Fail rows", int(counts[0]))
        c3.metric("Baseline accuracy (guess majority)", f"{majority * 100:.1f}%")

        fig, ax = plt.subplots(figsize=(3.5, 3))
        ax.bar(["Fail", "Pass"], counts.values, color=["tomato", "seagreen"])
        ax.set_title("Class balance")
        show(fig)

        with st.spinner("Training classifiers…"):
            cls_results, fitted = run_classifiers(Xc_tr, yc_tr, Xc_te, yc_te, strategy, seed)
        st.dataframe(cls_results.round(4))

        best_name = cls_results.sort_values(["F1", "ROC_AUC"]).iloc[-1]["model"]
        chosen = st.selectbox("Model to inspect", cls_results["model"].tolist(),
                              index=cls_results["model"].tolist().index(best_name))
        clf = fitted[chosen]
        pred, proba = clf.predict(Xc_te), clf.predict_proba(Xc_te)[:, 1]

        st.text(classification_report(yc_te, pred, target_names=["Fail", "Pass"], zero_division=0))

        cm = confusion_matrix(yc_te, pred, labels=[0, 1])
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].imshow(cm, cmap="Blues")
        axes[0].set_xticks([0, 1])
        axes[0].set_yticks([0, 1])
        axes[0].set_xticklabels(["Fail", "Pass"])
        axes[0].set_yticklabels(["Fail", "Pass"])
        axes[0].set_xlabel("Predicted")
        axes[0].set_ylabel("Actual")
        axes[0].set_title(f"Confusion matrix – {chosen}", fontsize=10)
        for i in range(2):
            for j in range(2):
                axes[0].text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                             color="white" if cm[i, j] > cm.max() / 2 else "black")
        fpr, tpr, _ = roc_curve(yc_te, proba)
        axes[1].plot(fpr, tpr, label=f"AUC = {roc_auc_score(yc_te, proba):.4f}")
        axes[1].plot([0, 1], [0, 1], "r--")
        axes[1].set_xlabel("False positive rate")
        axes[1].set_ylabel("True positive rate")
        axes[1].set_title("ROC curve")
        axes[1].legend()
        show(fig)

        if chosen == "Random Forest":
            imp_s = pd.Series(clf.named_steps["clf"].feature_importances_, index=X.columns).sort_values()
            fig, ax = plt.subplots(figsize=(6, 3))
            imp_s.plot(kind="barh", ax=ax)
            ax.set_title("Feature importance")
            show(fig)

# Clustering
with tab_clu:
    st.subheader("K-Means clustering")
    feats = st.multiselect("Features to cluster on", X.columns.tolist(), default=X.columns.tolist())
    if len(feats) < 2:
        st.warning("Pick at least two features.")
    else:
        k_max = st.slider("Max k to test", 4, 12, 8)
        Xc_raw = X[feats]
        with st.spinner("Fitting K-Means for each k…"):
            ks, inertia, sil = cluster_sweep(Xc_raw, strategy, k_max)

        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
        axes[0].plot(ks, inertia, "o-")
        axes[0].set_title("Elbow method")
        axes[0].set_xlabel("k")
        axes[1].plot(ks, sil, "o-", color="darkorange")
        axes[1].set_title("Silhouette score")
        axes[1].set_xlabel("k")
        show(fig)

        best_k = ks[int(np.argmax(sil))]
        st.info(f"Best silhouette score at k = **{best_k}**")
        K = st.slider("Number of clusters", 2, k_max, best_k)

        Xs = prep_cluster_matrix(Xc_raw, strategy)
        km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(Xs)
        pcs = PCA(n_components=2, random_state=42).fit_transform(Xs)

        fig, ax = plt.subplots(figsize=(6, 4.5))
        sc_plot = ax.scatter(pcs[:, 0], pcs[:, 1], c=km.labels_, cmap="tab10", s=8, alpha=0.6)
        ax.legend(*sc_plot.legend_elements(), title="Cluster")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title(f"Clusters (k={K}) in PCA space")
        show(fig)

        clustered = df.loc[valid_rows].copy()
        clustered["Cluster"] = km.labels_
        clustered["Pass"] = (clustered[TARGET] >= threshold).astype(int)
        profile = clustered.groupby("Cluster").mean().round(2)
        profile["Pass rate %"] = (profile["Pass"] * 100).round(1)
        profile["Rows"] = clustered["Cluster"].value_counts().sort_index()
        st.write("**Cluster profile (mean of each column)**")
        st.dataframe(profile.drop(columns="Pass"))
        st.download_button("⬇️ Download clustered data (CSV)", clustered.to_csv(index=False).encode(),
                           "clustered_manufacturing.csv", "text/csv")

# Prediction
with tab_pred:
    st.subheader("Predict for a new sample")
    st.caption("Features such as 'Temperature x Pressure' depend on other columns, so the easiest way to get "
               "realistic inputs is to start from an existing row and edit it.")

    row_idx = int(st.number_input("Start from row number", min_value=0, max_value=len(X) - 1, value=0, step=1))
    start = X.iloc[row_idx]

    inputs = {}
    grid = st.columns(3)
    for i, c in enumerate(X.columns):
        lo, hi = float(X[c].min()), float(X[c].max())
        val = float(start[c]) if pd.notna(start[c]) else float(X[c].median())
        with grid[i % 3]:
            inputs[c] = st.number_input(c, min_value=lo, max_value=hi, value=min(max(val, lo), hi),
                                        format="%.4f", key=f"in_{c}_{row_idx}")
    new_row = pd.DataFrame([inputs])

    pred_val = float(make_model(degree, strategy, scaler_name).fit(X_train, y_train).predict(new_row)[0])
    pred_val = float(np.clip(pred_val, y_min, y_max))
    p1, p2 = st.columns(2)
    p1.metric(f"Predicted {TARGET} (degree {degree})", f"{pred_val:.2f}",
              help=f"Clipped to the observed range {y_min:g} – {y_max:g}")
    p2.metric("Actual (if this row is unchanged)", f"{float(y.iloc[row_idx]):.2f}")

    y_cls_all = (y >= threshold).astype(int)
    if y_cls_all.value_counts().min() >= 2:
        Xc_tr2, Xc_te2, yc_tr2, yc_te2 = train_test_split(X, y_cls_all, test_size=test_size,
                                                         random_state=seed, stratify=y_cls_all)
        _, fitted2 = run_classifiers(Xc_tr2, yc_tr2, Xc_te2, yc_te2, strategy, seed)
        rf_clf = fitted2["Random Forest"]
        p_pass = float(rf_clf.predict_proba(new_row)[0, 1])
        st.metric("Pass probability (Random Forest)", f"{p_pass * 100:.1f}%",
                  "PASS" if p_pass >= 0.5 else "FAIL")
