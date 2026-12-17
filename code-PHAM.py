import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold,
    KFold,
)
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    confusion_matrix,
    classification_report,
)

SEED = 46


def load_data(path):
    d = pd.read_csv(path, dtype={"ZIP code": str})
    products = [
        "Checking or savings account",
        "Credit card",
        "Debt collection",
        "Money transfer, virtual currency, or money service",
        "Student loan",
    ]
    received = pd.to_datetime(d["Date received"], utc=True, errors="coerce")
    sent = pd.to_datetime(d["Date sent to company"], utc=True, errors="coerce")
    delay = (sent - received).dt.total_seconds() / 86400
    valid = (
        (d.State == "MA")
        & received.between("2020-03-01", "2026-06-20 23:59:59+00:00")
        & d.Product.isin(products)
        & delay.ge(0)
    )
    d = d.loc[valid].copy()
    d["delay"] = delay.loc[valid]
    received = received.loc[valid]
    d = d.drop_duplicates("Complaint ID")
    received = received.loc[d.index]
    d["year"] = received.dt.year
    d["month"] = received.dt.month
    d["weekday"] = received.dt.dayofweek
    d["hour"] = received.dt.hour
    d["ZIP prefix"] = d["ZIP code"].str[:3]
    return d, received


def preprocessor(cats, nums, basis=False):
    cat = Pipeline(
        [
            ("missing", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("encode", OneHotEncoder(handle_unknown="ignore", min_frequency=10)),
        ]
    )
    steps = [("missing", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    if basis:
        steps.extend(
            [
                ("basis", PolynomialFeatures(degree=2, include_bias=False)),
                ("rescale", StandardScaler()),
            ]
        )
    return ColumnTransformer([("cat", cat, cats), ("num", Pipeline(steps), nums)])


def nonnegative_mae(est, X, y):
    return -mean_absolute_error(y, np.maximum(0, est.predict(X)))


# 1. Load data and prepare the train/test split
data = "Project/complaints.csv"
out = "results"
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
d, received = load_data(data)
common = ["Company", "Submitted via", "ZIP prefix", "Tags"]
nums = ["year", "month", "weekday", "hour"]

# Product-related taxonomy is excluded for classification; known intake product is allowed for regression.
regcats = common + ["Product", "Sub-product", "Issue", "Sub-issue"]

# The same held-out rows are used for both tasks.
tr, te = train_test_split(
    np.arange(len(d)), test_size=0.2, random_state=SEED, stratify=d.Product
)
labels = sorted(d.Product.unique())
short = [
    "Checking/savings",
    "Credit card",
    "Debt collection",
    "Money transfer",
    "Student loan",
]
print("Total complaints:", len(d))
print("Training records:", len(tr))
print("Testing records:", len(te))
print(d.Product.value_counts())
print(d.isna().sum())
print(d.delay.describe())
print("Median delay (minutes):", d.delay.median() * 1440)
print("Proportion forwarded within one day:", (d.delay <= 1).mean())
print(
    "Issue labels unique to one product:",
    (d.groupby("Issue").Product.nunique() == 1).sum(),
)

# 2. Classification models
classifiers = [
    ("Majority baseline", DummyClassifier(strategy="most_frequent"), {}),
    (
        "Logistic regression",
        LogisticRegression(max_iter=400, random_state=SEED),
        {"model__C": [0.1, 1, 10]},
    ),
    (
        "Linear SVM",
        LinearSVC(dual=False, max_iter=3000, random_state=SEED),
        {"model__C": [0.1, 1, 10]},
    ),
    (
        "Random forest",
        RandomForestClassifier(
            n_estimators=40, max_features="sqrt", random_state=SEED, n_jobs=2
        ),
        {"model__max_depth": [12, 24]},
    ),
    (
        "DNN",
        MLPClassifier(
            hidden_layer_sizes=(32, 16),
            batch_size=512,
            early_stopping=False,
            max_iter=30,
            n_iter_no_change=5,
            random_state=SEED,
        ),
        {"model__alpha": [0.0001, 0.01]},
    ),
]

X = d[common + nums]
y = d["Product"]
X_train, X_test = X.iloc[tr], X.iloc[te]
y_train, y_test = y.iloc[tr], y.iloc[te]
cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
class_results = []
class_predictions = {}

for name, model, grid in classifiers:
    print("Classification:", name, flush=True)
    # Fit preprocessing separately in each training fold.
    pipe = Pipeline([("preprocess", preprocessor(common, nums)), ("model", model)])
    search = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", error_score="raise")
    search.fit(X_train, y_train)
    pred = search.predict(X_test)
    class_predictions[name] = pred
    class_results.append(
        {
            "task": "classification",
            "model": name,
            "cv_score": search.best_score_,
            "params": str(search.best_params_),
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(
                y_test, pred, average="macro", zero_division=0
            ),
            "recall": recall_score(y_test, pred, average="macro", zero_division=0),
            "f1": f1_score(y_test, pred, average="macro", zero_division=0),
        }
    )
    print(class_results[-1], flush=True)

class_results = pd.DataFrame(class_results)
print(class_results.to_string(index=False))
# Choose the best learned model using CV rather than test performance.
bestc = class_results.iloc[1:].sort_values("cv_score", ascending=False).iloc[0]["model"]
cp = class_predictions[bestc]
print(classification_report(y_test, cp, zero_division=0))

# 3. Regression models
# Scale the neural network target, and convert predictions back to days.
reg_dnn = TransformedTargetRegressor(
    regressor=MLPRegressor(
        hidden_layer_sizes=(32, 16),
        batch_size=512,
        early_stopping=True,
        max_iter=40,
        random_state=SEED,
    ),
    transformer=StandardScaler(),
)
regressors = [
    ("Median baseline", DummyRegressor(strategy="median"), {}, False),
    (
        "Linear regression + basis",
        Ridge(solver="lsqr"),
        {"model__alpha": [0.1, 10, 100]},
        True,
    ),
    (
        "Decision tree",
        DecisionTreeRegressor(random_state=SEED, min_samples_leaf=20),
        {"model__max_depth": [4, 8]},
        False,
    ),
    (
        "Random forest",
        RandomForestRegressor(
            n_estimators=40,
            min_samples_leaf=10,
            random_state=SEED,
            n_jobs=2,
            max_features=0.5,
        ),
        {"model__max_depth": [8, 16]},
        False,
    ),
    ("DNN", reg_dnn, {"model__regressor__alpha": [0.0001, 0.01]}, False),
]
X = d[regcats + nums]
y = d["delay"]
X_train, X_test = X.iloc[tr], X.iloc[te]
y_train, y_test = y.iloc[tr], y.iloc[te]
cv = KFold(3, shuffle=True, random_state=SEED)
reg_results = []
reg_predictions = {}

for name, model, grid, basis in regressors:
    print("Regression:", name, flush=True)
    pipe = Pipeline(
        [("preprocess", preprocessor(regcats, nums, basis)), ("model", model)]
    )
    search = GridSearchCV(
        pipe, grid, cv=cv, scoring=nonnegative_mae, error_score="raise"
    )
    search.fit(X_train, y_train)
    pred = np.maximum(0, search.predict(X_test))  # Delays cannot be negative.
    reg_predictions[name] = pred
    reg_results.append(
        {
            "task": "regression",
            "model": name,
            "cv_score": search.best_score_,
            "params": str(search.best_params_),
            "mae": mean_absolute_error(y_test, pred),
            "rmse": np.sqrt(mean_squared_error(y_test, pred)),
            "r2": r2_score(y_test, pred),
        }
    )
    print(reg_results[-1], flush=True)

reg_results = pd.DataFrame(reg_results)
print(reg_results.to_string(index=False))
bestr = reg_results.iloc[1:].sort_values("cv_score", ascending=False).iloc[0]["model"]
rp = reg_predictions[bestr]

# 4. Save tables and predictions
pd.concat([class_results, reg_results], ignore_index=True).to_csv(
    out / "model_results.csv", index=False
)
pd.DataFrame(
    {
        "Complaint ID": d.iloc[te]["Complaint ID"].to_numpy(),
        "actual_product": d.Product.iloc[te].to_numpy(),
        "predicted_product": cp,
        "actual_delay": d.delay.iloc[te].to_numpy(),
        "predicted_delay": rp,
    }
).to_csv(out / "test_predictions.csv", index=False)
print("Selected learned models:", bestc, bestr)

# 5. Plot results with Matplotlib
plt.figure(figsize=(7, 3))
plt.barh(short, d.Product.value_counts().reindex(labels))
plt.xlabel("Number of complaints")
plt.tight_layout()
plt.savefig(out / "class_counts.png", dpi=180)
plt.close()

plt.figure(figsize=(7, 3))
plt.hist(np.log10(1 + d.delay * 1440), bins=40)
plt.xlabel("log10(1 + forwarding delay in minutes)")
plt.ylabel("Number of complaints")
plt.tight_layout()
plt.savefig(out / "delay_distribution.png", dpi=180)
plt.close()

cm = confusion_matrix(d.Product.iloc[te], cp, labels=labels)
plt.figure(figsize=(6, 4))
plt.imshow(cm, cmap="Blues")
plt.xticks(range(5), short, rotation=35, ha="right")
plt.yticks(range(5), short)
plt.xlabel("Predicted category")
plt.ylabel("Actual category")
for i in range(5):
    for j in range(5):
        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center",
            color="white" if cm[i, j] > cm.max() / 2 else "black",
        )
plt.tight_layout()
plt.savefig(out / "confusion_matrix.png", dpi=180)
plt.close()

plt.figure(figsize=(6, 3.5))
actual = np.log1p(d.delay.iloc[te])
predicted = np.log1p(rp)
plt.scatter(actual, predicted, s=8, alpha=0.25)
limit = max(actual.max(), predicted.max())
plt.plot([0, limit], [0, limit], "k--")
plt.xlabel("Actual log(1 + days)")
plt.ylabel("Predicted log(1 + days)")
plt.tight_layout()
plt.savefig(out / "regression_predictions.png", dpi=180)
plt.close()
