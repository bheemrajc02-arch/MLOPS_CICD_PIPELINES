# import libraries
from pathlib import Path
import itertools
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Safe for both local scripts and headless CI runners
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

sns.set(style="white")

# Load Data (works locally and on GitHub Actions)
csv_path = Path(__file__).resolve().parent / "Iris.csv"
if not csv_path.exists():
    fallback = Path(__file__).resolve().parent / "iris.csv"
    csv_path = fallback if fallback.exists() else csv_path

dataset = pd.read_csv(csv_path)


# Normalize column names safely (handles 'SepalLengthCm', 'sepal length (cm)', 'Sepal.Length', etc.)
def normalize_col(col: str) -> str:
    col = str(col).strip().lower()
    col = re.sub(r"\s*\(cm\)\s*", "", col)
    if col.endswith("cm") and "_" not in col and "." not in col:
        col = re.sub(r"cm$", "", col)
    col = re.sub(r"[^a-z0-9]+", "_", col).strip("_")
    return col


dataset.columns = [normalize_col(c) for c in dataset.columns]

# Map common Iris CSV variants to expected names if needed
rename_map = {
    "id": "id",
    "sepallength": "sepal_length",
    "sepalwidth": "sepal_width",
    "petallength": "petal_length",
    "petalwidth": "petal_width",
    "species": "target",
    "variety": "target",
    "class": "target",
}
dataset = dataset.rename(
    columns={k: v for k, v in rename_map.items() if k in dataset.columns and v not in dataset.columns}
)

if "target" not in dataset.columns:
    raise KeyError(f"Could not find 'target' column. Available columns: {list(dataset.columns)}")

# Convert string species labels to integers if target is text (handles 'Iris-setosa', 'setosa', etc.)
if dataset["target"].dtype == object or str(dataset["target"].dtype).startswith("string"):
    cleaned_target = (
        dataset["target"]
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"^iris[-_\s]*", "", regex=True)
    )
    species_map = {"setosa": 0, "versicolor": 1, "virginica": 2}
    if set(cleaned_target.dropna().unique()).issubset(set(species_map.keys())):
        dataset["target"] = cleaned_target.map(species_map)
    else:
        dataset["target"] = pd.factorize(cleaned_target)[0]

required_cols = ["sepal_length", "sepal_width", "petal_length", "petal_width", "target"]
missing = [c for c in required_cols if c not in dataset.columns]
if missing:
    raise KeyError(f"Missing required columns: {missing}. Available columns: {list(dataset.columns)}")

# Feature Engineering (guard against zero/missing denominators)
sepal_w = dataset["sepal_width"].replace(0, np.nan)
petal_w = dataset["petal_width"].replace(0, np.nan)
dataset["sepal_length_width_ratio"] = (dataset["sepal_length"] / sepal_w).fillna(0.0)
dataset["petal_length_width_ratio"] = (dataset["petal_length"] / petal_w).fillna(0.0)

# Select Features
feature_cols = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
    "sepal_length_width_ratio",
    "petal_length_width_ratio",
]
dataset = dataset[feature_cols + ["target"]].dropna(subset=["target"]).copy()

# Split Data
train_data, test_data = train_test_split(dataset, test_size=0.2, random_state=44)

# X_train, y_train, X_test, y_test
X_train = train_data[feature_cols].values.astype("float32")
y_train = train_data["target"].values.astype("int32")
X_test = test_data[feature_cols].values.astype("float32")
y_test = test_data["target"].values.astype("int32")

# Logistic Regression
logreg = LogisticRegression(C=0.0001, solver="lbfgs", max_iter=1000)
logreg.fit(X_train, y_train)
predictions_lr = logreg.predict(X_test)

cm_lr = confusion_matrix(y_test, predictions_lr)
f1_lr = f1_score(y_test, predictions_lr, average="micro", zero_division=0)
prec_lr = precision_score(y_test, predictions_lr, average="micro", zero_division=0)
recall_lr = recall_score(y_test, predictions_lr, average="micro", zero_division=0)

train_acc_lr = logreg.score(X_train, y_train) * 100
test_acc_lr = logreg.score(X_test, y_test) * 100

# Random Forest Regressor (kept to match your pipeline/scores.txt)
rf_reg = RandomForestRegressor(random_state=44)
rf_reg.fit(X_train, y_train)
predictions_rf = rf_reg.predict(X_test)

# Convert predictions to class labels
predictions_rf_class = np.clip(np.rint(predictions_rf), 0, 2).astype(int)

f1_rf = f1_score(y_test, predictions_rf_class, average="micro", zero_division=0)
prec_rf = precision_score(y_test, predictions_rf_class, average="micro", zero_division=0)
recall_rf = recall_score(y_test, predictions_rf_class, average="micro", zero_division=0)

train_acc_rf = rf_reg.score(X_train, y_train) * 100
test_acc_rf = rf_reg.score(X_test, y_test) * 100


# Confusion Matrix Plotting Function
def plot_cm(cm, target_name, title="Confusion Matrix", cmap=None, normalize=True):
    total = float(np.sum(cm))
    accuracy = np.trace(cm) / total if total else 0.0
    misclass = 1.0 - accuracy
    if cmap is None:
        cmap = plt.get_cmap("Blues")

    plt.figure(figsize=(12, 8))
    plt.imshow(cm, interpolation="nearest", cmap=cmap)
    plt.title(title)
    plt.colorbar()

    if target_name is not None:
        tick_marks = np.arange(len(target_name))
        plt.xticks(tick_marks, target_name, rotation=45)
        plt.yticks(tick_marks, target_name)

    if normalize:
        row_sums = cm.sum(axis=1)[:, np.newaxis]
        cm_display = np.divide(
            cm.astype("float"), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0
        )
    else:
        cm_display = cm

    max_val = cm_display.max() if cm_display.size else 0.0
    thresh = max_val / 1.5 if normalize else max_val / 2.0
    for i, j in itertools.product(range(cm_display.shape[0]), range(cm_display.shape[1])):
        fmt = "{:0.4f}".format(cm_display[i, j]) if normalize else "{:,}".format(int(cm_display[i, j]))
        plt.text(
            j,
            i,
            fmt,
            horizontalalignment="center",
            color="white" if cm_display[i, j] > thresh else "black",
        )

    plt.tight_layout()
    plt.ylabel("True Label")
    plt.xlabel(f"Predicted Label\naccuracy={accuracy:0.4f}; misclass={misclass:0.4f}")
    out_path = Path(__file__).resolve().parent / "ConfusionMatrix.png"
    plt.savefig(out_path, dpi=120)
    plt.close()


target_name = np.array(["setosa", "versicolor", "virginica"])
plot_cm(cm_lr, target_name, title="Confusion Matrix (Logistic Regression)", cmap="Blues")

# Feature Importance Plotting
importances = rf_reg.feature_importances_
feature_df = pd.DataFrame({"feature": feature_cols, "importance": importances})
features = feature_df.sort_values(by="importance", ascending=False)

plt.figure(figsize=(12, 6))
ax = sns.barplot(x="importance", y="feature", data=features)
ax.set_xlabel("Importance", fontsize=14)
ax.set_ylabel("Feature", fontsize=14)
ax.set_title("Feature Importance", fontsize=16)

plt.tight_layout()
fi_path = Path(__file__).resolve().parent / "FeatureImportance.png"
plt.savefig(fi_path, dpi=120)
plt.close()

# Saving Scores to a File
scores_path = Path(__file__).resolve().parent / "scores.txt"
with open(scores_path, "w", encoding="utf-8") as score:
    score.write(f"Random Forest Train Var: {train_acc_rf:2.1f}%\n")
    score.write(f"Random Forest Test Var: {test_acc_rf:2.1f}%\n")
    score.write(f"F1 Score: {f1_rf * 100:2.1f}%\n")
    score.write(f"Recall Score: {recall_rf * 100:2.1f}%\n")
    score.write(f"Precision Score: {prec_rf * 100:2.1f}%\n")

    score.write("\n\n")

    score.write(f"Logistic Regression Train Var: {train_acc_lr:2.1f}%\n")
    score.write(f"Logistic Regression Test Var: {test_acc_lr:2.1f}%\n")
    score.write(f"F1 Score: {f1_lr * 100:2.1f}%\n")
    score.write(f"Recall Score: {recall_lr * 100:2.1f}%\n")
    score.write(f"Precision Score: {prec_lr * 100:2.1f}%\n")
