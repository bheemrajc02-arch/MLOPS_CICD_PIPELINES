# import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import itertools
import re
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, f1_score, recall_score
sns.set(style='white')

# Load Data
dataset = pd.read_csv(r'D:\DataScience_Prakash_Senapathi\CICD_PIPELINE_MLOPS\iris.csv')

# Normalize column names safely (handles 'SepalLengthCm', 'sepal length (cm)', 'Sepal.Length', etc.)
def normalize_col(col):
    col = col.strip().lower()
    col = re.sub(r'\s*\(cm\)\s*', '', col)
    col = re.sub(r'cm$', '', col) if col.endswith('cm') and '_' not in col and '.' not in col else col
    col = re.sub(r'[^a-z0-9]+', '_', col).strip('_')
    return col

dataset.columns = [normalize_col(c) for c in dataset.columns]

# Map common Iris CSV variants to expected names if needed
rename_map = {
    'sepallength': 'sepal_length',
    'sepalwidth': 'sepal_width',
    'petallength': 'petal_length',
    'petalwidth': 'petal_width',
    'species': 'target',
    'variety': 'target',
    'class': 'target',
}
dataset = dataset.rename(columns={k: v for k, v in rename_map.items() if k in dataset.columns and v not in dataset.columns})

# Convert string species labels to integers if target is text
if dataset['target'].dtype == object:
    species_order = ['setosa', 'versicolor', 'virginica']
    if set(dataset['target'].str.lower().unique()).issubset(set(species_order)):
        mapping = {name: idx for idx, name in enumerate(species_order)}
        dataset['target'] = dataset['target'].str.lower().map(mapping)
    else:
        dataset['target'] = pd.factorize(dataset['target'])[0]

features_names = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']

# Feature Engineering
dataset['sepal_length_width_ratio'] = dataset['sepal_length'] / dataset['sepal_width']
dataset['petal_length_width_ratio'] = dataset['petal_length'] / dataset['petal_width']

# Select Features
dataset = dataset[['sepal_length', 'sepal_width', 'petal_length', 'petal_width',
                   'sepal_length_width_ratio', 'petal_length_width_ratio', 'target']]

# Split Data
train_data, test_data = train_test_split(dataset, test_size=0.2, random_state=44)

# X_train, y_train, X_test, y_test
X_train = train_data.drop('target', axis=1).values.astype('float32')
y_train = train_data.loc[:, 'target'].values.astype('int32')
X_test = test_data.drop('target', axis=1).values.astype('float32')
y_test = test_data.loc[:, 'target'].values.astype('int32')

# Logistic Regression
logreg = LogisticRegression(C=0.0001, solver='lbfgs', max_iter=100)
logreg.fit(X_train, y_train)
predictions_lr = logreg.predict(X_test)

cm_lr = confusion_matrix(y_test, predictions_lr)
f1_lr = f1_score(y_test, predictions_lr, average='micro')
prec_lr = precision_score(y_test, predictions_lr, average='micro')
recall_lr = recall_score(y_test, predictions_lr, average='micro')

# Accuracy
train_acc_lr = logreg.score(X_train, y_train) * 100
test_acc_lr = logreg.score(X_test, y_test) * 100

# Random Forest
rf_reg = RandomForestRegressor()
rf_reg.fit(X_train, y_train)
predictions_rf = rf_reg.predict(X_test)

# Convert predictions to class labels
predictions_rf_class = np.round(predictions_rf).astype(int)

f1_rf = f1_score(y_test, predictions_rf_class, average='micro')
prec_rf = precision_score(y_test, predictions_rf_class, average='micro')
recall_rf = recall_score(y_test, predictions_rf_class, average='micro')

# Accuracy
train_acc_rf = rf_reg.score(X_train, y_train) * 100
test_acc_rf = rf_reg.score(X_test, y_test) * 100

# Confusion Matrix Plotting Function
def plot_cm(cm, target_name, title="Confusion Matrix", cmap=None, normalize=True):
    accuracy = np.trace(cm) / float(np.sum(cm))
    misclass = 1 - accuracy
    if cmap is None:
        cmap = plt.get_cmap('Blues')

    plt.figure(figsize=(12, 8))
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()

    if target_name is not None:
        tick_marks = np.arange(len(target_name))
        plt.xticks(tick_marks, target_name, rotation=45)
        plt.yticks(tick_marks, target_name)

    if normalize:
        row_sums = cm.sum(axis=1)[:, np.newaxis]
        cm_display = np.divide(cm.astype('float'), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
    else:
        cm_display = cm

    thresh = cm_display.max() / 1.5 if normalize else cm_display.max() / 2
    for i, j in itertools.product(range(cm_display.shape[0]), range(cm_display.shape[1])):
        fmt = "{:0.4f}".format(cm_display[i, j]) if normalize else "{:,}".format(cm_display[i, j])
        plt.text(j, i, fmt,
                 horizontalalignment="center",
                 color="white" if cm_display[i, j] > thresh else 'black')

    plt.tight_layout()
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label\naccuracy={:0.4f}; misclass={:0.4f}'.format(accuracy, misclass))
    plt.savefig('ConfusionMatrix.png', dpi=120)
    plt.show()

target_name = np.array(['setosa', 'versicolor', 'virginica'])
plot_cm(cm_lr, target_name, title="Confusion Matrix (Logistic Regression)", cmap='Blues')

# Feature Importance Plotting
importances = rf_reg.feature_importances_
labels = dataset.columns[:-1]
feature_df = pd.DataFrame(list(zip(labels, importances)), columns=['feature', 'importance'])
features = feature_df.sort_values(by='importance', ascending=False)

plt.figure(figsize=(12, 6))
ax = sns.barplot(x='importance', y='feature', data=features)
ax.set_xlabel('Importance', fontsize=14)
ax.set_ylabel('Feature', fontsize=14)
ax.set_title('Feature Importance', fontsize=16)

plt.tight_layout()
plt.savefig('FeatureImportance.png', dpi=120)
plt.show()

# Saving Scores to a File
with open('scores.txt', "w") as score:
    score.write("Random Forest Train Var: %2.1f%%\n" % train_acc_rf)
    score.write("Random Forest Test Var: %2.1f%%\n" % test_acc_rf)
    score.write("F1 Score: %2.1f%%\n" % (f1_rf * 100))
    score.write("Recall Score: %2.1f%%\n" % (recall_rf * 100))
    score.write("Precision Score: %2.1f%%\n" % (prec_rf * 100))

    score.write("\n\n")

    score.write("Logistic Regression Train Var: %2.1f%%\n" % train_acc_lr)
    score.write("Logistic Regression Test Var: %2.1f%%\n" % test_acc_lr)
    score.write("F1 Score: %2.1f%%\n" % (f1_lr * 100))
    score.write("Recall Score: %2.1f%%\n" % (recall_lr * 100))
    score.write("Precision Score: %2.1f%%\n" % (prec_lr * 100))