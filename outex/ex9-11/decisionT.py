# Implement a Decision Tree classification algorithm on a suitable dataset. Train and test the model, generate the decision tree, and evaluate its performance using appropriate measures such as accuracy, precision, recall, F1-score, and confusion matrix.


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# 1. LOAD DATASET

df = pd.read_csv("Iris.csv")

target_col = "Species"      

df = df.dropna(subset=[target_col])

print("First 5 rows:\n", df.head())
print("\nDataset Shape:", df.shape)

# 2. SELECT FEATURES AND TARGET

y = df[target_col]

# Automatically exclude ID/index columns
id_cols = [
    col for col in df.columns
    if col != target_col and (
        col.strip().lower().startswith("unnamed:") or
        col.strip().lower() in ["id", "index"] or
        col.strip().lower().endswith("id")
    )
]

# Select numerical features and exclude target and IDs
feature_df = (
    df.drop(columns=[target_col] + id_cols)
      .select_dtypes(include="number")
      .dropna(axis=1, how="all")
)

X = feature_df
feature_names = feature_df.columns.tolist()

if X.shape[1] == 0:
    raise ValueError("No numerical features found in dataset.")

print("\nSelected Features:", feature_names)
print("Number of Features:", X.shape[1])
print("Target Classes:", sorted(y.unique(), key=str))

# 3. SPLIT TRAINING AND TESTING DATA

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 4. CREATE AND TRAIN DECISION TREE

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", DecisionTreeClassifier(
        criterion="entropy",
        max_depth=3,
        random_state=42
    ))
])

model.fit(X_train, y_train)

# Extract trained decision tree
tree = model.named_steps["classifier"]

# Automatically get class names in correct order
class_names = [str(c) for c in tree.classes_]

# 5. PREDICT TEST RECORDS

y_pred = model.predict(X_test)

# 6. EVALUATE CLASSIFIER

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

print("\nAccuracy:", round(accuracy, 4))
print("Macro Precision:", round(precision, 4))
print("Macro Recall:", round(recall, 4))
print("Macro F1-score:", round(f1, 4))

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test, y_pred,
    labels=tree.classes_
))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=tree.classes_,
    target_names=class_names,
    zero_division=0
))

# 7. DISPLAY LEARNED DECISION TREE

print("Tree Depth:", tree.get_depth())
print("Number of Leaves:", tree.get_n_leaves())

plt.figure(figsize=(16, 9))

plot_tree(
    tree,
    feature_names=feature_names,
    class_names=class_names,
    filled=True,
    rounded=True
)

plt.title("Decision Tree Classification")
plt.tight_layout()
plt.show()

# 8. PREDICT AN EXAMPLE RECORD

# Take one test record automatically
sample = X_test.iloc[[0]]

prediction = model.predict(sample)[0]

print("\nSample Input:")
print(sample)

print("\nSample Prediction:", prediction)
print("Actual Class:", y_test.iloc[0])
