###  Assign 11..............
# Implement the Naïve Bayes classification algorithm on a suitable dataset. Train and test the model, classify the test instances, and evaluate its performance using accuracy, precision, recall, F1-score, and confusion matrix.



import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("Iris.csv")  # Change only filename

target_col = "Species"        # Change target column if required

df = df.dropna(subset=[target_col])

print("First 5 Rows:\n", df.head())
print("\nDataset Shape:", df.shape)

# ==========================================
# 2. SELECT FEATURES AND TARGET
# ==========================================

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
      .replace([np.inf, -np.inf], np.nan)
      .dropna(axis=1, how="all")
)

X = feature_df
feature_names = feature_df.columns.tolist()

if X.shape[1] == 0:
    raise ValueError("No numerical features found in dataset.")

print("\nSelected Features:", feature_names)
print("Target Classes:", sorted(y.unique(), key=str))

# ==========================================
# 3. SPLIT TRAINING AND TESTING DATA
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# ==========================================
# 4. CREATE GAUSSIAN NAIVE BAYES MODEL
# ==========================================

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", GaussianNB())
])

# ==========================================
# 5. TRAIN THE MODEL
# ==========================================

model.fit(X_train, y_train)

# Automatically obtain class names
class_labels = model.named_steps["classifier"].classes_
class_names = [str(c) for c in class_labels]

# ==========================================
# 6. PREDICT TEST INSTANCES
# ==========================================

y_pred = model.predict(X_test)

print("\nActual Test Labels:")
print(y_test.to_numpy())

print("\nPredicted Test Labels:")
print(y_pred)

# ==========================================
# 7. EVALUATE CLASSIFIER
# ==========================================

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

# ==========================================
# 8. CONFUSION MATRIX
# ==========================================

print("\nConfusion Matrix:")

print(confusion_matrix(
    y_test,
    y_pred,
    labels=class_labels
))

# ==========================================
# 9. CLASSIFICATION REPORT
# ==========================================

print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    labels=class_labels,
    target_names=class_names,
    zero_division=0
))

# ==========================================
# 10. CLASSIFY A SAMPLE RECORD
# ==========================================

# Select one test record automatically
sample = X_test.iloc[[0]]

prediction = model.predict(sample)[0]
probabilities = model.predict_proba(sample)[0]

print("\nSample Input:")
print(sample)

print("\nSample Prediction:", prediction)
print("Actual Class:", y_test.iloc[0])

print("\nClass Probabilities:")

for name, probability in zip(class_names, probabilities):
    print(name, ":", round(probability, 4))
