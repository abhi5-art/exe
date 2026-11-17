### Assign 6..............

# Apply data generalization and summarization techniques using concept hierarchies, aggregation, and other suitable methods. Analyze the summarized data.

import pandas as pd
from sklearn.datasets import load_iris

# 1. Load the Iris dataset
iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=[
        "Sepal Length",
        "Sepal Width",
        "Petal Length",
        "Petal Width"
    ]
)

df["Species"] = [
    iris.target_names[i] for i in iris.target
]

# 2. Define a concept hierarchy
def generalize(value):
    if value < 3:
        return "Low"
    elif value < 5:
        return "Medium"
    else:
        return "High"

# 3. Generalize each numerical attribute
generalized = df.copy()

numerical_columns = [
    "Sepal Length",
    "Sepal Width",
    "Petal Length",
    "Petal Width"
]

for col in numerical_columns:
    generalized[col + " Category"] = df[col].apply(generalize)

print("Generalized data:")
print(generalized.head(10).to_string(index=False))

# 4. Summarize observations by species
summary = df.groupby("Species").agg(
    Count=("Species", "count"),
    Mean_Sepal_Length=("Sepal Length", "mean"),
    Mean_Sepal_Width=("Sepal Width", "mean"),
    Mean_Petal_Length=("Petal Length", "mean"),
    Mean_Petal_Width=("Petal Width", "mean")
).round(3)

print("\nSpecies-wise summary:")
print(summary)

# 5. Count generalized Petal Length categories by species
category_summary = pd.crosstab(
    generalized["Species"],
    generalized["Petal Length Category"]
)

print("\nPetal Length category summary:")
print(category_summary)

# 6. Overall numerical summary
print("\nOverall mean measurements:")
print(df[numerical_columns].mean().round(3))
