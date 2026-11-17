##  Assign 5....................
import pandas as pd

# 1. Load the Iris dataset
df = pd.read_csv("Iris.csv")

target_col = "Species"  # Change according to your CSV


# Keep the original dataset unchanged
processed = df.copy()

print("Original dataset shape:", processed.shape)

# 2. Data cleaning: check duplicates
print("Duplicate records:", processed.duplicated().sum())

# 3. Demonstrate missing-value handling
# These missing values are introduced artificially
processed.loc[0, "sepal length (cm)"] = float("nan")
processed.loc[1, "sepal width (cm)"] = float("nan")

print("\nMissing values before imputation:")
print(processed.isnull().sum())

# 4. Mean imputation for numerical attributes
feature_df = df.drop(columns=[target_col]).select_dtypes(include="number")
numerical_columns = list(feature_df.columns)

for col in numerical_columns:
    mean_value = processed[col].mean()
    processed[col] = processed[col].fillna(mean_value)

print("\nMissing values after imputation:")
print(processed.isnull().sum())

# 5. Noise analysis using the IQR method
values = sorted(processed["sepal length (cm)"].tolist())

def median(values):
    n = len(values)
    if n % 2 == 1:
        return values[n // 2]
    return (values[n // 2 - 1] + values[n // 2]) / 2

n = len(values)
lower_half = values[:n // 2]
upper_half = values[n // 2:]

q1 = median(lower_half)
q3 = median(upper_half)
iqr = q3 - q1

lower_limit = q1 - 1.5 * iqr
upper_limit = q3 + 1.5 * iqr

outliers = processed[
    (processed["sepal length (cm)"] < lower_limit) |
    (processed["sepal length (cm)"] > upper_limit)
]

print("\nIQR:", round(iqr, 3))
print("Lower limit:", round(lower_limit, 3))
print("Upper limit:", round(upper_limit, 3))
print("Potential outliers:", len(outliers))

# 6. Data transformation: categorical encoding
species_codes = {
    "setosa": 0,
    "versicolor": 1,
    "virginica": 2
}

processed["Species_Code"] = processed["Species"].map(species_codes)

# 7. Min-Max normalization of Sepal Length
column = "sepal length (cm)"
minimum = processed[column].min()
maximum = processed[column].max()

processed["Sepal_Length_Normalized"] = (
    (processed[column] - minimum) / (maximum - minimum)
)

# 8. Data reduction: select useful attributes
reduced = processed[
    [
        "sepal length (cm)",
        "petal length (cm)",
        "Species"
    ]
]

print("\nReduced dataset shape:", reduced.shape)

print("\nProcessed sample:")
print(
    processed[
        [
            "sepal length (cm)",
            "Species",
            "Species_Code",
            "Sepal_Length_Normalized"
        ]
    ].head(5).round(4)
)

print("\nReduced dataset sample:")
print(reduced.head(5))
