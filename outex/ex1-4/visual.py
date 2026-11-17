import matplotlib.pyplot as plt
import pandas as pd

# Load CSV dataset
df = pd.read_csv("Iris.csv")  # Change filename

# Specify the target/category column
target_col = "Species"  # Change according to your CSV

# Remove rows with missing target values
df = df.dropna(subset=[target_col])

# Extract numerical features
feature_df = df.drop(columns=[target_col]).select_dtypes(include="number")
X = feature_df.to_numpy()
features = feature_df.columns.tolist()

# Convert target categories into numerical labels
y, names = pd.factorize(df[target_col], sort=True)


# 1. Bar chart
counts = [sum(y == i) for i in range(3)]
plt.bar(names, counts)
plt.title("Iris Species Distribution")
plt.xlabel("Species")
plt.ylabel("Number of Samples")
plt.show()

# 2. Line chart
for i in range(4):
    plt.plot(range(1, 151), X[:, i], label=features[i])
plt.title("Iris Measurements Across Samples")
plt.xlabel("Sample Number")
plt.ylabel("Measurement (cm)")
plt.legend()
plt.show()

# 3. Pie chart
plt.pie(counts, labels=names, autopct="%1.1f%%")
plt.title("Iris Species Proportion")
plt.show()

# 4. Histogram
plt.hist(X[:, 0], bins=10, edgecolor="black")
plt.title("Histogram of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# 5. Scatter plot
for i in range(3):
    plt.scatter(X[y == i, 0], X[y == i, 1], label=names[i])
plt.title("Sepal Length vs Sepal Width")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Sepal Width (cm)")
plt.legend()
plt.show()

###update for above code

# import pandas as pd
# import matplotlib.pyplot as plt

# # Load CSV dataset
# df = pd.read_csv("your_dataset.csv")  # Change filename

# # Specify the target/category column
# target_col = "Species"  # Change according to your CSV

# # Remove rows with missing target values
# df = df.dropna(subset=[target_col])

# # Extract numerical features
# feature_df = df.drop(columns=[target_col]).select_dtypes(include="number")

# X = feature_df.to_numpy()

# # Convert target categories into numerical labels
# y, names = pd.factorize(df[target_col], sort=True)

# features = feature_df.columns.tolist()