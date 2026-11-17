### Assign 9.........................
# Write a program to identify the most suitable attribute for classification by calculating Information Gain and Gini Index for both categorical and numerical attributes using a suitable dataset. Compare the results and determine the attribute selected for splitting.


import math

# 1. Create the dataset
data = [
    {"Outlook": "Sunny",    "Temperature": 30, "Humidity": 85, "Wind": "Weak",   "Play": "No"},
    {"Outlook": "Sunny",    "Temperature": 32, "Humidity": 90, "Wind": "Strong", "Play": "No"},
    {"Outlook": "Overcast", "Temperature": 28, "Humidity": 78, "Wind": "Weak",   "Play": "Yes"},
    {"Outlook": "Rain",     "Temperature": 20, "Humidity": 96, "Wind": "Weak",   "Play": "Yes"},
    {"Outlook": "Rain",     "Temperature": 18, "Humidity": 80, "Wind": "Weak",   "Play": "Yes"},
    {"Outlook": "Rain",     "Temperature": 16, "Humidity": 70, "Wind": "Strong", "Play": "No"},
    {"Outlook": "Overcast", "Temperature": 15, "Humidity": 65, "Wind": "Strong", "Play": "Yes"},
    {"Outlook": "Sunny",    "Temperature": 22, "Humidity": 95, "Wind": "Weak",   "Play": "No"},
    {"Outlook": "Sunny",    "Temperature": 25, "Humidity": 70, "Wind": "Weak",   "Play": "Yes"},
    {"Outlook": "Rain",     "Temperature": 21, "Humidity": 80, "Wind": "Weak",   "Play": "Yes"},
    {"Outlook": "Sunny",    "Temperature": 24, "Humidity": 80, "Wind": "Strong", "Play": "Yes"},
    {"Outlook": "Overcast", "Temperature": 26, "Humidity": 75, "Wind": "Weak",   "Play": "Yes"},
    {"Outlook": "Overcast", "Temperature": 27, "Humidity": 90, "Wind": "Strong", "Play": "Yes"},
    {"Outlook": "Rain",     "Temperature": 19, "Humidity": 85, "Wind": "Strong", "Play": "No"}
]

target = "Play"
categorical_attributes = ["Outlook", "Wind"]
numerical_attributes = ["Temperature", "Humidity"]

# 2. Calculate entropy manually
def entropy(rows):
    if len(rows) == 0:
        return 0.0

    counts = {}
    for row in rows:
        label = row[target]
        counts[label] = counts.get(label, 0) + 1

    result = 0.0
    for count in counts.values():
        probability = count / len(rows)
        result -= probability * math.log2(probability)

    return result

# 3. Calculate Gini Index manually
def gini(rows):
    if len(rows) == 0:
        return 0.0

    counts = {}
    for row in rows:
        label = row[target]
        counts[label] = counts.get(label, 0) + 1

    result = 1.0
    for count in counts.values():
        probability = count / len(rows)
        result -= probability ** 2

    return result

# 4. Evaluate a split
def evaluate_split(left, right):
    total = len(left) + len(right)

    weighted_entropy = (
        len(left) / total * entropy(left)
        + len(right) / total * entropy(right)
    )

    weighted_gini = (
        len(left) / total * gini(left)
        + len(right) / total * gini(right)
    )

    information_gain = entropy(data) - weighted_entropy
    gini_reduction = gini(data) - weighted_gini

    return information_gain, weighted_gini, gini_reduction

# 5. Evaluate categorical attributes
def evaluate_categorical(attribute):
    groups = {}

    for row in data:
        value = row[attribute]
        groups.setdefault(value, []).append(row)

    weighted_entropy = 0.0
    weighted_gini = 0.0

    for group in groups.values():
        weight = len(group) / len(data)
        weighted_entropy += weight * entropy(group)
        weighted_gini += weight * gini(group)

    information_gain = entropy(data) - weighted_entropy
    gini_reduction = gini(data) - weighted_gini

    return information_gain, weighted_gini, gini_reduction

# 6. Evaluate numerical attributes using candidate thresholds
def evaluate_numerical(attribute):
    values = sorted(set(row[attribute] for row in data))
    best_ig = (-1, None)
    best_gini = (float("inf"), None, None)

    for i in range(len(values) - 1):
        threshold = (values[i] + values[i + 1]) / 2

        left = [row for row in data
                if row[attribute] <= threshold]

        right = [row for row in data
                 if row[attribute] > threshold]

        ig, weighted_gini, gini_reduction = evaluate_split(
            left, right
        )

        if ig > best_ig[0]:
            best_ig = (ig, threshold)

        if weighted_gini < best_gini[0]:
            best_gini = (
                weighted_gini,
                threshold,
                gini_reduction
            )

    return best_ig, best_gini

# 7. Display parent impurity
print("Total records:", len(data))
print("Entropy of dataset:", round(entropy(data), 4))
print("Gini Index of dataset:", round(gini(data), 4))

# 8. Evaluate categorical attributes
results = []

for attribute in categorical_attributes:
    ig, weighted_gini, reduction = evaluate_categorical(
        attribute
    )

    results.append((attribute, ig, weighted_gini, reduction))

# 9. Evaluate numerical attributes
for attribute in numerical_attributes:
    best_ig, best_gini = evaluate_numerical(attribute)

    results.append((
        attribute,
        best_ig[0],
        best_gini[0],
        best_gini[2]
    ))

    print(
        f"\n{attribute}: Best IG threshold = {best_ig[1]}, "
        f"Information Gain = {best_ig[0]:.4f}"
    )

    print(
        f"{attribute}: Best Gini threshold = {best_gini[1]}, "
        f"Weighted Gini = {best_gini[0]:.4f}, "
        f"Gini reduction = {best_gini[2]:.4f}"
    )

# 10. Compare all attributes
print("\nAttribute Comparison:")
print("Attribute       Information Gain   Weighted Gini   Gini Reduction")

for attribute, ig, wg, reduction in results:
    print(
        f"{attribute:<16} {ig:>10.4f}"
        f"{wg:>17.4f}{reduction:>17.4f}"
    )

best_information_gain = max(results, key=lambda item: item[1])
best_gini_reduction = max(results, key=lambda item: item[3])

print("\nBest attribute by Information Gain:",
      best_information_gain[0])

print("Best attribute by Gini reduction:",
      best_gini_reduction[0])
