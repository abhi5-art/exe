import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("Iris.csv")
data = list(df["SepalLengthCm"])

def median(values):
    values = sorted(values)
    n = len(values)
    if n % 2:
        return values[n // 2]
    return (values[n // 2 - 1] + values[n // 2]) / 2

data.sort()
n = len(data)

minimum = data[0]
maximum = data[-1]  
med = median(data)

lower = data[:n // 2]
upper = data[n // 2:]
q1 = median(lower)
q3 = median(upper)

iqr = q3 - q1
lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr
outliers = [x for x in data if x < lower_bound or x > upper_bound]

print("Five-number summary:")
print("Minimum:", minimum)
print("Q1:", q1)
print("Median:", med)
print("Q3:", q3)
print("Maximum:", maximum)
print("IQR:", iqr)
print("Lower bound:", lower_bound)
print("Upper bound:", upper_bound)
print("Outliers:", outliers)

plt.boxplot(data)
plt.title("Box Plot of Sepal Length")
plt.ylabel("Sepal Length (cm)")
plt.show()
