import math
import pandas as pd

df = pd.read_csv("Iris.csv")
data = list(df["SepalLengthCm"])

def mean(values):
    return sum(values) / len(values)

def std(values):
    m = mean(values)
    return math.sqrt(sum((x - m) ** 2 for x in values) / len(values))

minimum = min(data)
maximum = max(data)
m = mean(data)
s = std(data)

# Min-Max normalization
minmax = [(x - minimum) / (maximum - minimum) for x in data]

# Z-score normalization
zscore = [(x - m) / s for x in data]

print("First 10 original values:", data[:10])
print("First 10 Min-Max values:", minmax[:10])
print("First 10 Z-score values:", zscore[:10])
print("Mean:", m)
print("Population standard deviation:", s)
