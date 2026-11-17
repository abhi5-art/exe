import pandas as pd

df = pd.read_csv("Iris.csv")
data = list(df["SepalLengthCm"])

def median(values):
    n = len(values)
    if n % 2:
        return values[n // 2]
    return (values[n // 2 - 1] + values[n // 2]) / 2

def equal_width(values, k):
    lo, hi = min(values), max(values)
    width = (hi - lo) / k
    bins = [[] for _ in range(k)]

    for x in values:
        index = min(int((x - lo) / width), k - 1)
        bins[index].append(x)

    return bins

def equal_frequency(values, k):
    n = len(values)
    base = n // k
    extra = n % k
    bins = []
    start = 0

    for i in range(k):
        end = start + base + (1 if i < extra else 0)
        bins.append(values[start:end])
        start = end

    return bins

def smooth_mean(bins):
    return [[sum(b) / len(b)] * len(b) for b in bins]

def smooth_median(bins):
    return [[median(b)] * len(b) for b in bins]

def smooth_boundaries(bins):
    result = []
    for b in bins:
        lo, hi = min(b), max(b)
        result.append([
            lo if abs(x - lo) <= abs(x - hi) else hi
            for x in b
        ])
    return result

ew = equal_width(data, 4)
ef = equal_frequency(data, 4)

print("Equal-width bins:")
for b in ew:
    print(b)

print("\nEqual-frequency bins:")
for b in ef:
    print(b)

print("\nSmoothing by bin means:")
print(smooth_mean(ew))

print("\nSmoothing by bin medians:")
print(smooth_median(ew))

print("\nSmoothing by bin boundaries:")
print(smooth_boundaries(ew))
