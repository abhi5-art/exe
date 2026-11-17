## Assign 7................


from itertools import combinations

# 1. Transaction dataset
transactions = [
    {"Bread", "Milk"},
    {"Bread", "Diaper", "Beer", "Eggs"},
    {"Milk", "Diaper", "Beer", "Coke"},
    {"Bread", "Milk", "Diaper", "Beer"},
    {"Bread", "Milk", "Diaper", "Coke"}
]

min_support = 0.60
n = len(transactions)
min_count = int(min_support * n)

# 2. Calculate support count
def support_count(itemset):
    count = 0
    for transaction in transactions:
        if itemset.issubset(transaction):
            count += 1
    return count

# 3. Generate candidate itemsets of size k
def generate_candidates(previous_frequent, k):
    candidates = set()
    previous_sets = list(previous_frequent)

    for i in range(len(previous_sets)):
        for j in range(i + 1, len(previous_sets)):
            union = previous_sets[i] | previous_sets[j]

            if len(union) == k:
                # Apriori pruning:
                # Every (k-1)-subset must be frequent
                all_subsets_frequent = True

                for subset in combinations(sorted(union), k - 1):
                    if frozenset(subset) not in previous_frequent:
                        all_subsets_frequent = False
                        break

                if all_subsets_frequent:
                    candidates.add(frozenset(union))

    return candidates

# 4. Find frequent itemsets
items = set()
for transaction in transactions:
    items.update(transaction)

candidates = {
    frozenset([item]) for item in items
}

frequent_levels = {}
k = 1

while candidates:
    frequent = {}

    for candidate in candidates:
        count = support_count(set(candidate))

        if count >= min_count:
            frequent[candidate] = count

    if not frequent:
        break

    frequent_levels[k] = frequent

    print(f"\nFrequent {k}-itemsets:")
    for itemset, count in sorted(
        frequent.items(),
        key=lambda x: sorted(x[0])
    ):
        print(
            sorted(itemset),
            "Support count =", count,
            "Support =", round(count / n, 2)
        )

    previous_frequent = set(frequent.keys())
    k += 1

    candidates = generate_candidates(
        previous_frequent, k
    )

print("\nApriori mining completed.")
