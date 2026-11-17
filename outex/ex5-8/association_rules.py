### Assign 8.............
# Generate association rules from frequent itemsets and evaluate them using measures such as support, confidence, and lift.


from itertools import combinations

# 1. Transaction dataset
transactions = [
    {"Bread", "Milk"},
    {"Bread", "Diaper", "Beer", "Eggs"},
    {"Milk", "Diaper", "Beer", "Coke"},
    {"Bread", "Milk", "Diaper", "Beer"},
    {"Bread", "Milk", "Diaper", "Coke"}
]

n = len(transactions)
min_support = 0.60
min_confidence = 0.70

# 2. Calculate support count
def support_count(itemset):
    count = 0

    for transaction in transactions:
        if itemset.issubset(transaction):
            count += 1

    return count

def support(itemset):
    return support_count(itemset) / n

# 3. Generate frequent itemsets using Apriori
items = set()
for transaction in transactions:
    items.update(transaction)

candidates = {
    frozenset([item]) for item in items
}

frequent_itemsets = {}
k = 1

while candidates:
    current_frequent = {}

    for candidate in candidates:
        count = support_count(set(candidate))

        if count / n >= min_support:
            current_frequent[candidate] = count

    if not current_frequent:
        break

    frequent_itemsets.update(current_frequent)

    previous = set(current_frequent.keys())
    k += 1
    next_candidates = set()

    previous_list = list(previous)

    for i in range(len(previous_list)):
        for j in range(i + 1, len(previous_list)):
            union = previous_list[i] | previous_list[j]

            if len(union) == k:
                all_subsets_frequent = True

                for subset in combinations(sorted(union), k - 1):
                    if frozenset(subset) not in previous:
                        all_subsets_frequent = False
                        break

                if all_subsets_frequent:
                    next_candidates.add(frozenset(union))

    candidates = next_candidates

# 4. Generate association rules
print("Association Rules:")

for itemset in frequent_itemsets:
    if len(itemset) < 2:
        continue

    items_list = sorted(itemset)

    for size in range(1, len(items_list)):
        for antecedent_tuple in combinations(items_list, size):
            antecedent = frozenset(antecedent_tuple)
            consequent = itemset - antecedent

            support_union = support(itemset)
            support_antecedent = support(antecedent)
            support_consequent = support(consequent)

            confidence = (
                support_union / support_antecedent
            )

            lift = (
                confidence / support_consequent
            )

            if (
                support_union >= min_support
                and confidence >= min_confidence
            ):
                print(
                    f"{sorted(antecedent)} -> "
                    f"{sorted(consequent)}"
                )
                print(
                    f"Support: {support_union:.2f}, "
                    f"Confidence: {confidence:.2f}, "
                    f"Lift: {lift:.2f}"
                )
