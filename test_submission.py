# test_submission.py
import csv
from submission import Solution

data_path = "zoo.data.txt"

X_train, Y_train = [], []
with open(data_path, "r") as f:
    reader = csv.reader(f)
    for row in reader:
        # row[0] = animal name
        # row[1:17] = 16 attributes
        # row[17] = class type
        features = list(map(int, row[1:-1]))  # MUST BE int, not float
        label = int(row[-1])
        X_train.append(features)
        Y_train.append(label)

# simple split
X_test = X_train[-5:]
Y_test_true = Y_train[-5:]

X_train = X_train[:-5]
Y_train = Y_train[:-5]

model = Solution()

priors = model.prior(X_train, Y_train)
preds = model.label(X_train, Y_train, X_test)

print("=== Prior Probabilities ===")
print(priors)

print("\n=== Predictions on Test Samples ===")
for i, (pred, true) in enumerate(zip(preds, Y_test_true)):
    print(f"Sample {i+1}: predicted={pred}, true={true}")
