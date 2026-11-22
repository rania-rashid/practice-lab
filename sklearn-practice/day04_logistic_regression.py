import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import recall_score

# ---------------------------------------------------------------- Task 1
data = load_breast_cancer()
X, y = data.data, data.target  # class 0 = malignant, class 1 = benign

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

# my guess: ~60% of y_train is class 1
train_class_1_percentage = np.mean(y_train) * 100
print(f"Percentage of class 1 in y_train: {train_class_1_percentage:.1f}%")
# Guess was 60%, actual is 62.6%, off by 2.6 points.
# So what: 62.6% is almost the baseline accuracy (0.632) in Task 2, because the
# baseline just guesses the majority class and stratify keeps the class share
# about the same in train and test.

# ---------------------------------------------------------------- Task 2
baseline_clf = DummyClassifier(strategy="most_frequent")
baseline_clf.fit(X_train, y_train)
baseline_accuracy = baseline_clf.score(X_test, y_test)
print("Baseline test accuracy:", baseline_accuracy)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # fit on TRAIN only
X_test_scaled = scaler.transform(X_test)        # transform only on test

lr_clf = LogisticRegression()
lr_clf.fit(X_train_scaled, y_train)
lr_accuracy = lr_clf.score(X_test_scaled, y_test)
print("Logistic Regression test accuracy:", lr_accuracy)

accuracy_gap = lr_accuracy - baseline_accuracy
print(f"Gap (model - baseline): {accuracy_gap:.3f}")
# Baseline accuracy was 0.632, model accuracy was 0.982, so the gap is +0.351
# (40 more correct patients out of 114). The model learned real patterns, not
# just the class ratio. Next I would look at malignant recall (class 0 as the
# positive class) and not rely on accuracy alone, because accuracy treats a
# missed cancer and a false alarm as the same mistake.

# ---------------------------------------------------------------- Task 3
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# my guess: e^-10 is about 0.0000454, so sigmoid(10) is about 0.99995
# and sigmoid(-10) is about 0.0000454
print("Sigmoid for z = -2, 0, 2:", sigmoid(np.array([-2, 0, 2])))
print("Sigmoid(10):", sigmoid(10))
print("Sigmoid(-10):", sigmoid(-10))
# z=-2 gives 0.119, z=0 gives 0.500, z=2 gives 0.881: matches the lesson table.
# sigmoid(10) = 0.9999546 and sigmoid(-10) = 0.0000454: matches my guess.

# ---------------------------------------------------------------- Task 4
probabilities = lr_clf.predict_proba(X_test_scaled)  # computed once, reused
p_class_1 = probabilities[:, 1]

print("Predicted probabilities for the first 5 test rows:")
print(probabilities[:5])

least_sure_index = np.argmin(np.abs(p_class_1 - 0.5))
least_sure_probability = p_class_1[least_sure_index]
least_sure_true_label = y_test[least_sure_index]
least_sure_predicted_label = int(least_sure_probability >= 0.5)
print("Least sure test row:", least_sure_index)
print("P(class 1):", least_sure_probability)
print("True label:", least_sure_true_label)
print("Predicted label:", least_sure_predicted_label)
# Row 3: P(class 1) = 0.534, only 0.034 away from 0.5. The prediction (1) was
# correct, but being correct here was close to a coin flip, so it does not make
# the prediction trustworthy. Next I would send a row like this to a human
# doctor instead of trusting the automatic label.

# ---------------------------------------------------------------- Task 5
threshold_05 = (p_class_1 >= 0.5).astype(int)
threshold_03 = (p_class_1 >= 0.3).astype(int)
threshold_07 = (p_class_1 >= 0.7).astype(int)

accuracy_05 = np.mean(threshold_05 == y_test)
accuracy_03 = np.mean(threshold_03 == y_test)
accuracy_07 = np.mean(threshold_07 == y_test)
print("Accuracy with threshold 0.5:", accuracy_05)
print("Accuracy with threshold 0.3:", accuracy_03)
print("Accuracy with threshold 0.7:", accuracy_07)

# sanity check: threshold 0.5 is the same decision rule as .score()
assert np.isclose(accuracy_05, lr_accuracy)

for name, pred in [("0.3", threshold_03), ("0.5", threshold_05), ("0.7", threshold_07)]:
    missed_cancer = np.sum((y_test == 0) & (pred == 1))  # malignant called benign
    false_alarm = np.sum((y_test == 1) & (pred == 0))    # benign called malignant
    recall_malignant = recall_score(y_test, pred, pos_label=0)  # pos_label=0!
    print(
        f"Threshold {name}: missed cancers {missed_cancer}, "
        f"false alarms {false_alarm}, malignant recall {recall_malignant:.3f}"
    )

# threshold | malignant->benign | benign->malignant | accuracy | malignant recall
#   0.3     |         2         |         0         |  0.982   |  0.952
#   0.5     |         1         |         1         |  0.982   |  0.976
#   0.7     |         1         |         5         |  0.947   |  0.976
#
# What changed: from 0.5 to 0.3 total errors stayed at 2, but one false alarm
# turned into one missed cancer, so accuracy stayed the same while the type of
# mistake got worse. From 0.5 to 0.7 the missed cancers stayed at 1, but false
# alarms went from 1 to 5, so accuracy fell to 0.947. A lower threshold makes
# "benign" easier to predict; a higher threshold makes it harder.

# Hospital question: among the 3 thresholds tested, on this one split, 0.5 looks
# best. It ties 0.7 on missed cancers (1) with only 1 false alarm instead of 5,
# and it misses 1 fewer cancer than 0.3. Metric besides accuracy: malignant
# recall, recall_score(y_test, pred, pos_label=0).
# Warning: the test set has only 42 malignant patients, so one patient is
# 1/42 = 2.4 points of recall (0.976 vs 0.952). That is weak evidence, and I did
# not test thresholds above 0.7, which a cancer screen might prefer.
# 0.3 question: no. In my data 0.3 has the same accuracy as 0.5, one MORE missed
# cancer and one FEWER false alarm. That trade gives up safety to remove one
# false alarm, which is the wrong direction for a hospital.

# Threshold-selection question: I would choose the threshold on training data
# (cross-validation), never on the test set. If I pick using the test set, it
# stops being an honest final exam, because I have already seen its answers.
