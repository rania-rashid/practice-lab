"""Practice decision trees, model evaluation, and feature importance."""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text


# Task 1: Setup
# Use the same dataset and split pattern as Day 4: split -> baseline -> model.
data = load_breast_cancer()
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Task 1: Baseline
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
baseline_score = baseline.score(X_test, y_test)
print(f"Baseline test score: {baseline_score:.3f}")


# Task 2: Unrestricted tree
# Predict BEFORE running: train accuracy 1.000, test accuracy 0.912.
# The train score should be higher because the unrestricted tree can keep
# splitting until it memorizes the training rows.
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)
train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)
print(f"Unrestricted tree train score: {train_score:.3f}")
print(f"Unrestricted tree test score: {test_score:.3f}")

# Actual: train 1.000 and test 0.912; both score predictions were right.
# The gap is 1.000 - 0.912 = 0.088; 10 of the 114 test samples are incorrect.
# With no depth limit, the tree keeps splitting until its leaves are pure,
# memorizing the training rows. That is why its training score is perfect
# while its score on unseen test rows is lower.


# Task 3: Depth sweep
# Predict BEFORE running: CV peaks at depth 4 (about 0.938); train first
# reaches 1.000 at depth 7.
depths = list(range(1, 16))
train_scores = []
cv_means = []
cv_stds = []

for depth in depths:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
    tree.fit(X_train, y_train)
    train_scores.append(tree.score(X_train, y_train))
    cv_scores = cross_val_score(tree, X_train, y_train, cv=5)
    cv_means.append(cv_scores.mean())
    cv_stds.append(cv_scores.std())
    print(
        f"Depth: {depth:2d}, train: {train_scores[-1]:.3f}, "
        f"CV mean: {cv_means[-1]:.3f}, CV std: {cv_stds[-1]:.3f}"
    )

best_depth = depths[int(np.argmax(cv_means))]
print(f"Best depth by mean CV score: {best_depth}")

# Actual: CV peaks at depth 4 (0.938) and train first reaches 1.000 at depth 7;
# both predictions were right. At depth 4, CV std is 0.018.
# The CV mean plateaus from depth 8 because the tree has no remaining impure
# nodes to split, so allowing more depth does not change its predictions.
# The depth is selected by the highest mean CV score; the standard deviations
# show how much the score varies across folds, so the top mean is not proof
# that depth 4 is decisively better than neighboring depths.


# Task 4: Read the tree
model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X_train, y_train)
tree_text = export_text(model, feature_names=list(data.feature_names))
print(tree_text)

# The first question is "worst radius <= 16.80". Across all features and
# possible cutoffs, this root split gives the largest reduction in Gini
# impurity. Tumor size best separates the groups at this split. In this
# dataset, class 0 is malignant and class 1 is benign.


# Task 5: Scaling test
# Predict BEFORE running: unscaled depth-3 test accuracy is 0.9386 (107/114),
# and scaling leaves it at 0.9386 because it preserves feature ordering.
unscaled_tree = DecisionTreeClassifier(max_depth=3, random_state=42)
unscaled_tree.fit(X_train, y_train)
unscaled_score = unscaled_tree.score(X_test, y_test)
print(f"Unscaled depth-3 test score: {unscaled_score:.4f}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
scaled_tree = DecisionTreeClassifier(max_depth=3, random_state=42)
scaled_tree.fit(X_train_scaled, y_train)
scaled_score = scaled_tree.score(X_test_scaled, y_test)
print(f"Scaled depth-3 test score: {scaled_score:.4f}")

# Actual: both scores are 0.9386; the unscaled and unchanged-score predictions
# were right.
# StandardScaler is an order-preserving transform per feature, so a tree's
# value <= threshold splits and predictions stay the same; only thresholds'
# numeric values change. Unlike a tree, logistic regression uses feature
# magnitudes in its weighted sum, so scaling can matter to it.


# Task 6: Gini by hand
# Parent: 12 A and 8 B out of 20, so proportions are 0.60 and 0.40.
# Parent Gini = 1 - (0.60**2 + 0.40**2) = 1 - (0.36 + 0.16) = 0.48.
# Left: 9 A and 1 B out of 10, so proportions are 0.90 and 0.10.
# Left Gini = 1 - (0.90**2 + 0.10**2) = 1 - (0.81 + 0.01) = 0.18.
# Right: 3 A and 7 B out of 10, so proportions are 0.30 and 0.70.
# Right Gini = 1 - (0.30**2 + 0.70**2) = 1 - (0.09 + 0.49) = 0.42.
# Weighted Gini = (10/20 * 0.18) + (10/20 * 0.42) = 0.09 + 0.21 = 0.30.
# Gini drop = parent Gini - weighted Gini = 0.48 - 0.30 = 0.18.


# Task 7: Top feature importances for the CV-selected tree
best_tree = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
best_tree.fit(X_train, y_train)
importances = best_tree.feature_importances_

for i in np.argsort(importances)[::-1][:5]:
    print(f"{data.feature_names[i]}: {importances[i]:.3f}")

# Importance is not causation and is specific to this fitted tree and training
# sample. Near-duplicate features (mean radius, worst radius, worst perimeter,
# and worst area) can carry similar information, so a tree may use one and
# assign little importance to the others; low importance does not mean a
# feature is unimportant in general.