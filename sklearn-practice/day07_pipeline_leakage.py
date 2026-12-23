from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=7, stratify=y
)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=3)

# Task 1: Compare scaling before CV with scaling inside the pipeline.
# Prediction: I expect the scores to differ by less than 0.01; this dataset
# should be stable, even though the first setup lets the scaler see every fold.
X_train_scaled = StandardScaler().fit_transform(X_train)
leaky_scores = cross_val_score(
    LogisticRegression(max_iter=1000), X_train_scaled, y_train, cv=cv
)

safe_logistic = make_pipeline(
    StandardScaler(), LogisticRegression(max_iter=1000)
)
safe_scores = cross_val_score(safe_logistic, X_train, y_train, cv=cv)
print(f"Logistic regression leaky CV mean: {leaky_scores.mean():.4f}")
print(f"Logistic regression safe CV mean:  {safe_scores.mean():.4f}")
print(f"Absolute difference: {abs(leaky_scores.mean() - safe_scores.mean()):.4f}")
# Actual: both means are 0.9742, so the difference is 0.0000 at four
# decimal places. My prediction was right: the gap is smaller than 0.01.

# Task 2: Compare a tree with and without scaling.
# Prediction: I expect the tree's score to stay the same because scaling keeps
# each feature's values in the same order.
tree = DecisionTreeClassifier(random_state=7)
unscaled_tree_scores = cross_val_score(tree, X_train, y_train, cv=cv)

scaled_tree = make_pipeline(
    StandardScaler(), DecisionTreeClassifier(random_state=7)
)
scaled_tree_scores = cross_val_score(scaled_tree, X_train, y_train, cv=cv)
print(f"Tree without scaling CV mean: {unscaled_tree_scores.mean():.4f}")
print(f"Tree with scaling CV mean:    {scaled_tree_scores.mean():.4f}")
print(
    "Absolute difference: "
    f"{abs(unscaled_tree_scores.mean() - scaled_tree_scores.mean()):.4f}"
)
# Actual: both means are 0.9155, with a difference of 0.0000 at four decimal
# places. Scaling didn't change the tree's CV score, just as expected.

# Task 3: Don't fit the scaler on test rows, or their averages and spread leak
# into training. Fit on training rows, then use those same settings on test data.
