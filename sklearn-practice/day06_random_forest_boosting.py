# day 6 - random forest and gradient boosting
# idea: one tree overfits, so try many trees and see if it helps

import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

data = load_wine()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "tree": DecisionTreeClassifier(random_state=42),
    "forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "boosting": GradientBoostingClassifier(random_state=42),
}

for name, m in models.items():
    m.fit(X_train, y_train)
    print(name, m.score(X_test, y_test))

# scores: tree = 0.944444, forest = 1.0, boosting = 0.944444
# (fill these in from your own run)

rf = models["forest"]
top3 = np.argsort(rf.feature_importances_)[::-1][:3]
for i in top3:
    print(data.feature_names[i], rf.feature_importances_[i])

# top 3 features on wine: color_intensity 0.18758, flavanoids 0.15956, proline 0.146799
# note: wine is small so the scores are close, one split isn't a lot to go on