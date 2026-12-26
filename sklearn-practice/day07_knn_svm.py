from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# scaler learns from TRAIN only, then is applied to both
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# Prediction before running: scaling should help k-NN because area values
# are much larger than smoothness values, so raw distances can be dominated
# by the large-scale features.
print("Prediction: scaling should improve k-NN because feature scales differ.")

# k-NN: try a few k, with and without scaling
for k in [1, 5, 15]:
    raw = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train).score(X_test, y_test)
    scaled = KNeighborsClassifier(n_neighbors=k).fit(X_train_s, y_train).score(X_test_s, y_test)
    print(f"k={k:2d}  raw={raw:.3f}  scaled={scaled:.3f}")

# SVM (rbf kernel): same comparison
raw = SVC().fit(X_train, y_train).score(X_test, y_test)
scaled = SVC().fit(X_train_s, y_train).score(X_test_s, y_test)
print(f"SVM   raw={raw:.3f}  scaled={scaled:.3f}")
print("Choosing k by test score is unfair because it uses test data to tune k.")