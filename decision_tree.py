
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_recall_curve
)

# 1. Load dataset
data = pd.read_csv("data/creditcard.csv")

# 2. Separate features and target
X = data.drop("Class", axis=1)
y = data["Class"]

# 3. Split training and testing data
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Create training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full,
    test_size=0.2,
    random_state=42,
    stratify=y_train_full
)

# 5. Create Decision Tree
model = DecisionTreeClassifier(
    class_weight="balanced",
    max_depth=8,
    min_samples_leaf=10,
    random_state=42
)

# 6. Train the model
print("Training Decision Tree...")
model.fit(X_train, y_train)

print("Training completed!")

# 7. Get validation probabilities
val_probabilities = model.predict_proba(X_val)[:, 1]

# 8. Find the threshold with the highest validation F1-score
precision, recall, thresholds = precision_recall_curve(
    y_val, val_probabilities
)

f1_scores = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-10)
)

best_index = np.argmax(f1_scores)
best_threshold = thresholds[best_index]

print("\nSelected threshold:", best_threshold)
print("Validation precision:", precision[best_index])
print("Validation recall:", recall[best_index])
print("Validation F1-score:", f1_scores[best_index])

# 9. Evaluate on test data
test_probabilities = model.predict_proba(X_test)[:, 1]

y_pred = (test_probabilities >= best_threshold).astype(int)

print("\nDecision Tree Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nDecision Tree Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# 10. Display feature importance
feature_importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\nTop 10 Important Features:")
print(feature_importance.head(10))

# 11. Save model and threshold
joblib.dump(
    {
        "model": model,
        "threshold": best_threshold
    },
    "decision_tree_model.pkl"
)

print("\nDecision Tree model and threshold saved successfully!")
