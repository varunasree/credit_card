
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_recall_curve
)

# 1. Load dataset
data = pd.read_csv("data/creditcard.csv")

X = data.drop("Class", axis=1)
y = data["Class"]

# 2. Split into training, validation and testing data
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full,
    y_train_full,
    test_size=0.2,
    random_state=42,
    stratify=y_train_full
)

# 3. Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    max_depth=12,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)

# 4. Train the model
print("Training Random Forest...")
model.fit(X_train, y_train)

# 5. Get fraud probabilities on validation data
val_probabilities = model.predict_proba(X_val)[:, 1]

# 6. Find the threshold that gives the best F1-score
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

# 7. Evaluate on test data
test_probabilities = model.predict_proba(X_test)[:, 1]

y_pred = (test_probabilities >= best_threshold).astype(int)

print("\nRandom Forest Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nRandom Forest Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# 8. Display important features
feature_importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\nTop 10 Important Features:")
print(feature_importance.head(10))

# 9. Save model and threshold
joblib.dump(
    {"model": model, "threshold": best_threshold},
    "random_forest_model.pkl"
)

print("\nRandom Forest model and threshold saved successfully!")
