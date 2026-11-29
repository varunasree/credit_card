
import pandas as pd
import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve
)

# 1. Load dataset
data = pd.read_csv("data/creditcard.csv")

# 2. Separate features and target
X = data.drop("Class", axis=1)
y = data["Class"]

# 3. Split into training and testing data
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Split training data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full,
    test_size=0.2,
    random_state=42,
    stratify=y_train_full
)

# 5. Create Logistic Regression pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        class_weight=None,
        max_iter=1000,
        random_state=42
    ))
])

# 6. Train model
print("Training Logistic Regression without class weighting...")
model.fit(X_train, y_train)

print("Training completed!")

# 7. Predict fraud probabilities on validation data
val_probabilities = model.predict_proba(X_val)[:, 1]

# 8. Select threshold that gives the best precision
# while maintaining at least 90% recall
precision, recall, thresholds = precision_recall_curve(
    y_val, val_probabilities
)

valid_indices = np.where(recall[:-1] >= 0.90)[0]

if len(valid_indices) == 0:
    raise ValueError("No threshold achieved 90% recall.")

best_index = valid_indices[
    np.argmax(precision[:-1][valid_indices])
]

best_threshold = thresholds[best_index]

print("\nSelected threshold:", best_threshold)
print("Validation precision:", precision[best_index])
print("Validation recall:", recall[best_index])

# 9. Evaluate on test data
test_probabilities = model.predict_proba(X_test)[:, 1]

y_pred = (test_probabilities >= best_threshold).astype(int)

print("\nFinal Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nFinal Classification Report:")
print(classification_report(y_test, y_pred))

# 10. Save model and threshold
joblib.dump(
    {
        "model": model,
        "threshold": best_threshold
    },
    "fraud_detection_model.pkl"
)

print("\nModel and threshold saved successfully!")
