
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_recall_curve
)

# 1. Load dataset
data = pd.read_csv("data/creditcard.csv")

X = data.drop("Class", axis=1)
y = data["Class"]

# 2. Split data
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

# 3. Use smaller stratified samples for KNN
X_train_sample, _, y_train_sample, _ = train_test_split(
    X_train,
    y_train,
    train_size=20000,
    random_state=42,
    stratify=y_train
)

X_val_sample, _, y_val_sample, _ = train_test_split(
    X_val,
    y_val,
    train_size=5000,
    random_state=42,
    stratify=y_val
)

X_test_sample, _, y_test_sample, _ = train_test_split(
    X_test,
    y_test,
    train_size=10000,
    random_state=42,
    stratify=y_test
)

print("Training sample:", X_train_sample.shape)
print("Validation sample:", X_val_sample.shape)
print("Testing sample:", X_test_sample.shape)

# 4. Create KNN pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", KNeighborsClassifier(
        n_neighbors=5,
        weights="distance",
        n_jobs=-1
    ))
])

# 5. Train model
print("\nTraining KNN...")
model.fit(X_train_sample, y_train_sample)

# 6. Get validation probabilities
val_probabilities = model.predict_proba(X_val_sample)[:, 1]

# 7. Select threshold using maximum F1-score
precision, recall, thresholds = precision_recall_curve(
    y_val_sample,
    val_probabilities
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

# 8. Evaluate on test sample
test_probabilities = model.predict_proba(X_test_sample)[:, 1]

y_pred = (test_probabilities >= best_threshold).astype(int)

print("\nKNN Confusion Matrix:")
print(confusion_matrix(y_test_sample, y_pred))

print("\nKNN Classification Report:")
print(classification_report(
    y_test_sample,
    y_pred,
    zero_division=0
))

# 9. Save model and threshold
joblib.dump(
    {"model": model, "threshold": best_threshold},
    "knn_model.pkl"
)

print("\nKNN model and threshold saved successfully!")
