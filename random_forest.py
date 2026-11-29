
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)

# 1. Load dataset
data = pd.read_csv("data/creditcard.csv")

print("Dataset shape:", data.shape)

print("\nClass distribution:")
print(data["Class"].value_counts())

# 2. Separate features and target
X = data.drop("Class", axis=1)
y = data["Class"]

# 3. Split training pool and testing data
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Split training pool into training and validation data
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full,
    y_train_full,
    test_size=0.2,
    random_state=42,
    stratify=y_train_full
)

print("\nTraining rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Testing rows:", len(X_test))

# 5. Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    max_depth=12,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)

# 6. Train model
print("\nTraining Random Forest...")
model.fit(X_train, y_train)

# 7. Get validation probabilities
val_probabilities = model.predict_proba(X_val)[:, 1]

# 8. Select threshold using validation F1 score
best_threshold = 0
best_f1 = 0

for threshold in val_probabilities:
    predictions = (val_probabilities >= threshold).astype(int)

    score = f1_score(y_val, predictions)

    if score > best_f1:
        best_f1 = score
        best_threshold = threshold

print("\nSelected threshold:", best_threshold)

# 9. Validation results
val_predictions = (
    val_probabilities >= best_threshold
).astype(int)

print("Validation precision:", precision_score(y_val, val_predictions))
print("Validation recall:", recall_score(y_val, val_predictions))
print("Validation F1-score:", f1_score(y_val, val_predictions))

# 10. Final test evaluation
test_probabilities = model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

print("\nRandom Forest Confusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

print("\nRandom Forest Classification Report:")
print(
    classification_report(
        y_test,
        test_predictions,
        target_names=["Legitimate", "Fraud"],
        zero_division=0
    )
)

print("\nTest Precision:", precision_score(y_test, test_predictions))
print("Test Recall:", recall_score(y_test, test_predictions))
print("Test F1 Score:", f1_score(y_test, test_predictions))

# 11. Feature importance
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\nTop 10 Important Features:")
print(importance.head(10))

# 12. Save model and threshold
joblib.dump(
    {
        "model": model,
        "threshold": best_threshold
    },
    "random_forest_model.pkl"
)

print("\nRandom Forest model and threshold saved successfully!")
