
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load the preprocessed data
X_train = joblib.load("outputs/X_train.pkl")
X_test = joblib.load("outputs/X_test.pkl")
y_train = joblib.load("outputs/y_train.pkl")
y_test = joblib.load("outputs/y_test.pkl")

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train the model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Random Forest Model Results")
print("---------------------------")
print("Accuracy:", round(accuracy * 100, 2), "%")

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Calculate confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Class names
class_names = [
    "Normal",
    "Arrhythmia",
    "CHD",
    "Cardiomyopathy",
    "Stroke",
    "Heart Failure"
]

# Generate confusion matrix graph
plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.xticks(rotation=35, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()

# Save graph
plt.savefig(
    "outputs/random_forest_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Save trained model
joblib.dump(
    model,
    "models/random_forest_model.pkl"
)

print("\nModel saved successfully!")
print("Confusion matrix graph saved successfully!")
