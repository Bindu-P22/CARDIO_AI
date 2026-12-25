
import joblib
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load preprocessed data
X_train = joblib.load("outputs/X_train.pkl")
X_test = joblib.load("outputs/X_test.pkl")
y_train = joblib.load("outputs/y_train.pkl")
y_test = joblib.load("outputs/y_test.pkl")

# Create the SVM model
model = SVC(kernel="rbf", C=1.0, gamma="scale")

# Train the model
print("Training SVM model...")
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nSVM Model Results")
print("-----------------")
print("Accuracy:", round(accuracy * 100, 2), "%")

# Display classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Display confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save the model
joblib.dump(model, "models/svm_model.pkl")

print("\nSVM model saved successfully!")
