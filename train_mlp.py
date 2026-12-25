
import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load preprocessed data
X_train = joblib.load("outputs/X_train.pkl")
X_test = joblib.load("outputs/X_test.pkl")
y_train = joblib.load("outputs/y_train.pkl")
y_test = joblib.load("outputs/y_test.pkl")

# Create the MLP neural network
model = MLPClassifier(
    hidden_layer_sizes=(100, 50),
    activation="relu",
    solver="adam",
    max_iter=300,
    random_state=42,
    early_stopping=True
)

# Train the model
print("Training MLP model...")
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nMLP Neural Network Results")
print("--------------------------")
print("Accuracy:", round(accuracy * 100, 2), "%")

# Display classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Display confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save the trained model
joblib.dump(model, "models/mlp_model.pkl")

print("\nMLP model saved successfully!")
