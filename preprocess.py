
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

# Load the dataset
data = pd.read_csv("dataset/ECG_MultiClass_dataset.csv")

# Separate input features and target
X = data.drop("Class", axis=1)
y = data["Class"]

# Split the dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Apply feature scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Create folders to save processed data
os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Save the processed data
joblib.dump(X_train, "outputs/X_train.pkl")
joblib.dump(X_test, "outputs/X_test.pkl")
joblib.dump(y_train, "outputs/y_train.pkl")
joblib.dump(y_test, "outputs/y_test.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("Data preprocessing completed successfully!")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Number of features:", X_train.shape[1])

