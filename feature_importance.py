
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load the original dataset
data = pd.read_csv("dataset/ECG_MultiClass_dataset.csv")

# Separate features and target
X = data.drop("Class", axis=1)

# Load trained Random Forest model
model = joblib.load("models/random_forest_model.pkl")

# Get feature importance values
importance = model.feature_importances_

# Create a table
feature_data = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

# Sort features by importance
feature_data = feature_data.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(feature_data.to_string(index=False))

# Plot feature importance
plt.figure(figsize=(10, 7))

plt.barh(
    feature_data["Feature"],
    feature_data["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("ECG Features")
plt.title("Random Forest Feature Importance")

plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig("outputs/feature_importance.png", dpi=300)
plt.show()

print("\nFeature importance graph saved successfully!")
