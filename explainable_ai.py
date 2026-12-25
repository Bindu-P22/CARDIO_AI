
import pandas as pd
import shap
import joblib
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("dataset/ECG_MultiClass_dataset.csv")

X = data.drop("Class", axis=1)

# Load trained Random Forest model
model = joblib.load("models/random_forest_model.pkl")

# Select a small sample for SHAP analysis
sample = X.sample(n=100, random_state=42)

# Create SHAP explainer
explainer = shap.TreeExplainer(model)

# Calculate SHAP values
shap_values = explainer.shap_values(sample)

# Display feature importance
print("SHAP analysis completed successfully!")

# Generate feature importance graph
shap.summary_plot(
    shap_values,
    sample,
    show=False
)

plt.tight_layout()
plt.savefig("outputs/shap_feature_importance.png", dpi=300)
plt.show()

print("SHAP graph saved successfully!")


