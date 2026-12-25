
import pandas as pd
import numpy as np
import shap
import joblib
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("dataset/ECG_MultiClass_dataset.csv")
X = data.drop("Class", axis=1)

# Load trained Random Forest model
model = joblib.load("models/random_forest_model.pkl")

# Select one record
sample = X.iloc[[0]]

# Predict the class
prediction = model.predict(sample)[0]
class_index = list(model.classes_).index(prediction)

# Create SHAP explainer
explainer = shap.TreeExplainer(model)

# Calculate SHAP values
shap_values = explainer.shap_values(sample)

# Extract SHAP values for the predicted class
if isinstance(shap_values, list):
    values = shap_values[class_index][0]
else:
    values = np.asarray(shap_values)[0, :, class_index]

# Extract expected value
expected_value = np.asarray(explainer.expected_value)[class_index]

# Create individual explanation
explanation = shap.Explanation(
    values=values,
    base_values=expected_value,
    data=sample.iloc[0].values,
    feature_names=X.columns.tolist()
)

# Display prediction
class_names = {
    0: "Normal",
    1: "Cardiac Arrhythmia",
    2: "Coronary Heart Disease",
    3: "Cardiomyopathy",
    4: "Stroke-related ECG patterns",
    5: "Heart Failure"
}

print("Predicted Class:", class_names.get(prediction, prediction))
print("Individual SHAP explanation generated!")

# Generate waterfall graph
shap.plots.waterfall(explanation, show=False)

plt.tight_layout()
plt.savefig(
    "outputs/shap_individual_explanation.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

print("Individual SHAP graph saved successfully!")
