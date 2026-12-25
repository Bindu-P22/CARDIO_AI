
import pandas as pd

# Load dataset
data = pd.read_csv("dataset/ECG_MultiClass_dataset.csv")

# Check unique values of important features for each class
features = [
    "HR (bpm)",
    "R in aVR (mV)",
    "QRS duration (ms)",
    "BP systolic",
    "BP diastolic"
]

for feature in features:

    print("\nFeature:", feature)
    print("-----------------------------")

    for class_label in sorted(data["Class"].unique()):

        values = data.loc[
            data["Class"] == class_label, feature
        ].unique()

        values = sorted(values)

        print(
            "Class", class_label,
            "Unique values:", len(values),
            "First values:", values[:15]
        )

# Check correlations between features
print("\nFeature Correlation with Target")
print("--------------------------------")

correlation = data.corr(numeric_only=True)["Class"]
print(correlation.sort_values(ascending=False))
