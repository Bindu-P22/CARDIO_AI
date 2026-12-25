
import pandas as pd

# Load dataset
data = pd.read_csv("dataset/ECG_MultiClass_dataset.csv")

# Analyse heart rate for each class
print("HEART RATE ANALYSIS BY CLASS")

hr_analysis = data.groupby("Class")["HR (bpm)"].agg(
    ["min", "max", "mean", "median"]
)

print(hr_analysis)

# Analyse all numerical features by class
print("\nFEATURE MEAN VALUES BY CLASS")

feature_analysis = data.groupby("Class").mean(numeric_only=True)

print(feature_analysis.round(2))

# Check unique heart rate values per class
print("\nHEART RATE RANGE OVERLAP CHECK")

for class_id in sorted(data["Class"].unique()):
    class_data = data[data["Class"] == class_id]

    print(
        f"Class {class_id}: "
        f"Minimum HR = {class_data['HR (bpm)'].min()}, "
        f"Maximum HR = {class_data['HR (bpm)'].max()}"
    )
