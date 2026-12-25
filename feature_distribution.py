
import pandas as pd

# Load dataset
data = pd.read_csv("dataset/ECG_MultiClass_dataset.csv")

# Select important features
features = [
    "HR (bpm)",
    "R in aVR (mV)",
    "QRS duration (ms)",
    "BP systolic",
    "BP diastolic"
]

# Calculate minimum, maximum and average values
for feature in features:

    print("\nFeature:", feature)
    print("--------------------------")

    result = data.groupby("Class")[feature].agg(
        ["min", "max", "mean", "std"]
    )

    print(result.round(2))
