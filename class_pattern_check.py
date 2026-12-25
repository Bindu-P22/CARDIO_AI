
import pandas as pd

data = pd.read_csv("dataset/ECG_MultiClass_dataset.csv")

features = [
    "HR (bpm)",
    "PR duration (ms)",
    "QRS duration (ms)",
    "QT/QTc interval (ms)",
    "R in aVR (mV)",
    "age"
]

for feature in features:

    print("\nFeature:", feature)
    print("------------------------")

    for class_value in sorted(data["Class"].unique()):

        values = data[data["Class"] == class_value][feature]

        print(
            "Class", class_value,
            "| Min:", values.min(),
            "| Max:", values.max(),
            "| Mean:", round(values.mean(), 2),
            "| Unique:", values.nunique()
        )
