
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

data = pd.read_csv("dataset/ECG_MultiClass_dataset.csv")

y = data["Class"]

features_to_test = [
    "HR (bpm)",
    "PR duration (ms)",
    "QRS duration (ms)",
    "QT/QTc interval (ms)",
    "QRS axis",
    "RV5/SV1 (mV)",
    "R in aVR (mV)",
    "P axis",
    "R axis",
    "T axis",
    "age",
    "BP systolic",
    "BP diastolic"
]

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nINDIVIDUAL FEATURE TEST")
print("-----------------------")

for feature in features_to_test:

    X = data[[feature]]

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="accuracy"
    )

    print(
        feature,
        ":", round(scores.mean() * 100, 2), "%"
    )
