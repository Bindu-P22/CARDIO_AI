
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

# Load dataset
data = pd.read_csv("dataset/ECG_MultiClass_dataset.csv")

X = data.drop("Class", axis=1)
y = data["Class"]

# ECG measurement features
ecg_features = [
    "HR (bpm)",
    "PR duration (ms)",
    "QRS duration (ms)",
    "QT/QTc interval (ms)",
    "QRS axis",
    "RV5/SV1 (mV)",
    "R in aVR (mV)",
    "P axis",
    "R axis",
    "T axis"
]

# Clinical features
clinical_features = [
    "BP systolic",
    "BP diastolic",
    "age",
    "diabetes",
    "cholesterol",
    "family_history",
    "medication",
    "smoking",
    "Sex"
]

# Prepare feature groups
feature_groups = {
    "All features": X,

    "Without HR, R in aVR and age":
        X.drop(columns=[
            "HR (bpm)",
            "R in aVR (mV)",
            "age"
        ]),

    "ECG features only":
        X[ecg_features],

    "Clinical features only":
        X[clinical_features]
}

# Five-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nFEATURE GROUP COMPARISON")
print("------------------------")

for name, features in feature_groups.items():

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    scores = cross_val_score(
        model,
        features,
        y,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1
    )

    print("\n", name)
    print("Mean accuracy:",
          round(scores.mean() * 100, 2), "%")
    print("Fold scores:", scores.round(4))
