
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold

# Load dataset
data = pd.read_csv("dataset/ECG_MultiClass_dataset.csv")

# Separate features and target
X = data.drop("Class", axis=1)
y = data["Class"]

# Three experiments
experiments = {
    "All Features": X,
    "Heart Rate Only": X[["HR (bpm)"]],
    "Without Heart Rate": X.drop(columns=["HR (bpm)"])
}

# Cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nTARGET LEAKAGE INVESTIGATION")
print("-" * 45)

for name, features in experiments.items():

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    scores = cross_val_score(
        model,
        features,
        y,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1
    )

    print(f"\n{name}")
    print("Fold accuracies:", scores.round(4))
    print("Average accuracy:", round(scores.mean() * 100, 2), "%")
