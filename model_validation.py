
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

# Load the original dataset
data = pd.read_csv("dataset/ECG_MultiClass_dataset.csv")

X = data.drop("Class", axis=1)
y = data["Class"]

# Check duplicate records
print("Total records:", len(data))
print("Duplicate rows:", data.duplicated().sum())

# Check identical features with different class labels
duplicate_features = data[
    data.duplicated(subset=X.columns, keep=False)
]

conflicting = duplicate_features.groupby(
    list(X.columns)
)["Class"].nunique()

print("Identical feature groups with different labels:",
      (conflicting > 1).sum())

# Set up cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Define models
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(kernel="rbf", C=1.0))
    ]),

    "MLP": Pipeline([
        ("scaler", StandardScaler()),
        ("model", MLPClassifier(
            hidden_layer_sizes=(100, 50),
            max_iter=300,
            random_state=42,
            early_stopping=True
        ))
    ])
}

# Evaluate each model
print("\n5-Fold Cross-Validation Results")
print("--------------------------------")

for name, model in models.items():
    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1
    )

    print("\n", name)
    print("Fold scores:", scores.round(4))
    print("Mean accuracy:", round(scores.mean() * 100, 2), "%")
    print("Standard deviation:", round(scores.std() * 100, 2), "%")
