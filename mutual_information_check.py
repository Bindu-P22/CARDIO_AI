
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

data = pd.read_csv("dataset/ECG_MultiClass_dataset.csv")

X = data.drop("Class", axis=1)
y = data["Class"]

scores = mutual_info_classif(
    X,
    y,
    random_state=42
)

result = pd.DataFrame({
    "Feature": X.columns,
    "Mutual Information": scores
})

result = result.sort_values(
    by="Mutual Information",
    ascending=False
)

print("\nMUTUAL INFORMATION ANALYSIS")
print("---------------------------")
print(result.to_string(index=False))
