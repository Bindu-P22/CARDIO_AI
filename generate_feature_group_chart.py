import matplotlib.pyplot as plt
import os

# Create outputs folder if it does not exist
os.makedirs("outputs", exist_ok=True)

# Feature group accuracy results
feature_groups = [
    "All Features",
    "Without HR, R in aVR\nand Age",
    "ECG Features Only",
    "Clinical Features Only"
]

accuracies = [99.77, 98.30, 99.72, 71.68]

# Create figure
plt.figure(figsize=(11, 6))

# Generate bar chart
bars = plt.bar(
    feature_groups,
    accuracies,
    width=0.55
)

# Add accuracy values above bars
for bar, accuracy in zip(bars, accuracies):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{accuracy:.2f}%",
        ha="center",
        fontsize=11,
        fontweight="bold"
    )

# Chart formatting
plt.title(
    "Feature Group Accuracy Comparison",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Feature Groups", fontsize=12)
plt.ylabel("Classification Accuracy (%)", fontsize=12)

plt.ylim(0, 110)
plt.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

# Save chart
plt.savefig(
    "outputs/feature_group_accuracy_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Feature Group Accuracy Comparison chart generated successfully!")
print("Saved at: outputs/feature_group_accuracy_comparison.png")