
import matplotlib.pyplot as plt
import numpy as np
import os

# Create outputs folder
os.makedirs("outputs", exist_ok=True)

# Model names
models = ["Random Forest", "SVM", "MLP"]

# Actual experimental results
test_accuracy = [99.80, 98.92, 98.65]
cv_accuracy = [99.77, 98.96, 98.61]

# Bar positions
x = np.arange(len(models))
width = 0.35

# Create chart
plt.figure(figsize=(10, 6))

bars1 = plt.bar(
    x - width / 2,
    test_accuracy,
    width,
    label="Test Accuracy"
)

bars2 = plt.bar(
    x + width / 2,
    cv_accuracy,
    width,
    label="5-Fold CV Mean"
)

# Add percentage labels
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.15,
            f"{height:.2f}%",
            ha="center",
            fontsize=10
        )

# Chart formatting
plt.title(
    "Model Performance Comparison",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Machine Learning Models", fontsize=12)
plt.ylabel("Accuracy (%)", fontsize=12)

plt.xticks(x, models)
plt.ylim(0, 103)

plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

# Save chart
plt.savefig(
    "outputs/model_performance_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Model Performance Comparison chart generated successfully!")
print("Saved at: outputs/model_performance_comparison.png")
