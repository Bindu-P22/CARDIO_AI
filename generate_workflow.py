
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# Create figure
fig, ax = plt.subplots(figsize=(12, 17))
ax.set_xlim(0, 12)
ax.set_ylim(0, 20)
ax.axis("off")

# Add title
ax.text(
    6, 19.3,
    "CARDIOAI SYSTEM WORKFLOW",
    ha="center",
    va="center",
    fontsize=19,
    fontweight="bold"
)

def add_box(x, y, width, height, title, description="",
            color="#EAF2F8"):

    box = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.15",
        linewidth=1.5,
        edgecolor="#24476B",
        facecolor=color
    )

    ax.add_patch(box)

    ax.text(
        x + width / 2,
        y + height * 0.65,
        title,
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold"
    )

    if description:
        ax.text(
            x + width / 2,
            y + height * 0.30,
            description,
            ha="center",
            va="center",
            fontsize=9,
            wrap=True
        )

def add_arrow(x1, y1, x2, y2):
    arrow = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=18,
        linewidth=1.5,
        color="#333333"
    )
    ax.add_patch(arrow)


# 1. Dataset
add_box(
    2, 17.2, 8, 1.1,
    "1. ECG DATASET COLLECTION",
    "Cardiovascular-related clinical features and target classes"
)

# 2. Preprocessing
add_box(
    2, 14.9, 8, 1.1,
    "2. DATA PREPROCESSING",
    "Feature and target separation and data preparation"
)

# 3. Dataset splitting
add_box(
    2, 12.6, 8, 1.1,
    "3. DATASET SPLITTING",
    "Training data (80%) and testing data (20%)"
)

# Arrows
add_arrow(6, 17.2, 6, 16.0)
add_arrow(6, 14.9, 6, 13.7)

# 4. Model training heading
ax.text(
    6, 11.8,
    "4. MACHINE LEARNING MODEL TRAINING",
    ha="center",
    fontsize=13,
    fontweight="bold"
)

# Three models
add_box(
    0.5, 9.8, 3.4, 1.2,
    "RANDOM FOREST",
    "Ensemble classifier",
    "#E8F6F3"
)

add_box(
    4.3, 9.8, 3.4, 1.2,
    "SVM",
    "RBF kernel classifier",
    "#E8F6F3"
)

add_box(
    8.1, 9.8, 3.4, 1.2,
    "MLP",
    "Neural network classifier",
    "#E8F6F3"
)

# Connect splitting to models
add_arrow(6, 12.6, 6, 11.3)
add_arrow(6, 11.3, 2.2, 11.3)
add_arrow(2.2, 11.3, 2.2, 11.0)
add_arrow(6, 11.3, 6, 11.0)
add_arrow(6, 11.3, 9.8, 11.0)

# 5. Evaluation
add_box(
    2, 7.7, 8, 1.1,
    "5. MODEL EVALUATION AND COMPARISON",
    "Accuracy, classification report and confusion matrix"
)

add_arrow(2.2, 9.8, 2.2, 9.2)
add_arrow(6, 9.8, 6, 9.2)
add_arrow(9.8, 9.8, 9.8, 9.2)

# Join model evaluation arrows
add_arrow(2.2, 9.2, 2.2, 8.25)
add_arrow(6, 9.2, 6, 8.9)
add_arrow(9.8, 9.2, 9.8, 8.25)
add_arrow(2.2, 8.25, 6, 8.25)
add_arrow(9.8, 8.25, 6, 8.25)

# 6. Model saving
add_box(
    2, 5.7, 8, 1.1,
    "6. TRAINED MODEL SAVING",
    "Save trained classifiers as PKL files in the models folder"
)

add_arrow(6, 7.7, 6, 6.8)

# 7. SHAP
add_box(
    2, 3.7, 8, 1.1,
    "7. EXPLAINABLE AI USING SHAP",
    "Explain individual Random Forest predictions using feature contributions",
    "#FCF3CF"
)

add_arrow(6, 5.7, 6, 4.8)

# 8. Output
add_box(
    2, 1.5, 8, 1.2,
    "8. CARDIOAI PREDICTION OUTPUT",
    "Predicted cardiovascular class and SHAP explanation",
    "#D5F5E3"
)

add_arrow(6, 3.7, 6, 2.7)

# Save image
plt.savefig(
    "outputs/CardioAI_System_Workflow.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()

print("CardioAI System Workflow generated successfully!")
print("Saved at: outputs/CardioAI_System_Workflow.png")
