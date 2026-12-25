
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# Create output directory
os.makedirs("outputs", exist_ok=True)

# Create figure
fig, ax = plt.subplots(figsize=(18, 11))
ax.set_xlim(0, 18)
ax.set_ylim(0, 11)
ax.axis("off")

# Colors
navy = "#123B68"
blue = "#DCEBFA"
light = "#F4F8FD"
dark = "#172B4D"
green = "#DDF2E5"

def add_box(x, y, w, h, title, details,
            color=light, title_color=navy):

    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.08,rounding_size=0.15",
        linewidth=1.8,
        edgecolor=navy,
        facecolor=color
    )
    ax.add_patch(box)

    ax.text(
        x + w/2, y + h - 0.35,
        title,
        ha="center", va="center",
        fontsize=11, fontweight="bold",
        color=title_color
    )

    ax.text(
        x + w/2, y + h/2 - 0.15,
        details,
        ha="center", va="center",
        fontsize=9, color=dark,
        linespacing=1.5
    )


def add_arrow(x1, y1, x2, y2):
    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>",
        mutation_scale=17,
        linewidth=1.8,
        color=navy,
        connectionstyle="arc3,rad=0"
    )
    ax.add_patch(arrow)


# Main title
ax.text(
    9, 10.55,
    "SYSTEM ARCHITECTURE OF THE PROPOSED CARDIOAI SYSTEM",
    ha="center", va="center",
    fontsize=17, fontweight="bold",
    color=navy
)

# Row 1: Dataset and preprocessing
add_box(
    0.5, 8.5, 3.3, 1.3,
    "ECG MULTI-CLASS DATASET",
    "ECG_MultiClass_dataset.csv\n24,894 records | 19 features"
)

add_box(
    5.0, 8.5, 3.3, 1.3,
    "DATA PREPARATION",
    "Dataset inspection\nDuplicate and label checks"
)

add_box(
    9.5, 8.5, 3.3, 1.3,
    "FEATURE AND TARGET",
    "Input features (X)\nTarget class (y)"
)

add_box(
    14.0, 8.5, 3.3, 1.3,
    "DATASET SPLITTING",
    "Training data: 80%\nTesting data: 20%"
)

add_arrow(3.8, 9.15, 5.0, 9.15)
add_arrow(8.3, 9.15, 9.5, 9.15)
add_arrow(12.8, 9.15, 14.0, 9.15)

# Row 2: Machine learning models
add_box(
    1.0, 5.9, 4.0, 1.5,
    "RANDOM FOREST",
    "Ensemble learning\nClassification model",
    color=blue
)

add_box(
    7.0, 5.9, 4.0, 1.5,
    "SUPPORT VECTOR MACHINE",
    "RBF kernel\nStandardScaler pipeline",
    color=blue
)

add_box(
    13.0, 5.9, 4.0, 1.5,
    "MULTI-LAYER PERCEPTRON",
    "Neural network classifier\nStandardScaler pipeline",
    color=blue
)

# Dataset splitting to models
add_arrow(15.65, 8.5, 15.0, 7.4)
add_arrow(15.0, 7.4, 9.0, 7.4)
add_arrow(9.0, 7.4, 3.0, 7.4)
add_arrow(3.0, 7.4, 3.0, 7.4)

# Row 3: Evaluation
add_box(
    5.0, 3.7, 8.0, 1.2,
    "MODEL EVALUATION AND COMPARISON",
    "Stratified 5-Fold Cross-Validation | Accuracy | Standard Deviation\n"
    "Test-set evaluation: Accuracy, Classification Report and Confusion Matrix"
)

add_arrow(3.0, 5.9, 6.0, 4.9)
add_arrow(9.0, 5.9, 9.0, 4.9)
add_arrow(15.0, 5.9, 12.0, 4.9)

# Row 4: Selected model and explainability
add_box(
    0.8, 1.5, 4.0, 1.3,
    "SELECTED MODEL",
    "Random Forest\nFinal prediction model",
    color=green
)

add_box(
    6.0, 1.5, 4.0, 1.3,
    "SHAP EXPLAINABILITY",
    "Global feature importance\nIndividual prediction explanation"
)

add_box(
    12.0, 1.5, 4.5, 1.3,
    "SAVED MODEL AND SCALER",
    "Trained model (.pkl)\nRequired preprocessing artifact"
)

add_arrow(5.0, 3.7, 3.0, 2.8)
add_arrow(4.8, 2.15, 6.0, 2.15)
add_arrow(10.0, 2.15, 12.0, 2.15)

# Dashboard and prediction flow
add_box(
    0.8, 0.0, 4.0, 1.0,
    "STREAMLIT CARDIOAI DASHBOARD",
    "User enters ECG and clinical features",
    color=blue
)

add_box(
    7.0, 0.0, 4.0, 1.0,
    "DISEASE CLASS PREDICTION",
    "Predicted class and probability",
    color=green
)

add_box(
    13.0, 0.0, 4.0, 1.0,
    "EXPLANATION DISPLAY",
    "SHAP feature impact and prediction explanation"
)

add_arrow(3.0, 1.5, 3.0, 1.0)
add_arrow(4.8, 0.5, 7.0, 0.5)
add_arrow(11.0, 0.5, 13.0, 0.5)

# Model connection to dashboard (visual connector)
add_arrow(14.25, 1.5, 4.0, 1.0)

# Footer
ax.text(
    9, -0.55,
    "Figure 3.1: System Architecture of the Proposed CardioAI System",
    ha="center", fontsize=12, fontweight="bold",
    color=dark
)

plt.tight_layout()

# Save high-resolution image
output_path = "outputs/system_architecture.png"

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close()

print("System Architecture Diagram generated successfully!")
print("Saved at:", output_path)
