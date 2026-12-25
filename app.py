
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="CardioAI | Clinical Intelligence",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "ECG_MultiClass_dataset.csv"
MODEL_PATH = BASE_DIR / "models" / "random_forest_model.pkl"

# =====================================================
# LOAD DATASET AND MODEL
# =====================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


try:
    model = load_model()
    dataset = load_dataset()

except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.stop()


# =====================================================
# FEATURE CONFIGURATION
# =====================================================

FEATURES = [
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

CLASS_NAMES = {
    0: "Normal",
    1: "Cardiac Arrhythmia",
    2: "Coronary Heart Disease",
    3: "Cardiomyopathy",
    4: "Stroke-related ECG Patterns",
    5: "Heart Failure"
}

BINARY_FEATURES = [
    "diabetes",
    "family_history",
    "medication",
    "smoking",
    "Sex"
]

# Use the exact feature order expected by the model.
if hasattr(model, "feature_names_in_"):
    FEATURES = list(model.feature_names_in_)


# =====================================================
# PAGE NAVIGATION
# =====================================================

if "page" not in st.session_state:
    st.session_state.page = "ECG Assessment"


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

:root {
    --emerald: #123D37;
    --emerald-light: #1C5148;
    --gold: #C6A76A;
    --gold-light: #D6B878;
    --ivory: #F4F0E7;
    --beige: #E8DFCF;
    --cream: #FFFCF6;
    --text: #263A35;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background-color: var(--ivory);
    color: var(--text);
}

[data-testid="stSidebar"] {
    background-color: var(--emerald);
}

[data-testid="stSidebar"] * {
    color: #FFFCF6 !important;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(214, 184, 120, 0.4);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

.main-header {
    background: linear-gradient(120deg, #123D37, #1C5148);
    border: 1px solid #C6A76A;
    border-radius: 18px;
    padding: 35px;
    margin-bottom: 25px;
}

.main-header h1 {
    color: #FFFCF6;
    font-family: 'Playfair Display', serif;
    font-size: 36px;
    margin-bottom: 12px;
}

.main-header p {
    color: #E8DFCF;
    font-size: 15px;
    line-height: 1.8;
}

.main-header .eyebrow {
    color: #D6B878;
    font-size: 12px;
    letter-spacing: 3px;
    font-weight: bold;
}

.section-heading {
    color: #123D37;
    font-family: 'Playfair Display', serif;
    font-size: 25px;
    font-weight: 700;
    margin-top: 20px;
    margin-bottom: 16px;
}

.metric-card {
    background: #FFFCF6;
    border: 1px solid #E8DFCF;
    border-left: 4px solid #C6A76A;
    border-radius: 12px;
    padding: 20px;
    min-height: 112px;
}

.metric-label {
    color: #6F7C73;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.metric-value {
    color: #123D37;
    font-size: 27px;
    font-weight: 700;
    margin-top: 8px;
}

.result-card {
    background: #123D37;
    border: 1px solid #C6A76A;
    border-radius: 16px;
    padding: 28px;
    color: #FFFCF6;
    margin-top: 12px;
}

.result-card h2 {
    color: #D6B878;
    font-family: 'Playfair Display', serif;
    font-size: 27px;
}

.result-card p {
    color: #FFFCF6;
    font-size: 16px;
}

.info-card {
    background: #FFFCF6;
    border: 1px solid #E8DFCF;
    border-radius: 12px;
    padding: 22px;
}

.stButton > button {
    background: #123D37;
    color: #FFFCF6;
    border: 1px solid #C6A76A;
    border-radius: 9px;
    padding: 12px 25px;
    font-weight: 700;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: #1C5148;
    color: #D6B878;
    border-color: #D6B878;
}

div[data-testid="stForm"] {
    background: #FFFCF6;
    border: 1px solid #E8DFCF;
    border-radius: 14px;
    padding: 24px;
}

label {
    color: #263A35 !important;
    font-weight: 600 !important;
}

div[data-testid="stMetric"] {
    background: #FFFCF6;
    border: 1px solid #E8DFCF;
    border-radius: 10px;
    padding: 16px;
}

.footer {
    text-align: center;
    color: #758078;
    font-size: 12px;
    border-top: 1px solid #D8CEBC;
    padding-top: 20px;
    margin-top: 45px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.markdown("""
    <div style="text-align:center; padding:20px 5px;">
        <div style="font-size:42px;">❤️</div>
        <h2 style="font-family:'Playfair Display',serif;
                   color:#D6B878 !important;
                   margin-bottom:0;">
            CardioAI
        </h2>
        <p style="font-size:12px; letter-spacing:2px;">
            CLINICAL INTELLIGENCE
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### Dashboard")
    st.caption("ECG Classification System")

    if st.button(
        "ECG Assessment",
        use_container_width=True
    ):
        st.session_state.page = "ECG Assessment"

    if st.button(
        "Model Performance",
        use_container_width=True
    ):
        st.session_state.page = "Model Performance"

    if st.button(
        "About Project",
        use_container_width=True
    ):
        st.session_state.page = "About Project"

    st.markdown("---")

    st.markdown("### Model Information")
    st.write("**Algorithm:** Random Forest")
    st.write("**Input:** ECG and clinical features")
    st.write("**Output:** Six classes")

    st.markdown("---")

    st.markdown("### Project Modules")
    st.write("• ECG Assessment")
    st.write("• Disease Classification")
    st.write("• Probability Analysis")
    st.write("• Explainable AI")

    st.markdown("---")

    st.caption("M.Tech Data Science Project")


# =====================================================
# MODEL PERFORMANCE DASHBOARD
# =====================================================

if st.session_state.page == "Model Performance":

    st.markdown("""
    <div class="main-header">
        <div class="eyebrow">
            CARDIOVASCULAR ANALYTICS · MODEL EVALUATION
        </div>
        <h1>Model Performance Dashboard</h1>
        <p>
            Comparative evaluation of machine learning models
            for ECG-based cardiovascular classification.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Actual experimental results
    performance = pd.DataFrame({
        "Model": ["Random Forest", "SVM", "MLP"],
        "Test Accuracy": [99.80, 98.92, 98.65],
        "5-Fold CV Mean": [99.77, 98.96, 98.61]
    })

    # -------------------------------------------------
    # PERFORMANCE METRIC CARDS
    # -------------------------------------------------

    st.markdown(
        '<div class="section-heading">Model Accuracy Overview</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Random Forest", "99.80%")
    col2.metric("SVM", "98.92%")
    col3.metric("MLP", "98.65%")

    st.markdown("---")

    # -------------------------------------------------
    # MODEL PERFORMANCE COMPARISON
    # -------------------------------------------------

    st.markdown(
        '<div class="section-heading">Model Performance Comparison</div>',
        unsafe_allow_html=True
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    x = np.arange(len(performance))
    width = 0.35

    bars1 = ax.bar(
        x - width / 2,
        performance["Test Accuracy"],
        width,
        label="Test Accuracy"
    )

    bars2 = ax.bar(
        x + width / 2,
        performance["5-Fold CV Mean"],
        width,
        label="5-Fold CV Mean"
    )

    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.12,
                f"{height:.2f}%",
                ha="center",
                fontsize=9
            )

    ax.set_xticks(x)
    ax.set_xticklabels(performance["Model"])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 103)
    ax.set_title("Machine Learning Model Comparison")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # -------------------------------------------------
    # PERFORMANCE COMPARISON TABLE
    # -------------------------------------------------

    st.markdown(
        '<div class="section-heading">Performance Comparison Table</div>',
        unsafe_allow_html=True
    )

    st.dataframe(
        performance.style.format({
            "Test Accuracy": "{:.2f}%",
            "5-Fold CV Mean": "{:.2f}%"
        }),
        use_container_width=True,
        hide_index=True
    )

    # -------------------------------------------------
    # RANDOM FOREST CONFUSION MATRIX
    # -------------------------------------------------

    st.markdown("---")

    st.markdown(
        '<div class="section-heading">Random Forest Confusion Matrix</div>',
        unsafe_allow_html=True
    )

    confusion_matrix = np.array([
        [829, 0, 0, 0, 0, 0],
        [0, 820, 0, 0, 10, 0],
        [0, 0, 830, 0, 0, 0],
        [0, 0, 0, 830, 0, 0],
        [0, 0, 0, 0, 830, 0],
        [0, 0, 0, 0, 0, 830]
    ])

    class_labels = [
        "Normal",
        "Arrhythmia",
        "CHD",
        "Cardiomyopathy",
        "Stroke-related",
        "Heart Failure"
    ]

    fig, ax = plt.subplots(figsize=(10, 7))

    image = ax.imshow(confusion_matrix, cmap="YlGn")

    ax.set_xticks(range(6))
    ax.set_yticks(range(6))

    ax.set_xticklabels(
        class_labels,
        rotation=35,
        ha="right"
    )

    ax.set_yticklabels(class_labels)

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    ax.set_title("Random Forest Confusion Matrix")

    for i in range(6):
        for j in range(6):
            ax.text(
                j,
                i,
                str(confusion_matrix[i, j]),
                ha="center",
                va="center",
                color="black"
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.info(
        "Random Forest achieved the highest test accuracy "
        "among the three evaluated models."
    )

    st.warning(
        "These are experimental results from the academic project. "
        "They do not establish clinical validity or diagnostic accuracy "
        "in real-world patients."
    )

    st.markdown("---")

    st.markdown("""
    <div class="footer">
        <b>CardioAI | Clinical Intelligence Dashboard</b><br>
        Explainable AI-Based ECG Classification Using Machine Learning
    </div>
    """, unsafe_allow_html=True)

    st.stop()


# =====================================================
# ABOUT PROJECT DASHBOARD
# =====================================================

if st.session_state.page == "About Project":

    st.markdown("""
    <div class="main-header">
        <div class="eyebrow">
            CARDIOVASCULAR ANALYTICS · ABOUT THE PROJECT
        </div>
        <h1>About CardioAI</h1>
        <p>
            Explainable AI-Based ECG Classification for
            Cardiovascular Disease Detection Using Machine Learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # -------------------------------------------------
    # PROJECT INTRODUCTION
    # -------------------------------------------------

    st.markdown(
        '<div class="section-heading">Project Overview</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-card">
        <p>
        CardioAI is a machine learning-based cardiovascular
        classification system developed to analyse ECG-related
        measurements and clinical information.
        </p>
        <p>
        The system uses Random Forest as its primary classification
        model and also evaluates Support Vector Machine (SVM)
        and Multi-Layer Perceptron (MLP).
        </p>
        <p>
        SHAP-based Explainable Artificial Intelligence is integrated
        to provide insights into the contribution of input features
        to model predictions.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # -------------------------------------------------
    # PROJECT DETAILS
    # -------------------------------------------------

    st.markdown(
        '<div class="section-heading">Project Details</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="info-card">
            <b>Project Title</b>
            <p>
            Explainable AI-Based ECG Classification for
            Cardiovascular Disease Detection Using Machine Learning
            </p>

            <b>Application Name</b>
            <p>CardioAI – Clinical Intelligence Dashboard</p>

            <b>Project Domain</b>
            <p>Healthcare and Artificial Intelligence</p>

            <b>Degree</b>
            <p>M.Tech – Data Science</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="info-card">
            <b>Primary Algorithm</b>
            <p>Random Forest Classifier</p>

            <b>Other Algorithms</b>
            <p>Support Vector Machine and MLP</p>

            <b>Explainability Technique</b>
            <p>SHAP (SHapley Additive exPlanations)</p>

            <b>Development Framework</b>
            <p>Python and Streamlit</p>
        </div>
        """, unsafe_allow_html=True)

    # -------------------------------------------------
    # DATASET INFORMATION
    # -------------------------------------------------

    st.markdown(
        '<div class="section-heading">Dataset Information</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", f"{len(dataset):,}")
    col2.metric("Input Features", str(len(FEATURES)))
    col3.metric("Output Classes", "6")

    st.caption("Dataset: ECG_MultiClass_dataset.csv")

    # -------------------------------------------------
    # CLASSIFICATION CATEGORIES
    # -------------------------------------------------

    st.markdown(
        '<div class="section-heading">Classification Categories</div>',
        unsafe_allow_html=True
    )

    class_data = pd.DataFrame({
        "Class Label": [0, 1, 2, 3, 4, 5],
        "Cardiovascular Category": [
            "Normal",
            "Cardiac Arrhythmia",
            "Coronary Heart Disease",
            "Cardiomyopathy",
            "Stroke-related ECG Patterns",
            "Heart Failure"
        ]
    })

    st.dataframe(
        class_data,
        use_container_width=True,
        hide_index=True
    )

    # -------------------------------------------------
    # PROJECT OBJECTIVES
    # -------------------------------------------------

    st.markdown(
        '<div class="section-heading">Project Objectives</div>',
        unsafe_allow_html=True
    )

    objectives = [
        "Develop a machine learning-based ECG classification system.",
        "Evaluate Random Forest, SVM, and MLP algorithms.",
        "Identify the best-performing model using evaluation metrics.",
        "Provide class probability estimates for predictions.",
        "Integrate SHAP for model explainability.",
        "Develop an interactive healthcare analytics dashboard."
    ]

    for objective in objectives:
        st.markdown(f"- {objective}")

    # -------------------------------------------------
    # TECHNOLOGIES USED
    # -------------------------------------------------

    st.markdown(
        '<div class="section-heading">Technologies Used</div>',
        unsafe_allow_html=True
    )

    technologies = pd.DataFrame({
        "Technology": [
            "Python",
            "Pandas and NumPy",
            "Scikit-learn",
            "Matplotlib",
            "SHAP",
            "Streamlit",
            "Joblib",
            "Visual Studio Code"
        ],
        "Purpose": [
            "Programming language",
            "Data processing",
            "Machine learning algorithms",
            "Data visualization",
            "Explainable AI",
            "Dashboard development",
            "Model saving and loading",
            "Development environment"
        ]
    })

    st.dataframe(
        technologies,
        use_container_width=True,
        hide_index=True
    )

    # -------------------------------------------------
    # PROJECT LIMITATIONS
    # -------------------------------------------------

    st.markdown(
        '<div class="section-heading">Project Limitations</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-card">
        <ul>
            <li>The system depends on the dataset used during model training.</li>
            <li>Patient-independent validation has not been performed.</li>
            <li>The dataset does not contain patient identifiers.</li>
            <li>Clinical validation and real-world deployment are outside
            the scope of this academic prototype.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    # -------------------------------------------------
    # DISCLAIMER
    # -------------------------------------------------

    st.markdown("---")

    st.warning(
        "CardioAI is an academic research prototype developed "
        "for educational purposes. It is not a clinically validated "
        "medical diagnostic system and must not replace professional "
        "medical evaluation."
    )

    st.markdown("""
    <div class="footer">
        <b>CardioAI | Clinical Intelligence Dashboard</b><br>
        M.Tech Data Science Academic Project
    </div>
    """, unsafe_allow_html=True)

    st.stop()


# =====================================================
# ECG ASSESSMENT DASHBOARD
# =====================================================

# MAIN HEADER

with st.container():

    st.markdown("""
    <div class="main-header">
        <div class="eyebrow">
            CARDIOVASCULAR ANALYTICS · AI POWERED
        </div>
        <h1>Clinical Intelligence Dashboard</h1>
        <p>
            ECG-based cardiovascular classification powered by
            machine learning and explainable artificial intelligence.
        </p>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# SYSTEM OVERVIEW
# =====================================================

st.markdown(
    '<div class="section-heading">System Overview</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">Machine Learning Model</div>
        <div class="metric-value">Random Forest</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">Input Features</div>
        <div class="metric-value">19 Features</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">Classification Classes</div>
        <div class="metric-value">6 Classes</div>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# PATIENT ASSESSMENT FORM
# =====================================================

st.markdown(
    '<div class="section-heading">Patient ECG Assessment</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="info-card">
    Enter the ECG and clinical measurements below to generate
    a machine learning classification result.
</div>
""", unsafe_allow_html=True)


# Use dataset statistics for sensible input ranges and defaults.

numeric_features = [
    feature for feature in FEATURES
    if feature in dataset.columns and feature != "Class"
]


with st.form("patient_assessment_form"):

    st.markdown("#### ECG Measurements")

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

    input_values = {}

    ecg_columns = st.columns(2)

    for index, feature in enumerate(ecg_features):

        if feature not in FEATURES or feature not in dataset.columns:
            continue

        with ecg_columns[index % 2]:

            values = pd.to_numeric(
                dataset[feature],
                errors="coerce"
            ).dropna()

            if values.empty:
                st.warning(f"No valid values found for {feature}.")
                continue

            minimum = float(values.min())
            maximum = float(values.max())
            default = float(values.median())

            input_values[feature] = st.number_input(
                feature,
                min_value=minimum,
                max_value=maximum,
                value=default,
                step=0.1,
                key=f"input_{feature}"
            )

    st.markdown("---")
    st.markdown("#### Clinical Information")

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

    clinical_columns = st.columns(2)

    for index, feature in enumerate(clinical_features):

        if feature not in FEATURES or feature not in dataset.columns:
            continue

        with clinical_columns[index % 2]:

            values = pd.to_numeric(
                dataset[feature],
                errors="coerce"
            ).dropna()

            if values.empty:
                st.warning(f"No valid values found for {feature}.")
                continue

            if feature in BINARY_FEATURES:

                options = sorted(values.unique().tolist())

                input_values[feature] = st.selectbox(
                    feature,
                    options=options,
                    format_func=lambda x: str(x),
                    key=f"input_{feature}"
                )

            else:

                minimum = float(values.min())
                maximum = float(values.max())
                default = float(values.median())

                input_values[feature] = st.number_input(
                    feature,
                    min_value=minimum,
                    max_value=maximum,
                    value=default,
                    step=0.1,
                    key=f"input_{feature}"
                )

    st.markdown("---")

    submitted = st.form_submit_button(
        "Generate ECG Classification",
        use_container_width=True
    )


# =====================================================
# PREDICTION
# =====================================================

if submitted:

    try:

        # Prepare input data
        input_df = pd.DataFrame(
            [[input_values[feature] for feature in FEATURES]],
            columns=FEATURES
        )

        # Generate prediction
        prediction = model.predict(input_df)[0]

        probabilities = model.predict_proba(input_df)[0]

        predicted_class = CLASS_NAMES.get(
            int(prediction),
            str(prediction)
        )

        confidence = float(np.max(probabilities)) * 100

        st.markdown("---")

        st.markdown(
            '<div class="section-heading">Classification Results</div>',
            unsafe_allow_html=True
        )

        st.markdown(f"""
        <div class="result-card">
            <div style="color:#D6B878;
                        font-size:12px;
                        letter-spacing:2px;
                        font-weight:700;">
                PREDICTED CLASS
            </div>
            <h2>{predicted_class}</h2>
            <p>
                Model confidence: <b>{confidence:.2f}%</b>
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.caption(
            "The displayed confidence is the model's predicted class "
            "probability, not a measure of clinical certainty."
        )

        # -------------------------------------------------
        # CLASS PROBABILITIES
        # -------------------------------------------------

        st.markdown(
            '<div class="section-heading">Class Probability Analysis</div>',
            unsafe_allow_html=True
        )

        probability_data = pd.DataFrame({
            "Class": [
                CLASS_NAMES.get(int(class_value), str(class_value))
                for class_value in model.classes_
            ],
            "Probability (%)": probabilities * 100
        })

        probability_data = probability_data.sort_values(
            "Probability (%)",
            ascending=False
        )

        st.bar_chart(
            probability_data.set_index("Class"),
            y="Probability (%)"
        )

        st.dataframe(
            probability_data.style.format({
                "Probability (%)": "{:.2f}%"
            }),
            use_container_width=True,
            hide_index=True
        )

        # -------------------------------------------------
        # EXPLAINABLE AI
        # -------------------------------------------------

        st.markdown(
            '<div class="section-heading">Explainable AI Analysis</div>',
            unsafe_allow_html=True
        )

        st.markdown("""
        <div class="info-card">
            Feature importance helps explain which input variables
            contributed to the Random Forest model's prediction.
            These contributions describe model behaviour and do not
            establish medical cause or clinical significance.
        </div>
        """, unsafe_allow_html=True)

        try:

            import shap

            explainer = shap.TreeExplainer(model)

            shap_values = explainer.shap_values(input_df)

            predicted_index = list(model.classes_).index(prediction)

            # Handle different SHAP output formats.
            if isinstance(shap_values, list):

                selected_shap_values = np.asarray(
                    shap_values[predicted_index]
                )

            else:

                shap_array = np.asarray(shap_values)

                if shap_array.ndim == 3:

                    if shap_array.shape[0] == 1:
                        selected_shap_values = shap_array[
                            0, :, predicted_index
                        ]

                    elif shap_array.shape[2] == len(model.classes_):
                        selected_shap_values = shap_array[
                            0, :, predicted_index
                        ]

                    else:
                        selected_shap_values = shap_array[
                            predicted_index, :, 0
                        ]

                elif shap_array.ndim == 2:
                    selected_shap_values = shap_array[0]

                else:
                    selected_shap_values = shap_array.flatten()

            selected_shap_values = np.asarray(
                selected_shap_values
            ).reshape(-1)

            if len(selected_shap_values) == len(FEATURES):

                shap_importance = pd.DataFrame({
                    "Feature": FEATURES,
                    "SHAP Value": selected_shap_values,
                    "Absolute Contribution": np.abs(
                        selected_shap_values
                    )
                })

                shap_importance = shap_importance.sort_values(
                    "Absolute Contribution",
                    ascending=True
                ).tail(10)

                fig, ax = plt.subplots(figsize=(10, 5))

                ax.barh(
                    shap_importance["Feature"],
                    shap_importance["SHAP Value"]
                )

                ax.set_title(
                    "Top Feature Contributions to the Prediction"
                )

                ax.set_xlabel("SHAP Value")
                ax.set_ylabel("Input Features")

                fig.tight_layout()

                st.pyplot(fig)
                plt.close(fig)

                st.caption(
                    "Positive and negative SHAP values indicate "
                    "the direction of contribution relative to "
                    "the model's baseline for the predicted class."
                )

            else:

                st.info(
                    "The SHAP output dimensions do not match the "
                    "model features. Prediction is available, "
                    "but this explanation could not be displayed."
                )

        except Exception as shap_error:

            st.warning(
                "SHAP explanation could not be generated. "
                f"Details: {shap_error}"
            )

        # -------------------------------------------------
        # DISCLAIMER
        # -------------------------------------------------

        st.markdown("---")

        st.warning(
            "Research and educational use only. This system uses "
            "a machine learning model trained on a dataset and is "
            "not a medical diagnostic tool. Results must not be "
            "used as a substitute for professional medical evaluation."
        )

    except Exception as error:

        st.error(f"Prediction failed: {error}")


# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    <p><b>CardioAI | Clinical Intelligence Dashboard</b></p>
    <p>
        Explainable AI-Based ECG Classification Using Machine Learning
    </p>
    <p>M.Tech Data Science Academic Project</p>
</div>
""", unsafe_allow_html=True)
