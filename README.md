# CardioAI – AI-Based Early Detection of Cardiac Arrhythmia

**Explainable AI-Based ECG Classification Using Machine Learning**

## Project Overview

CardioAI is a machine learning-based healthcare project designed to support the early identification of cardiac conditions using ECG-related clinical features.

The system applies multiple machine learning algorithms to classify input data into six cardiovascular categories and provides an interactive dashboard for prediction, model performance analysis, and explainability.

This project was developed as part of an M.Tech Data Science academic project.

## Problem Statement

Cardiovascular diseases are a major global health concern. Early identification of abnormal cardiac patterns can support timely clinical evaluation.

CardioAI explores the use of machine learning techniques to analyse ECG-related features and classify different cardiac conditions.

## Project Objectives

- Develop a machine learning-based cardiac classification system.
- Compare the performance of multiple classification algorithms.
- Provide an interactive prediction dashboard.
- Explain model predictions using SHAP.
- Present model evaluation results through visualizations.

## Classification Categories

The system supports six output categories:

1. Normal
2. Cardiac Arrhythmia
3. Coronary Heart Disease
4. Cardiomyopathy
5. Stroke-related ECG Patterns
6. Heart Failure

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Streamlit
- Matplotlib and Seaborn
- SHAP
- Joblib

## Machine Learning Models

The following algorithms were implemented and evaluated:

- Random Forest
- Support Vector Machine (SVM)
- Multi-Layer Perceptron (MLP)

## Model Performance

Previously obtained experimental results:

| Model | Test Accuracy |
|---|---:|
| Random Forest | 99.80% |
| SVM | 98.92% |
| MLP | 98.65% |

Random Forest achieved the highest reported test accuracy.

*Note: These are experimental results from the project's evaluation. They do not represent validated clinical performance.*

## Explainable AI

SHAP (SHapley Additive exPlanations) is incorporated to help interpret model predictions and understand the contribution of input features.

## Application Features

- ECG-based classification dashboard
- Model performance comparison
- Prediction results
- SHAP-based feature explanations
- Interactive Streamlit interface

## Dataset

The project uses a multi-class ECG clinical feature dataset.

The dataset CSV files are not included in this repository. Obtain the dataset from its original source and place the required file in the `dataset` folder.

Expected dataset path:

`dataset/ECG_MultiClass_dataset.csv`

Please follow the original dataset's licensing and usage conditions.

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/Bindu-P22/CARDIO_AI.git
cd CARDIO_AI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Add the dataset

Place the required dataset file in:

`dataset/ECG_MultiClass_dataset.csv`

### 6. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

## Project Structure

```text
CARDIO_AI/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── dataset/
│
├── models/
│
├── outputs/
│
└── Python scripts
```

## Disclaimer

CardioAI is an academic research prototype developed for educational purposes. It is not a medical diagnostic tool and must not be used as a substitute for professional medical advice, diagnosis, or treatment.

## Author

**M.Tech – Data Science**
## 📸 Application Screenshots

### 1. ECG Assessment – Prediction Dashboard
![Prediction Dashboard](screenshots/prediction_dashboard.png)

### 2. Model Performance Dashboard
![Model Performance](screenshots/model_performance.png)

### 3. Explainable AI – SHAP Analysis
![Explainable AI](screenshots/explainable_ai.png)

### 4. About Project
![About Project](screenshots/about_project.png)


GitHub: https://github.com/Bindu-P22/CARDIO_AI