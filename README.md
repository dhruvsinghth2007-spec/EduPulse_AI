# EduPulse AI — Student Success Intelligence Platform

An AI-powered student performance analysis and intelligence dashboard built using Python, Machine Learning, and Streamlit.

## About the Project

EduPulse AI is designed to analyse student academic performance, predict estimated final marks, identify influential academic factors, and generate personalized improvement recommendations.

The platform also includes an interactive What-If Simulator and a Smart Intervention Centre to demonstrate how academic indicators can support student improvement planning.

**Note:** This project currently uses a synthetic dataset of 1,000 student records for educational and demonstration purposes. It does not use real institutional student records.

## Key Features

- **Executive Overview:** Academic performance metrics and visualizations.
- **Student Intelligence:** Individual student analysis and predicted marks.
- **What-If Simulator:** Explore how changing academic indicators affects model predictions.
- **Model Insights:** Compare machine learning models and understand feature influence.
- **Smart Intervention Centre:** Rule-based student prioritization and personalized recommendations.

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Plotly
- Streamlit
- Joblib

## Machine Learning Models

Three regression models were evaluated:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 5.761 | 7.104 | 0.516 |
| Random Forest | 5.980 | 7.432 | 0.470 |
| Decision Tree | 7.090 | 8.840 | 0.250 |

Linear Regression achieved the lowest MAE on the held-out test set and was selected as the best model.

## Project Structure

```text
EduPulse_AI/
├── dashboard/
│   └── app.py
├── data/
│   ├── data_dictionary.csv
│   └── student_performance.csv
├── models/
│   └── best_model.joblib
├── reports/
├── src/
│   ├── generate_dataset.py
│   ├── eda.py
│   ├── train_model.py
│   ├── predict_student.py
│   ├── explain_model.py
│   ├── recommendations.py
│   └── intervention.py
├── .gitignore
├── main.py
└── requirements.txt
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/dhruvsinghth2007-spec/EduPulse_AI.git
cd EduPulse_AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment (Windows PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the dashboard

```bash
python -m streamlit run dashboard/app.py
```

Open the local URL displayed in your terminal.

## Important Limitations

- The dataset is synthetic and may not represent real student populations.
- Model performance is based on a single train-test split.
- Predictions are estimates, not guaranteed academic outcomes.
- Intervention priorities use demonstration rules and are not validated institutional risk scores.
- The platform is intended for educational experimentation, not high-stakes academic decisions.

## Future Scope

- Integration with verified institutional datasets.
- More rigorous model validation and cross-validation.
- Improved explainability and model monitoring.
- Secure role-based access for teachers and administrators.
- Deployment as a cloud-based application.

## Author

**Dhruv Singh Thakur**

B.Tech — Computer Science Engineering (Advanced AI)

---

*Built as an educational Machine Learning and Data Science project.*

## Project Status

Development completed — December 2026.

---

## Dashboard Preview

EduPulse AI includes an interactive dashboard with five key sections.

### 1. Executive Overview
![Executive Overview](assets/executive_overview.png)

### 2. Student Intelligence
![Student Intelligence](assets/student_intelligence.png)

### 3. Smart Intervention Centre
![Smart Intervention Centre](assets/intervention_centre.png)