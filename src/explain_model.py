
import joblib
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"
REPORT_PATH = ROOT / "reports"

# Load trained model
saved_data = joblib.load(MODEL_PATH)
model = saved_data["model"]
features = saved_data["features"]

# Extract Linear Regression coefficients
regression = model.named_steps["model"]
coefficients = regression.coef_

importance = pd.DataFrame({
    "Feature": features,
    "Coefficient": coefficients
})

importance["Absolute Influence"] = importance["Coefficient"].abs()

importance = importance.sort_values(
    "Absolute Influence",
    ascending=False
)

print("\n========== EDUPULSE AI: EXPLAINABLE AI ==========")
print("\nFACTOR INFLUENCE")
print(importance.round(3).to_string(index=False))

print("\nInterpretation:")
print("Positive coefficient = higher feature values are associated")
print("with higher predicted marks, holding other inputs constant.")
print("Negative coefficient = higher feature values are associated")
print("with lower predicted marks, holding other inputs constant.")
print("\nCoefficients are measured per standard deviation of each feature.")

# Save explanation
importance.to_csv(
    REPORT_PATH / "feature_influence.csv",
    index=False
)

# ==========================================
# WHAT-IF SIMULATOR
# ==========================================

def predict(student):
    student_df = pd.DataFrame([student], columns=features)
    return round(float(model.predict(student_df)[0]), 2)


student = {
    "attendance": 85,
    "study_hours": 3.5,
    "assignment_completion": 80,
    "internal_marks": 70,
    "previous_marks": 75,
    "participation": 70,
    "learning_consistency": 80
}

baseline = predict(student)

# Change one factor at a time
attendance_scenario = student.copy()
attendance_scenario["attendance"] = 95

study_scenario = student.copy()
study_scenario["study_hours"] = 5

combined_scenario = student.copy()
combined_scenario["attendance"] = 95
combined_scenario["study_hours"] = 5

scenarios = [
    ["Original Student", baseline],
    ["Attendance increased to 95%", predict(attendance_scenario)],
    ["Study hours increased to 5", predict(study_scenario)],
    ["Both factors increased", predict(combined_scenario)]
]

results = pd.DataFrame(
    scenarios,
    columns=["Scenario", "Predicted Marks"]
)

results["Change from Original"] = (
    results["Predicted Marks"] - baseline
).round(2)

print("\n========== WHAT-IF SIMULATOR ==========")
print(results.to_string(index=False))

results.to_csv(
    REPORT_PATH / "what_if_results.csv",
    index=False
)

print("\nReports saved successfully!")
print("EDUPULSE AI EXPLANATION COMPLETED!")
