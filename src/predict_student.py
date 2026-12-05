
import joblib
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"

# Load trained model
saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
features = saved_data["features"]

def predict_student(student_data):

    # Convert student details into a DataFrame
    student_df = pd.DataFrame(
        [student_data],
        columns=features
    )

    # Predict final marks
    prediction = model.predict(student_df)[0]

    # Keep predicted marks within 0-100
    prediction = max(0, min(100, prediction))
    prediction = round(float(prediction), 2)

    # Determine performance category
    if prediction >= 85:
        category = "Excellent"
    elif prediction >= 70:
        category = "Good"
    elif prediction >= 50:
        category = "Average"
    else:
        category = "Needs Support"

    return prediction, category


# Example student
sample_student = {
    "attendance": 85,
    "study_hours": 3.5,
    "assignment_completion": 80,
    "internal_marks": 70,
    "previous_marks": 75,
    "participation": 70,
    "learning_consistency": 80
}

predicted_marks, category = predict_student(sample_student)

print("\n========== EDUPULSE AI PREDICTION ==========")
print("\nStudent Academic Details:")

for feature, value in sample_student.items():
    print(f"{feature}: {value}")

print("\nPredicted Final Marks:", predicted_marks, "/ 100")
print("Performance Category:", category)
print("\nPREDICTION COMPLETED!")
print("============================================")

