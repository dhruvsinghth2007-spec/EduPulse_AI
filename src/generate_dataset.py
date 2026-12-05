
import numpy as np
import pandas as pd
from pathlib import Path

# Reproducible synthetic dataset
rng = np.random.default_rng(42)
NUMBER_OF_STUDENTS = 1000

attendance = 45 + rng.beta(5, 2, NUMBER_OF_STUDENTS) * 55

study_hours = np.clip(
    rng.gamma(2.5, 1.1, NUMBER_OF_STUDENTS), 0.5, 8
)

assignment_completion = rng.beta(5, 2, NUMBER_OF_STUDENTS) * 100
learning_consistency = rng.beta(4, 2, NUMBER_OF_STUDENTS) * 100
participation = rng.beta(3, 2, NUMBER_OF_STUDENTS) * 100

previous_marks = (
    0.55 * attendance
    + 0.20 * assignment_completion
    + 0.25 * learning_consistency
    + rng.normal(0, 10, NUMBER_OF_STUDENTS)
)
previous_marks = np.clip(previous_marks, 0, 100)

internal_marks = (
    0.35 * previous_marks
    + 0.25 * study_hours / 8 * 100
    + 0.20 * assignment_completion
    + 0.20 * participation
    + rng.normal(0, 8, NUMBER_OF_STUDENTS)
)
internal_marks = np.clip(internal_marks, 0, 100)

study_score = np.minimum(study_hours / 6, 1) * 100

final_marks = (
    0.25 * internal_marks
    + 0.15 * previous_marks
    + 0.10 * attendance
    + 0.15 * study_score
    + 0.15 * assignment_completion
    + 0.08 * participation
    + 0.12 * learning_consistency
    + rng.normal(0, 7, NUMBER_OF_STUDENTS)
)

final_marks = np.round(np.clip(final_marks, 0, 100), 2)

def classify_performance(marks):
    if marks >= 85:
        return "Excellent"
    elif marks >= 70:
        return "Good"
    elif marks >= 50:
        return "Average"
    return "Needs Support"

data = pd.DataFrame({
    "student_id": [f"STU{i:04d}" for i in range(1, NUMBER_OF_STUDENTS + 1)],
    "attendance": np.round(attendance, 2),
    "study_hours": np.round(study_hours, 2),
    "assignment_completion": np.round(assignment_completion, 2),
    "internal_marks": np.round(internal_marks, 2),
    "previous_marks": np.round(previous_marks, 2),
    "participation": np.round(participation, 2),
    "learning_consistency": np.round(learning_consistency, 2),
    "final_marks": final_marks
})

data["performance_category"] = data["final_marks"].apply(classify_performance)

project_root = Path(__file__).resolve().parent.parent
data_folder = project_root / "data"
data_folder.mkdir(exist_ok=True)

data.to_csv(data_folder / "student_performance.csv", index=False)

dictionary = pd.DataFrame([
    ["student_id", "Unique synthetic student ID", "Identifier"],
    ["attendance", "Attendance percentage", "Input"],
    ["study_hours", "Average daily study hours", "Input"],
    ["assignment_completion", "Assignment completion percentage", "Input"],
    ["internal_marks", "Internal assessment marks", "Input"],
    ["previous_marks", "Previous semester marks", "Input"],
    ["participation", "Class participation score", "Input"],
    ["learning_consistency", "Learning consistency score", "Input"],
    ["final_marks", "Final examination marks", "Target"],
    ["performance_category", "Category derived from final marks", "Derived target"]
], columns=["feature", "description", "type"])

dictionary.to_csv(data_folder / "data_dictionary.csv", index=False)

print("EDUPULSE AI - DATASET GENERATED SUCCESSFULLY!")
print("Total students:", len(data))
print("Dataset shape:", data.shape)
print("\nPreview:")
print(data.head())
print("\nPerformance distribution:")
print(data["performance_category"].value_counts())
print("\nFiles saved inside:", data_folder)
